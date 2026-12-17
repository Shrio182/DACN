# train.py
# Vòng lặp huấn luyện Multicriteria Transformer (hỗ trợ cả v1 lẫn kiến trúc tái cấu trúc v2).
# Tính năng chính:
# - Chế độ --arch v2: patch 16x16, Pre-LN, View Embedding, Disease-Query MLC,
#   Causal Relational Memory, Region-Token ITM, MLC Conditioning & Asymmetric Loss.
# - Hỗ trợ huấn luyện 2 giai đoạn:
#   + --stage pretrain_mlc : Tiền huấn luyện Encoder + Disease-Query MLC để khóa vùng bệnh.
#   + --stage finetune     : Nạp trọng số Stage 1 qua --init_ckpt rồi fine-tune toàn bộ 3 loss.
#   + --stage joint        : Huấn luyện đồng thời cả 3 loss từ đầu.
# - AdamW + Linear Warmup + Cosine Annealing LR + WeightedRandomSampler cho ca có bệnh.
# - Đánh giá kép trên tập Validation: CIDEr-D + MLC Macro-F1 (lưu checkpoint kèm model_config).

import argparse
import csv
import json
import math
import os
import shutil
import time
from collections import Counter
from dataclasses import asdict

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from config import ModelConfig, TrainConfig
from data.iu_xray_dataset import IUXrayDataset
from data.tokenizer import BOS, EOS, SimpleTokenizer
from model.full_model import MulticriteriaTransformer


def build_optimizer(model, tcfg):
    encoder_params = list(model.encoder.parameters())
    rest_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    return torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": tcfg.lr_encoder},
            {"params": rest_params, "lr": tcfg.lr_rest},
        ],
        weight_decay=tcfg.weight_decay,
    )


def build_scheduler(optimizer, tcfg):
    if not getattr(tcfg, "use_cosine_lr", False):
        return None
    total_epochs = max(1, tcfg.epochs)
    warmup = min(getattr(tcfg, "warmup_epochs", 2), max(0, total_epochs - 1))
    min_ratio = getattr(tcfg, "min_lr_ratio", 0.05)

    def lr_lambda(epoch: int) -> float:
        if warmup > 0 and epoch < warmup:
            return float(epoch + 1) / float(warmup)
        progress = float(epoch - warmup) / float(max(1, total_epochs - warmup))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def maybe_preprocess(data_dir):
    if not os.path.exists(os.path.join(data_dir, "processed_train.json")):
        from data.preprocess_iu_xray import main as preprocess_main
        import sys
        sys.argv = ["preprocess", "--data_dir", data_dir]
        preprocess_main()


def _compute_cider_pure_python(gts: dict[int, list[str]], res: dict[int, list[str]]) -> float:
    """Tính CIDEr-D (1..4-gram TF-IDF cosine) thuần Python khi môi trường không có pycocoevalcap."""
    def ngrams(tokens: list[str], n: int) -> Counter:
        return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))

    n_docs = max(len(gts), 1)
    df = [Counter() for _ in range(4)]
    gt_tokens_map = {}
    res_tokens_map = {}

    for idx in gts:
        gt_toks = gts[idx][0].split()
        res_toks = res[idx][0].split()
        gt_tokens_map[idx] = gt_toks
        res_tokens_map[idx] = res_toks
        for n in range(1, 5):
            for ng in set(ngrams(gt_toks, n).keys()):
                df[n - 1][ng] += 1

    def vec_and_norm(tokens: list[str], n: int):
        counts = ngrams(tokens, n)
        vec = {}
        norm_sq = 0.0
        for ng, c in counts.items():
            idf = math.log((n_docs + 1.0) / (df[n - 1].get(ng, 0) + 1.0))
            val = float(c) * idf
            vec[ng] = val
            norm_sq += val * val
        return vec, math.sqrt(norm_sq)

    scores = []
    for idx in gts:
        gt_t = gt_tokens_map[idx]
        res_t = res_tokens_map[idx]
        s_n = 0.0
        for n in range(1, 5):
            v_g, n_g = vec_and_norm(gt_t, n)
            v_r, n_r = vec_and_norm(res_t, n)
            if n_g > 0 and n_r > 0:
                dot = sum(v_r[k] * v_g.get(k, 0.0) for k in v_r)
                cos = dot / (n_g * n_r)
                # Gaussian length penalty (sigma=6) như CIDEr-D
                diff = abs(len(res_t) - len(gt_t))
                bp = math.exp(-(diff * diff) / (2.0 * 36.0))
                s_n += 10.0 * cos * bp
        scores.append(s_n / 4.0)
    return float(sum(scores) / max(len(scores), 1))


def compute_macro_f1(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.4, exclude_last_no_finding: bool = True) -> float:
    if y_true.size == 0:
        return 0.0
    cols = y_true.shape[1] - 1 if (exclude_last_no_finding and y_true.shape[1] == 14) else y_true.shape[1]
    f1s = []
    for c in range(cols):
        yt = y_true[:, c] > 0.5
        yp = y_prob[:, c] >= threshold
        if not yt.any() and not yp.any():
            continue
        tp = float(np.logical_and(yt, yp).sum())
        fp = float(np.logical_and(~yt, yp).sum())
        fn = float(np.logical_and(yt, ~yp).sum())
        denom = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


@torch.no_grad()
def evaluate_on_val(
    model,
    val_loader,
    tokenizer,
    device,
    stage: str = "joint",
    max_val_batches: int = 0,
    mlc_threshold: float = 0.4,
):
    model.eval()
    bos_idx = tokenizer.vocab[BOS]
    eos_idx = tokenizer.vocab[EOS]

    gts, res = {}, {}
    all_targets, all_probs = [], []
    idx = 0

    for b_idx, (images, report_ids, mlc_labels) in enumerate(val_loader):
        if max_val_batches > 0 and b_idx >= max_val_batches:
            break
        images = images.to(device)
        probs = model.predict_mlc(images)
        all_probs.append(probs.cpu().numpy())
        all_targets.append(mlc_labels.numpy())

        if stage != "pretrain_mlc":
            out_ids = model.generate(
                images, bos_idx, eos_idx, beam_size=1, visual_guidance=0.0, repetition_penalty=1.2
            )
            for i in range(out_ids.size(0)):
                gts[idx] = [tokenizer.decode(report_ids[i].tolist())]
                res[idx] = [tokenizer.decode(out_ids[i].tolist())]
                idx += 1

    y_true = np.concatenate(all_targets, axis=0) if all_targets else np.zeros((0, 1))
    y_prob = np.concatenate(all_probs, axis=0) if all_probs else np.zeros((0, 1))
    val_mlc_f1 = compute_macro_f1(y_true, y_prob, threshold=mlc_threshold)

    val_cider = 0.0
    if stage != "pretrain_mlc" and idx > 0:
        try:
            import importlib
            cider_module = importlib.import_module("pycocoevalcap.cider.cider")
            score, _ = cider_module.Cider().compute_score(gts, res)
            val_cider = float(score)
        except Exception:
            val_cider = _compute_cider_pure_python(gts, res)

    return val_cider, val_mlc_f1


def _build_weighted_sampler(ds: IUXrayDataset) -> WeightedRandomSampler:
    """Ưu tiên lấy mẫu nhiều hơn các ca có bệnh lý hiếm (12 nhãn bệnh đầu dương tính)."""
    weights = []
    for item in ds.items:
        lbls = item.get("mlc_labels", [])
        n_pos = sum(1 for v in lbls[:-1] if v > 0.5) if len(lbls) == 14 else sum(1 for v in lbls if v > 0.5)
        weights.append(1.0 + 1.5 * min(n_pos, 3))
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def _save_checkpoint(
    path: str,
    model: MulticriteriaTransformer,
    mcfg: ModelConfig,
    epoch: int,
    cider: float,
    f1: float,
    score: float,
    extra: dict | None = None,
):
    payload = {
        "model_state_dict": model.state_dict(),
        "model_config": asdict(mcfg),
        "epoch": epoch,
        "val_cider": cider,
        "val_mlc_f1": f1,
        "combined_score": score,
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="Thư mục dữ liệu đã tiền xử lý")
    ap.add_argument("--output_dir", default=".", help="Thư mục lưu checkpoints/ và logs/")
    ap.add_argument("--arch", choices=["paper", "v1", "v2"], default="paper", help="Kiến trúc paper (chuẩn bài báo IEEE TMI 2022), v1 (cũ) hoặc v2 (mở rộng)")
    ap.add_argument("--dataset_tag", default="", help="Nhãn bộ dữ liệu riêng (archive, timphoi, mimic) để xuất best_<tag>.pt + vocab_<tag>.json")
    ap.add_argument("--backbone", default="vit", help="vit | biomedclip | timm:<name>")
    ap.add_argument("--patch_size", type=int, default=None, help="Ghi đè patch_size (16 hoặc 32)")
    ap.add_argument("--stage", choices=["joint", "pretrain_mlc", "finetune"], default="joint")
    ap.add_argument("--init_ckpt", default="", help="Checkpoint Stage 1 để khởi tạo cho Stage 2 finetune")
    ap.add_argument("--resume", default="", help="Đường dẫn tới last.pt để huấn luyện tiếp từ epoch đã dừng")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--accum_steps", type=int, default=1)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--patience", type=int, default=0, help="Số epoch không cải thiện thì dừng sớm (0 = tắt dừng sớm, chạy hết --epochs)")
    ap.add_argument("--max_val_batches", type=int, default=0, help="Giới hạn số batch val khi tập val lớn (0 = toàn bộ)")
    ap.add_argument("--no_weighted_sampler", action="store_true")
    args = ap.parse_args()

    tcfg = TrainConfig()
    if args.arch == "paper":
        mcfg = ModelConfig.paper()
    elif args.arch == "v2":
        mcfg = ModelConfig.v2_unified()
    else:
        mcfg = ModelConfig()

    if args.arch != "paper":
        if args.backbone and args.backbone != "vit":
            mcfg.encoder_backbone = args.backbone
            mcfg.encoder_pretrained = True
        if args.patch_size:
            mcfg.patch_size = args.patch_size
    else:
        # Chế độ chuẩn bài báo: tắt toàn bộ thành phần mở rộng v2
        mcfg.patch_size = 32
        mcfg.encoder_backbone = "vit"
        mcfg.encoder_pretrained = False
        mcfg.use_view_embedding = False
        mcfg.use_pre_ln = True
        mcfg.use_relational_memory = True
        mcfg.use_mlc_conditioning = False
        mcfg.mlc_head_type = "cls"
        mcfg.loss_mlc_type = "bce"
        mcfg.itm_mode = "cls_cosine"

    if args.epochs:
        tcfg.epochs = args.epochs
    if args.batch_size:
        tcfg.batch_size = args.batch_size
    if args.no_weighted_sampler:
        tcfg.use_weighted_sampler = False

    maybe_preprocess(args.data_dir)
    vocab_path = os.path.join(args.data_dir, "vocab.json")
    tokenizer = SimpleTokenizer.load(vocab_path)
    mcfg.vocab_size = len(tokenizer)
    mcfg.pad_idx = tokenizer.vocab.get("<pad>", 0)
    mcfg.use_paired_views = True

    for lbl_file in ("chexpert_labels.json", "mesh_labels.json"):
        p = os.path.join(args.data_dir, lbl_file)
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                mcfg.num_mlc_labels = int(json.load(f)["num_labels"])
            break

    term_weight_table = torch.load(os.path.join(args.data_dir, "term_weights.pt"), weights_only=True)

    train_ds = IUXrayDataset(
        os.path.join(args.data_dir, "processed_train.json"),
        image_root=args.data_dir,
        max_len=mcfg.max_seq_len,
        img_size=mcfg.img_size,
        augment=(args.arch == "v2"),
        use_paired_views=mcfg.use_paired_views,
    )
    sampler = _build_weighted_sampler(train_ds) if tcfg.use_weighted_sampler else None
    train_loader = DataLoader(
        train_ds,
        batch_size=tcfg.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = None
    val_json = os.path.join(args.data_dir, "processed_val.json")
    if os.path.exists(val_json):
        val_ds = IUXrayDataset(
            val_json,
            image_root=args.data_dir,
            max_len=mcfg.max_seq_len,
            img_size=mcfg.img_size,
            augment=False,
            use_paired_views=mcfg.use_paired_views,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=tcfg.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = args.amp and torch.cuda.is_available()
    patches_per_view = (mcfg.img_size // mcfg.patch_size) ** 2
    total_patches = patches_per_view * (2 if mcfg.use_paired_views else 1)
    print(
        f"[Config] arch={args.arch} | tag={args.dataset_tag or '-'} | stage={args.stage} | "
        f"backbone={mcfg.encoder_backbone} | patch={mcfg.patch_size} ({total_patches} patches) | "
        f"pre_ln={mcfg.use_pre_ln} | rel_mem={mcfg.use_relational_memory} | "
        f"mlc={mcfg.mlc_head_type}/{mcfg.loss_mlc_type} ({mcfg.num_mlc_labels}) | itm={mcfg.itm_mode}"
    )
    print(f"[Data] train={len(train_ds)} | val={len(val_loader.dataset) if val_loader else 0} | vocab={mcfg.vocab_size} | device={device}")

    model = MulticriteriaTransformer(mcfg, tcfg).to(device)
    if args.init_ckpt and os.path.isfile(args.init_ckpt):
        ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"[Init Ckpt] Đã nạp {args.init_ckpt} (missing={len(missing)}, unexpected={len(unexpected)})")

    optimizer = build_optimizer(model, tcfg)
    scheduler = build_scheduler(optimizer, tcfg)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    term_weight_table = term_weight_table.to(device)

    ckpt_dir = os.path.join(args.output_dir, "checkpoints")
    log_dir = os.path.join(args.output_dir, "logs")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    tag = args.dataset_tag.strip()
    vocab_out_name = f"vocab_{tag}.json" if tag else ("vocab_unified.json" if args.arch == "v2" else "vocab.json")
    best_out_name = f"best_{tag}.pt" if tag else ("best_unified.pt" if args.arch == "v2" else ("best_paper.pt" if args.arch == "paper" else "best.pt"))
    log_out_name = f"train_log_{tag}.csv" if tag else "train_log.csv"
    shutil.copyfile(vocab_path, os.path.join(ckpt_dir, vocab_out_name))

    log_path = os.path.join(log_dir, log_out_name)
    start_epoch = 0
    best_score = -1.0
    patience_counter = 0

    if args.resume and os.path.isfile(args.resume):
        res_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(res_ckpt["model_state_dict"], strict=True)
        if "optimizer_state_dict" in res_ckpt:
            optimizer.load_state_dict(res_ckpt["optimizer_state_dict"])
        if scheduler is not None and res_ckpt.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(res_ckpt["scheduler_state_dict"])
        if res_ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(res_ckpt["scaler_state_dict"])
        start_epoch = int(res_ckpt.get("epoch", -1)) + 1
        best_score = float(res_ckpt.get("best_score", res_ckpt.get("combined_score", -1.0)))
        patience_counter = int(res_ckpt.get("patience_counter", 0))
        print(f"[Resume] Tiếp tục từ epoch {start_epoch}/{tcfg.epochs} (best_score={best_score:.4f}) từ {args.resume}")

    append_log = bool(start_epoch > 0 and os.path.isfile(log_path))
    log_file = open(log_path, "a" if append_log else "w", newline="", encoding="utf-8")
    log_writer = csv.writer(log_file)
    if not append_log:
        log_writer.writerow(["epoch", "avg_loss", "val_cider", "val_mlc_f1", "score", "lr_rest", "time_sec"])
        log_file.flush()

    val_mlc_threshold = 0.60 if mcfg.loss_mlc_type == "asl" else 0.40

    for epoch in range(start_epoch, tcfg.epochs):
        model.train()
        optimizer.zero_grad()
        epoch_start = time.time()
        epoch_loss_sum = 0.0
        epoch_steps = 0
        # Scheduled ground-truth MLC conditioning ở vài epoch đầu giai đoạn joint/finetune (chỉ khi bật use_mlc_conditioning)
        gt_ratio = (
            max(0.0, 0.5 * (1.0 - epoch / max(1, min(5, tcfg.epochs))))
            if (args.stage != "pretrain_mlc" and mcfg.use_mlc_conditioning)
            else 0.0
        )

        for step, (images, report_ids, mlc_labels) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            report_ids = report_ids.to(device, non_blocking=True)
            mlc_labels = mlc_labels.to(device, non_blocking=True)

            with torch.autocast("cuda", enabled=use_amp):
                if args.stage == "pretrain_mlc":
                    loss, loss_dict, _ = model.forward_mlc_only(images, mlc_labels)
                else:
                    loss, loss_dict = model(
                        images, report_ids, mlc_labels, term_weight_table, use_gt_mlc_ratio=gt_ratio
                    )
                loss = loss / args.accum_steps

            scaler.scale(loss).backward()

            if (step + 1) % args.accum_steps == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=tcfg.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            epoch_loss_sum += loss_dict["total"]
            epoch_steps += 1

            if step % 50 == 0:
                print(f"[Epoch {epoch:02d} Step {step:04d}/{len(train_loader)}] " +
                      "  ".join(f"{k}={v:.4f}" for k, v in loss_dict.items()))

        if scheduler is not None:
            scheduler.step()

        epoch_time = time.time() - epoch_start
        avg_loss = epoch_loss_sum / max(epoch_steps, 1)
        cur_lr = optimizer.param_groups[-1]["lr"]

        val_cider, val_mlc_f1 = 0.0, 0.0
        if val_loader is not None:
            val_cider, val_mlc_f1 = evaluate_on_val(
                model,
                val_loader,
                tokenizer,
                device,
                stage=args.stage,
                max_val_batches=args.max_val_batches,
                mlc_threshold=val_mlc_threshold,
            )

        score = val_mlc_f1 if args.stage == "pretrain_mlc" else (0.5 * val_cider + 0.5 * val_mlc_f1)
        print(
            f"[Epoch {epoch:02d}] Loss={avg_loss:.4f} | Val CIDEr={val_cider:.4f} | "
            f"Val MLC-F1={val_mlc_f1:.4f} | Score={score:.4f} | LR={cur_lr:.2e} | {epoch_time:.1f}s"
        )
        log_writer.writerow([epoch, f"{avg_loss:.4f}", f"{val_cider:.4f}", f"{val_mlc_f1:.4f}", f"{score:.4f}", f"{cur_lr:.6f}", f"{epoch_time:.1f}"])
        log_file.flush()

        if score > best_score:
            best_score = score
            patience_counter = 0
            best_path = os.path.join(ckpt_dir, best_out_name)
            _save_checkpoint(best_path, model, mcfg, epoch, val_cider, val_mlc_f1, score)
            print(f"  ↑ Kỷ lục mới (score={best_score:.4f}) -> Đã lưu {best_path}")
        else:
            patience_counter += 1

        _save_checkpoint(
            os.path.join(ckpt_dir, "last.pt"),
            model,
            mcfg,
            epoch,
            val_cider,
            val_mlc_f1,
            score,
            extra={
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                "scaler_state_dict": scaler.state_dict(),
                "best_score": best_score,
                "patience_counter": patience_counter,
            },
        )
        if args.patience > 0 and patience_counter >= args.patience:
            print(f"Dừng sớm (Early Stopping) tại epoch {epoch} sau {args.patience} epochs không cải thiện.")
            break

    log_file.close()
    print(f"\nHuấn luyện hoàn tất. Best combined score = {best_score:.4f}")


if __name__ == "__main__":
    main()
