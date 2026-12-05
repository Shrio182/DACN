# eval_unified.py
# Đánh giá toàn diện mô hình trên tập Test cho cả 2 phương diện:
# 1. Chất lượng sinh văn bản (NLG): BLEU-1..4, ROUGE-L, CIDEr-D.
# 2. Chất lượng nhận diện bệnh lý:
#    - MLC Head: Macro-F1, Micro-F1, mAUC và F1 chi tiết từng bệnh trong 14 lớp CheXpert.
#    - Clinical Efficacy (CE): Áp dụng CheXpert rule-based labeler lên văn bản sinh ra vs Ground Truth.

import argparse
import json
import math
import os
from collections import Counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import ModelConfig, TrainConfig
from data.chexpert_labeler import CANONICAL_CHEXPERT_14, rule_based_label
from data.iu_xray_dataset import IUXrayDataset
from data.tokenizer import BOS, EOS, SimpleTokenizer
from model.full_model import MulticriteriaTransformer


def _bleu_n(gts: list[str], res: list[str], max_n: int = 4) -> list[float]:
    clipped_totals = [0] * max_n
    cand_totals = [0] * max_n
    ref_len = 0
    cand_len = 0
    for g, r in zip(gts, res):
        gt_t = g.split()
        res_t = r.split()
        ref_len += len(gt_t)
        cand_len += len(res_t)
        for n in range(1, max_n + 1):
            c_ng = Counter(tuple(res_t[i : i + n]) for i in range(len(res_t) - n + 1))
            g_ng = Counter(tuple(gt_t[i : i + n]) for i in range(len(gt_t) - n + 1))
            cand_totals[n - 1] += sum(c_ng.values())
            clipped_totals[n - 1] += sum(min(cnt, g_ng[ng]) for ng, cnt in c_ng.items())

    bp = 1.0 if cand_len > ref_len else math.exp(1.0 - ref_len / max(cand_len, 1))
    precisions = [clipped_totals[i] / max(cand_totals[i], 1) for i in range(max_n)]
    out = []
    for k in range(1, max_n + 1):
        if any(p <= 0 for p in precisions[:k]):
            out.append(0.0)
        else:
            gm = math.exp(sum(math.log(p) for p in precisions[:k]) / k)
            out.append(bp * gm)
    return out


def _rouge_l(gts: list[str], res: list[str]) -> float:
    scores = []
    for g, r in zip(gts, res):
        a, b = g.split(), r.split()
        if not a or not b:
            scores.append(0.0)
            continue
        dp = [0] * (len(b) + 1)
        for tok_a in a:
            prev = 0
            for j, tok_b in enumerate(b, 1):
                cur = dp[j]
                dp[j] = prev + 1 if tok_a == tok_b else max(dp[j], dp[j - 1])
                prev = cur
        lcs = dp[-1]
        prec = lcs / len(b)
        rec = lcs / len(a)
        scores.append((2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)
    return float(np.mean(scores)) if scores else 0.0


def _roc_auc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    pos = y_true > 0.5
    neg = ~pos
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    auc = (ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def _classification_report(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None, class_names: list[str]):
    per_class = {}
    f1s, aucs = [], []
    tp_tot, fp_tot, fn_tot = 0.0, 0.0, 0.0

    for c, name in enumerate(class_names):
        yt = y_true[:, c] > 0.5
        yp = y_pred[:, c] > 0.5
        tp = float(np.logical_and(yt, yp).sum())
        fp = float(np.logical_and(~yt, yp).sum())
        fn = float(np.logical_and(yt, ~yp).sum())
        tp_tot += tp
        fp_tot += fp
        fn_tot += fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        auc = _roc_auc_binary(yt, y_prob[:, c]) if y_prob is not None else None
        per_class[name] = {
            "support": int(yt.sum()),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "auc": round(auc, 4) if auc is not None else None,
        }
        if yt.sum() > 0:
            f1s.append(f1)
        if auc is not None:
            aucs.append(auc)

    micro_f1 = (2 * tp_tot / (2 * tp_tot + fp_tot + fn_tot)) if (2 * tp_tot + fp_tot + fn_tot) > 0 else 0.0
    return {
        "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "micro_f1": round(micro_f1, 4),
        "macro_auc": round(float(np.mean(aucs)) if aucs else 0.0, 4),
        "per_class": per_class,
    }


def main():
    ap = argparse.ArgumentParser(description="Đánh giá NLG + Nhận diện bệnh lý (MLC & Clinical Efficacy)")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--vocab", default="")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--beam_size", type=int, default=3)
    ap.add_argument("--threshold", type=float, default=0.4)
    ap.add_argument("--out_json", default="")
    args = ap.parse_args()

    vocab_path = args.vocab or os.path.join(args.data_dir, "vocab.json")
    tokenizer = SimpleTokenizer.load(vocab_path)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
    saved_mcfg = ckpt.get("model_config", {}) if isinstance(ckpt, dict) else {}

    mcfg = ModelConfig()
    if isinstance(saved_mcfg, dict):
        for k, v in saved_mcfg.items():
            if hasattr(mcfg, k):
                setattr(mcfg, k, v)
    if "mlc_head.disease_queries" in state:
        mcfg.mlc_head_type = "disease_query"
        mcfg.num_mlc_labels = int(state["mlc_head.disease_queries"].shape[1])
    elif "mlc_head.proj.weight" in state:
        mcfg.num_mlc_labels = int(state["mlc_head.proj.weight"].shape[0])
    elif isinstance(ckpt, dict) and "num_classes" in ckpt:
        mcfg.num_mlc_labels = int(ckpt["num_classes"])
    if any("rel_memory" in k for k in state):
        mcfg.use_relational_memory = True
    if any("mlc_proj" in k for k in state):
        mcfg.use_mlc_conditioning = True
    if "encoder.view_embed" in state:
        mcfg.use_view_embedding = True
    if "encoder.pos_embed" in state:
        num_pos = int(state["encoder.pos_embed"].shape[1]) - 1
        if num_pos == (mcfg.img_size // 16) ** 2:
            mcfg.patch_size = 16
        elif num_pos == (mcfg.img_size // 32) ** 2:
            mcfg.patch_size = 32
    mcfg.vocab_size = len(tokenizer)
    mcfg.pad_idx = tokenizer.vocab.get("<pad>", 0)
    mcfg.use_paired_views = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MulticriteriaTransformer(mcfg, TrainConfig()).to(device)
    model.load_state_dict(state, strict=False)
    model.eval()
    patches_total = (mcfg.img_size // mcfg.patch_size) ** 2 * (2 if mcfg.use_paired_views else 1)
    print(
        f"[Eval Config] patch={mcfg.patch_size} ({patches_total} patches) | pre_ln={mcfg.use_pre_ln} | "
        f"rel_mem={mcfg.use_relational_memory} | paired_views={mcfg.use_paired_views} | "
        f"mlc={mcfg.mlc_head_type} ({mcfg.num_mlc_labels})"
    )

    ds = IUXrayDataset(
        os.path.join(args.data_dir, f"processed_{args.split}.json"),
        image_root=args.data_dir,
        max_len=mcfg.max_seq_len,
        img_size=mcfg.img_size,
        augment=False,
        use_paired_views=True,
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    bos_idx, eos_idx = tokenizer.vocab[BOS], tokenizer.vocab[EOS]
    gts, res = [], []
    y_true, y_prob, ce_pred = [], [], []

    with torch.no_grad():
        for images, report_ids, mlc_labels in loader:
            images = images.to(device)
            probs = model.predict_mlc(images).cpu().numpy()
            out_ids = model.generate(
                images, bos_idx, eos_idx, beam_size=args.beam_size, visual_guidance=0.8, no_repeat_ngram_size=3
            )
            y_prob.append(probs)
            y_true.append(mlc_labels.numpy())
            for i in range(out_ids.size(0)):
                gt_txt = tokenizer.decode(report_ids[i].tolist())
                gen_txt = tokenizer.decode(out_ids[i].tolist())
                gts.append(gt_txt)
                res.append(gen_txt)
                ce_pred.append(rule_based_label(gen_txt))

    y_true_arr = np.concatenate(y_true, axis=0)
    y_prob_arr = np.concatenate(y_prob, axis=0)
    ce_pred_arr = np.asarray(ce_pred, dtype=np.float32)

    b1, b2, b3, b4 = _bleu_n(gts, res, max_n=4)
    rouge = _rouge_l(gts, res)
    try:
        import importlib
        cider_mod = importlib.import_module("pycocoevalcap.cider.cider")
        cider, _ = cider_mod.Cider().compute_score(
            {i: [t] for i, t in enumerate(gts)},
            {i: [t] for i, t in enumerate(res)},
        )
        cider = float(cider)
    except Exception:
        from train import _compute_cider_pure_python
        cider = _compute_cider_pure_python(
            {i: [t] for i, t in enumerate(gts)},
            {i: [t] for i, t in enumerate(res)},
        )

    class_names = CANONICAL_CHEXPERT_14 if y_true_arr.shape[1] == 14 else [f"class_{i}" for i in range(y_true_arr.shape[1])]
    mlc_metrics = _classification_report(y_true_arr, (y_prob_arr >= args.threshold).astype(np.float32), y_prob_arr, class_names)
    ce_metrics = _classification_report(y_true_arr, ce_pred_arr, None, class_names[: ce_pred_arr.shape[1]]) if y_true_arr.shape[1] == 14 else {}

    summary = {
        "split": args.split,
        "samples": len(ds),
        "nlg": {
            "BLEU-1": round(b1, 4),
            "BLEU-2": round(b2, 4),
            "BLEU-3": round(b3, 4),
            "BLEU-4": round(b4, 4),
            "ROUGE-L": round(rouge, 4),
            "CIDEr": round(cider, 4),
        },
        "mlc_head": mlc_metrics,
        "clinical_efficacy_report": ce_metrics,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
