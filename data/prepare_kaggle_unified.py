# prepare_kaggle_unified.py
# Công cụ gộp và tiền xử lý dữ liệu hợp nhất (IU-Xray + MIMIC-CXR) trên Kaggle hoặc máy cục bộ.
# Hỗ trợ tự động nhận diện cả 2 định dạng phổ biến trên Kaggle:
#   1. IU-Xray CSV (indiana_reports.csv + indiana_projections.csv + images/)
#      HOẶC IU-Xray JSON (annotation.json + images/)
#   2. MIMIC-CXR JSON/JSONL (train.txt, val.txt, test.txt + thư mục ảnh files/)
#
# Đầu ra tại --out_dir:
#   - processed_train.json, processed_val.json, processed_test.json
#   - vocab.json (giữ dấu câu . , và lọc từ hiếm)
#   - term_weights.pt (bảng trọng số TF-IDF tính riêng trên tập train)
#   - chexpert_labels.json (14 nhãn CheXpert chuẩn quốc tế)
#   - dataset_stats.json (thống kê số mẫu theo nguồn và phân bố bệnh lý)

import argparse
import ast
import csv
import json
import os
import random
import re
from collections import Counter
from pathlib import Path

import torch

try:
    from .chexpert_labeler import CANONICAL_CHEXPERT_14, rule_based_label
    from .tokenizer import SimpleTokenizer
except ImportError:
    from chexpert_labeler import CANONICAL_CHEXPERT_14, rule_based_label
    from tokenizer import SimpleTokenizer


_MESH_TO_CHEXPERT_IDX = {
    "cardiomegaly": 1,
    "opacity": 2,
    "airspace disease": 2,
    "infiltrate": 2,
    "nodule": 3,
    "granuloma": 3,
    "granulomatous disease": 3,
    "edema": 4,
    "pulmonary edema": 4,
    "pulmonary congestion": 4,
    "consolidation": 5,
    "pneumonia": 6,
    "atelectasis": 7,
    "pulmonary atelectasis": 7,
    "pneumothorax": 8,
    "pleural effusion": 9,
    "thickening": 10,
    "pulmonary fibroses": 10,
    "cicatrix": 10,
    "fractures, bone": 11,
    "catheters, indwelling": 12,
    "sternotomy": 12,
    "surgical instruments": 12,
    "wire": 12,
    "normal": 13,
}


def clean_medical_text(text: str) -> str:
    """Chuẩn hóa báo cáo y khoa: bỏ xxxx, ___, tiêu đề lặp và ký tự thừa."""
    s = str(text or "").strip()
    s = re.sub(r"\b(?:findings|impression)\s*:\s*", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"\bx{2,}\b", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"_{2,}", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def unwrap_mimic_report(report_field) -> str:
    """Giải gói trường report từ MIMIC train.txt/val.txt/test.txt (thường là list serialized)."""
    if isinstance(report_field, list):
        candidates = [str(x).strip() for x in report_field if str(x).strip()]
    else:
        raw = str(report_field or "").strip()
        if raw.startswith("[") and raw.endswith("]"):
            try:
                parsed = ast.literal_eval(raw)
                candidates = [str(x).strip() for x in parsed if str(x).strip()] if isinstance(parsed, list) else [raw]
            except Exception:
                candidates = [raw]
        else:
            candidates = [raw] if raw else []

    best_clean = ""
    for cand in candidates:
        cleaned = clean_medical_text(cand)
        if len(cleaned) > len(best_clean):
            best_clean = cleaned
        if len(cleaned) >= 25:
            return cleaned
    return best_clean


def _find_iu_image_dir(iu_dir: Path) -> Path:
    for rel in ("images/images_normalized", "images", "NLMCXR_png", ""):
        cand = iu_dir / rel if rel else iu_dir
        if cand.is_dir():
            has_img = any(cand.glob("*.png")) or any(cand.glob("*.jpg")) or any(cand.glob("*/*.png"))
            if has_img:
                return cand
    return iu_dir / "images"


def _extract_im_key(text_or_id: str) -> str:
    m = re.search(r"(im-\d+)", str(text_or_id or "").lower())
    return m.group(1) if m else ""


def _build_iu_file_index(img_base: Path) -> dict[str, str]:
    index: dict[str, str] = {}
    if not img_base.is_dir():
        return index
    for p in img_base.rglob("*"):
        if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"):
            rel = str(p.relative_to(img_base)).replace("\\", "/")
            index.setdefault(rel, str(p.resolve()))
            index.setdefault(p.name, str(p.resolve()))
    return index


def _resolve_iu_img(img_base: Path, fname: str, file_index: dict[str, str] | None = None) -> str | None:
    norm = str(fname).replace("\\", "/").lstrip("./")
    direct = img_base / norm
    if direct.is_file():
        return str(direct.resolve())
    alt_no_dcm = img_base / norm.replace(".dcm.png", ".png")
    if alt_no_dcm.is_file():
        return str(alt_no_dcm.resolve())
    if file_index:
        if norm in file_index:
            return file_index[norm]
        base = os.path.basename(norm)
        if base in file_index:
            return file_index[base]
        base_no_dcm = base.replace(".dcm.png", ".png")
        if base_no_dcm in file_index:
            return file_index[base_no_dcm]
    return None


def _iu_labels_with_mesh(report_text: str, mesh_str: str = "") -> list[float]:
    labels = rule_based_label(report_text)
    if mesh_str:
        for tag in mesh_str.split(";"):
            root = tag.split("/")[0].strip().lower()
            if root in _MESH_TO_CHEXPERT_IDX:
                idx = _MESH_TO_CHEXPERT_IDX[root]
                if idx < 13:
                    labels[idx] = 1.0
        if sum(labels[:12]) > 0:
            labels[13] = 0.0
    return labels


def load_iu_xray_samples(iu_dir: str, seed: int = 42, verify_images: bool = True) -> dict[str, list[dict]]:
    """Đọc IU-Xray từ CSV hoặc annotation.json và chuẩn hóa thành train/val/test (80/10/10)."""
    iu_path = Path(iu_dir)
    img_base = _find_iu_image_dir(iu_path)
    file_index = _build_iu_file_index(img_base) if verify_images else {}
    ann_json = iu_path / "annotation.json"
    csv_rep = iu_path / "indiana_reports.csv"
    csv_proj = iu_path / "indiana_projections.csv"

    splits = {"train": [], "val": [], "test": []}

    if csv_rep.is_file() and csv_proj.is_file():
        reports, meshes = {}, {}
        with open(csv_rep, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                r = {k.strip().lower(): (v.strip() if v else "") for k, v in row.items()}
                findings, impression = r.get("findings", ""), r.get("impression", "")
                if findings and impression:
                    uid = str(r["uid"]).strip()
                    reports[uid] = clean_medical_text(f"{findings}. {impression}")
                    meshes[uid] = r.get("mesh", "")

        frontal, lateral = {}, {}
        with open(csv_proj, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                r = {k.strip().lower(): (v.strip() if v else "") for k, v in row.items()}
                uid = str(r["uid"]).strip()
                fname = r.get("filename", "")
                proj = r.get("projection", "").lower()
                if not fname:
                    continue
                if proj in ("lateral", "ll", "left lateral"):
                    lateral.setdefault(uid, fname)
                else:
                    frontal.setdefault(uid, fname)

        all_items = []
        for uid, text in reports.items():
            if uid not in frontal or uid not in lateral or len(text) < 10:
                continue
            f_path = _resolve_iu_img(img_base, frontal[uid], file_index) if verify_images else str(img_base / frontal[uid])
            l_path = _resolve_iu_img(img_base, lateral[uid], file_index) if verify_images else str(img_base / lateral[uid])
            if not f_path or not l_path:
                continue
            all_items.append({
                "id": f"iu_{uid}",
                "source": "iu_xray",
                "image_path": [f_path, l_path],
                "report": text,
                "mlc_labels": _iu_labels_with_mesh(text, meshes.get(uid, "")),
            })

        rng = random.Random(seed)
        rng.shuffle(all_items)
        n = len(all_items)
        n_test = int(0.1 * n)
        n_val = int(0.1 * n)
        splits["train"] = all_items[: n - n_val - n_test]
        splits["val"] = all_items[n - n_val - n_test : n - n_test]
        splits["test"] = all_items[n - n_test :]
        return splits

    if ann_json.is_file():
        with open(ann_json, encoding="utf-8") as f:
            raw = json.load(f)
        raw_splits = raw if isinstance(raw, dict) else {"train": raw}
        for sp_name in ("train", "val", "test"):
            for item in raw_splits.get(sp_name, []):
                text = clean_medical_text(item.get("report", ""))
                paths = item.get("image_path", [])
                if len(text) < 10 or not paths:
                    continue
                resolved = []
                for p in paths[:2]:
                    full = _resolve_iu_img(img_base, p, file_index)
                    if full is None and not verify_images:
                        full = str(img_base / p)
                    if full:
                        resolved.append(full)
                if not resolved:
                    continue
                if len(resolved) == 1:
                    resolved.append(resolved[0])
                splits[sp_name].append({
                    "id": f"iu_{item.get('id', '')}",
                    "source": "iu_xray",
                    "image_path": resolved,
                    "report": text,
                    "mlc_labels": _iu_labels_with_mesh(text),
                })
        return splits

    raise FileNotFoundError(
        f"Không tìm thấy indiana_reports.csv + indiana_projections.csv hoặc annotation.json trong {iu_dir}"
    )


def _remap_mimic_path(raw_path: str, mimic_img_root: str | None) -> str:
    if not mimic_img_root:
        return raw_path
    norm = raw_path.replace("\\", "/")
    marker = "/files/"
    if marker in norm:
        rel = norm.split(marker, 1)[1]
        cand1 = os.path.join(mimic_img_root, "files", rel)
        if os.path.isfile(cand1):
            return cand1
        return os.path.join(mimic_img_root, rel)
    return os.path.join(mimic_img_root, os.path.basename(norm))


def _load_json_or_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        content = f.read().strip()
    if not content:
        return []
    try:
        parsed = json.loads(content)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict):
            return list(parsed.values())[0] if parsed else []
    except json.JSONDecodeError:
        rows = []
        for line in content.splitlines():
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
        return rows
    return []


def load_mimic_samples(
    mimic_dir: str,
    mimic_img_root: str | None = None,
    max_train: int = 0,
    seed: int = 42,
    verify_images: bool = True,
) -> dict[str, list[dict]]:
    """Đọc MIMIC-CXR từ train.txt / val.txt / test.txt và chuẩn hóa về định dạng unified."""
    mimic_path = Path(mimic_dir)
    splits = {"train": [], "val": [], "test": []}

    for sp in ("train", "val", "test"):
        txt_file = mimic_path / f"{sp}.txt"
        if not txt_file.is_file():
            continue
        rows = _load_json_or_jsonl(txt_file)
        for item in rows:
            text = unwrap_mimic_report(item.get("report", item.get("text", "")))
            if len(text) < 10:
                continue
            frontal = str(item.get("frontal", "")).strip()
            lateral = str(item.get("lateral", "")).strip()
            if not frontal:
                continue
            f_path = _remap_mimic_path(frontal, mimic_img_root)
            l_path = _remap_mimic_path(lateral, mimic_img_root) if lateral else f_path
            if verify_images:
                if not os.path.isfile(f_path):
                    continue
                if not os.path.isfile(l_path):
                    l_path = f_path

            raw_mlc = item.get("mlc_labels")
            if isinstance(raw_mlc, list) and len(raw_mlc) == 14:
                mlc = [1.0 if float(x) > 0 else 0.0 for x in raw_mlc]
            else:
                mlc = rule_based_label(text)

            splits[sp].append({
                "id": f"mimic_{item.get('study_id', item.get('id', ''))}",
                "source": "mimic_cxr",
                "image_path": [f_path, l_path],
                "report": text,
                "mlc_labels": mlc,
            })

    if max_train > 0 and len(splits["train"]) > max_train:
        # Ưu tiên giữ toàn bộ ca có bệnh lý hiếm (12 lớp đầu != 0), phần còn lại lấy ngẫu nhiên ca bình thường
        rng = random.Random(seed)
        diseased = [x for x in splits["train"] if sum(x["mlc_labels"][:12]) > 0]
        normal = [x for x in splits["train"] if sum(x["mlc_labels"][:12]) == 0]
        rng.shuffle(diseased)
        rng.shuffle(normal)
        if len(diseased) >= int(max_train * 0.7):
            keep_d = diseased[: int(max_train * 0.7)]
            keep_n = normal[: max_train - len(keep_d)]
        else:
            keep_d = diseased
            keep_n = normal[: max_train - len(keep_d)]
        merged_train = keep_d + keep_n
        rng.shuffle(merged_train)
        splits["train"] = merged_train

    return splits


def compute_term_weights(tokenizer: SimpleTokenizer, train_reports: list[str]) -> torch.Tensor:
    counter = Counter()
    for r in train_reports:
        counter.update(tokenizer.tokenize(r, keep_punct=tokenizer.keep_punct))
    N = sum(counter.values()) + 1
    weights = torch.ones(len(tokenizer))
    for w, c in counter.items():
        if w in tokenizer.vocab:
            idx = tokenizer.vocab[w]
            weights[idx] = 1.0 + torch.log(torch.tensor(N / (1.0 + c))).item()
    # Giảm trọng số dấu câu phổ biến (.,) để mô hình tập trung vào thuật ngữ bệnh lý
    for punct in (".", ","):
        if punct in tokenizer.vocab:
            weights[tokenizer.vocab[punct]] = 0.5
    weights = weights / weights.mean().clamp_min(1e-8)
    return weights


def main():
    ap = argparse.ArgumentParser(description="Gộp dữ liệu IU-Xray (1 hoặc nhiều nguồn) + MIMIC-CXR thành bộ Unified cho DACN v2")
    ap.add_argument("--iu_dir", nargs="*", default=[], help="Một hoặc nhiều thư mục IU-Xray (CSV hoặc annotation.json)")
    ap.add_argument("--mimic_dir", default="", help="Thư mục chứa train.txt, val.txt, test.txt của MIMIC-CXR")
    ap.add_argument("--mimic_img_root", default="", help="Thư mục gốc chứa ảnh MIMIC trên Kaggle (nếu cần remap)")
    ap.add_argument("--out_dir", required=True, help="Thư mục xuất dữ liệu đã gộp")
    ap.add_argument("--max_len", type=int, default=60, help="Độ dài chuỗi tối đa")
    ap.add_argument("--min_freq", type=int, default=3, help="Tần suất từ tối thiểu trong vocab")
    ap.add_argument("--max_mimic_train", type=int, default=30000, help="Giới hạn số mẫu train MIMIC (0 = lấy toàn bộ)")
    ap.add_argument("--iu_repeat", type=int, default=2, help="Số lần nhân bản IU-Xray train khi gộp cùng MIMIC lớn")
    ap.add_argument("--no_verify_images", action="store_true", help="Bỏ kiểm tra tồn tại file ảnh trên đĩa")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not args.iu_dir and not args.mimic_dir:
        raise ValueError("Cần cung cấp ít nhất --iu_dir hoặc --mimic_dir.")

    verify = not args.no_verify_images
    merged = {"train": [], "val": [], "test": []}
    source_counts = {}

    if args.iu_dir:
        iu_dedup = {"train": [], "val": [], "test": []}
        seen_iu_keys = set()
        for iu_idx, one_iu_dir in enumerate(args.iu_dir):
            if not one_iu_dir:
                continue
            iu_splits = load_iu_xray_samples(one_iu_dir, seed=args.seed, verify_images=verify)
            source_counts[f"iu_xray_{iu_idx}"] = {k: len(v) for k, v in iu_splits.items()}
            # Giữ nguyên val/test trước để tránh rò rỉ dữ liệu trùng giữa 2 nguồn IU-Xray
            for sp in ("test", "val", "train"):
                for item in iu_splits[sp]:
                    im_key = _extract_im_key(item["id"]) or _extract_im_key(" ".join(item["image_path"]))
                    dedup_key = im_key if im_key else item["report"][:120].lower()
                    if dedup_key in seen_iu_keys:
                        continue
                    seen_iu_keys.add(dedup_key)
                    iu_dedup[sp].append(item)

        iu_train = iu_dedup["train"] * max(1, args.iu_repeat if args.mimic_dir else 1)
        merged["train"].extend(iu_train)
        merged["val"].extend(iu_dedup["val"])
        merged["test"].extend(iu_dedup["test"])
        print(f"[IU-Xray Merged/Dedup] Train/Val/Test = {len(iu_dedup['train'])}/{len(iu_dedup['val'])}/{len(iu_dedup['test'])}")

    if args.mimic_dir:
        mimic_splits = load_mimic_samples(
            args.mimic_dir,
            mimic_img_root=args.mimic_img_root or None,
            max_train=args.max_mimic_train,
            seed=args.seed,
            verify_images=verify,
        )
        source_counts["mimic_cxr"] = {k: len(v) for k, v in mimic_splits.items()}
        merged["train"].extend(mimic_splits["train"])
        merged["val"].extend(mimic_splits["val"])
        merged["test"].extend(mimic_splits["test"])
        print(f"[MIMIC-CXR] Train/Val/Test = {len(mimic_splits['train'])}/{len(mimic_splits['val'])}/{len(mimic_splits['test'])}")

    random.Random(args.seed).shuffle(merged["train"])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Xây vocab chỉ từ tập Train (giữ dấu câu ., )
    tokenizer = SimpleTokenizer(keep_punct=True)
    tokenizer.build_vocab([x["report"] for x in merged["train"]], min_freq=args.min_freq, keep_punct=True)
    tokenizer.save(str(out_dir / "vocab.json"))

    term_weights = compute_term_weights(tokenizer, [x["report"] for x in merged["train"]])
    torch.save(term_weights, out_dir / "term_weights.pt")

    with open(out_dir / "chexpert_labels.json", "w", encoding="utf-8") as f:
        json.dump(
            {"num_labels": len(CANONICAL_CHEXPERT_14), "classes": CANONICAL_CHEXPERT_14},
            f,
            indent=2,
            ensure_ascii=False,
        )

    label_pos_counts = [0] * len(CANONICAL_CHEXPERT_14)
    for sp in ("train", "val", "test"):
        processed = []
        for d in merged[sp]:
            if sp == "train":
                for i, val in enumerate(d["mlc_labels"]):
                    if val > 0.5:
                        label_pos_counts[i] += 1
            processed.append({
                "id": d["id"],
                "source": d["source"],
                "image_path": d["image_path"],
                "report": d["report"],
                "report_ids": tokenizer.encode(d["report"], args.max_len, keep_punct=True),
                "mlc_labels": d["mlc_labels"],
            })
        with open(out_dir / f"processed_{sp}.json", "w", encoding="utf-8") as f:
            json.dump(processed, f, ensure_ascii=False)

    stats = {
        "sources": source_counts,
        "merged_counts": {k: len(v) for k, v in merged.items()},
        "vocab_size": len(tokenizer),
        "train_chexpert_positives": dict(zip(CANONICAL_CHEXPERT_14, label_pos_counts)),
    }
    with open(out_dir / "dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"\n[DONE] Đã lưu bộ dữ liệu Unified tại: {out_dir}")
    print(f"  Merged Train/Val/Test: {len(merged['train'])}/{len(merged['val'])}/{len(merged['test'])}")
    print(f"  Vocab size: {len(tokenizer)}")


if __name__ == "__main__":
    main()
