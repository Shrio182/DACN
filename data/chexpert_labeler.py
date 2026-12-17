# chexpert_labeler.py
# Bộ gán nhãn 14 bệnh lý CheXpert chuẩn quốc tế (khớp đúng thứ tự nhãn của MIMIC-CXR):
# 0: Enlarged Cardiomediastinum, 1: Cardiomegaly, 2: Lung Opacity, 3: Lung Lesion,
# 4: Edema, 5: Consolidation, 6: Pneumonia, 7: Atelectasis, 8: Pneumothorax,
# 9: Pleural Effusion, 10: Pleural Other, 11: Fracture, 12: Support Devices, 13: No Finding.

import re

CANONICAL_CHEXPERT_14 = [
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
    "No Finding",
]

# Giữ alias CHEXPERT_CLASSES để tương thích ngược với các module khác
CHEXPERT_CLASSES = CANONICAL_CHEXPERT_14

KEYWORDS = {
    "Enlarged Cardiomediastinum": [
        "mediastinal widening", "widened mediastinum", "enlarged mediastinum",
        "enlarged cardiomediastinal", "mediastinum is widened", "unfolded aorta",
    ],
    "Cardiomegaly": [
        "cardiomegaly", "enlarged heart", "heart is enlarged", "cardiac silhouette enlarged",
        "cardiac enlargement", "enlargement of the cardiac", "heart size enlarged",
        "borderline heart", "mildly enlarged heart",
    ],
    "Lung Opacity": [
        "opacity", "opacities", "opacification", "airspace disease", "infiltrate",
        "infiltrates", "haziness", "hazy", "interstitial prominence",
    ],
    "Lung Lesion": [
        "lung lesion", "nodule", "nodules", "nodular", "mass", "masses",
        "coin lesion", "pulmonary nodule", "granuloma", "granulomatous",
    ],
    "Edema": [
        "edema", "pulmonary edema", "vascular congestion", "cephalization",
        "vascular engorgement", "interstitial congestion", "chf",
    ],
    "Consolidation": [
        "consolidation", "consolidated", "consolidative",
    ],
    "Pneumonia": [
        "pneumonia", "pneumonic", "infectious process",
    ],
    "Atelectasis": [
        "atelectasis", "atelectatic", "plate-like", "discoid", "volume loss",
    ],
    "Pneumothorax": [
        "pneumothorax", "pneumothoraces", "hydropneumothorax", "pleural air",
    ],
    "Pleural Effusion": [
        "effusion", "effusions", "pleural fluid", "blunting of the costophrenic",
        "costophrenic angle blunting", "costophrenic blunting",
    ],
    "Pleural Other": [
        "pleural thickening", "pleural scar", "pleural plaque", "apical thickening",
        "fibrosis", "fibrotic", "scarring",
    ],
    "Fracture": [
        "fracture", "fractures", "rib deformity", "rib deformities", "broken rib",
    ],
    "Support Devices": [
        "catheter", "tube", "picc", "line", "pacemaker", "device", "stent",
        "drain", "prosthetic", "sternotomy", "clips", "wires", "tracheostomy",
    ],
}

NEGATION_PREFIX_RE = re.compile(
    r"\b(?:no|not|without|nor|neither|negative\s+for|clear\s+of|free\s+of|absence\s+of|"
    r"no\s+evidence\s+of|without\s+evidence\s+of|resolved|resolution\s+of|ruled\s+out|unlikely|absent)\b"
)
CONTRAST_SPLIT_RE = re.compile(
    r"\b(?:but|however|except|although|though|whereas|while)\b"
)
CLAUSE_BREAK_AFTER_NEG_RE = re.compile(
    r"(?:\b(?:is|are|was|were|seen|noted|present|identified|demonstrated|evident|detected|remains|persists)\s*,|"
    r",\s*there\s+(?:is|are|was|were)\b)"
)
POST_NEGATION_RE = re.compile(
    r"^(?:[^,.;!?]{0,40})\b(?<!not\s)(?:resolved|cleared|unlikely|absent|ruled\s+out|"
    r"considered\s+less\s+likely|less\s+likely|is\s+not\s+(?:seen|identified|present|evident|demonstrated|noted|detected)|"
    r"are\s+not\s+(?:seen|identified|present|evident|demonstrated|noted|detected)|"
    r"not\s+(?:seen|identified|present|evident|demonstrated|noted|detected))\b"
)
POST_NEGATION_DOUBLE_RE = re.compile(
    r"^(?:[^,.;!?]{0,40})\b(?:not\s+(?:excluded|ruled\s+out|resolved)|cannot\s+be\s+excluded)\b"
)


def _is_negated_occurrence(subclause: str, start: int, end: int) -> bool:
    """Kiểm tra ngữ cảnh phủ định trước và sau từ khóa trong cùng mệnh đề (không bị ngắt bởi dấu phẩy liệt kê)."""
    prefix = subclause[:start]
    neg_matches = list(NEGATION_PREFIX_RE.finditer(prefix))
    if neg_matches:
        last_neg = neg_matches[-1]
        between = prefix[last_neg.end():]
        # Dấu phẩy liệt kê ("no consolidation, pneumothorax, or pleural effusion") vẫn giữ nguyên phủ định;
        # chỉ ngắt phủ định khi có mệnh đề khẳng định mới sau dấu phẩy (vd: "no effusion is seen, mild cardiomegaly...").
        if not CLAUSE_BREAK_AFTER_NEG_RE.search(between):
            return True

    suffix = subclause[end:]
    if POST_NEGATION_DOUBLE_RE.search(suffix):
        return False
    if POST_NEGATION_RE.search(suffix):
        return True
    return False


def rule_based_label(report: str) -> list[float]:
    """
    Phân tích báo cáo tiếng Anh theo từng câu/mệnh đề và trả về vector 14 phần tử [0.0/1.0]
    khớp chuẩn CANONICAL_CHEXPERT_14 (tự bật No Finding = 1 nếu không có bệnh lý 0..11).
    """
    text = re.sub(r"\s+", " ", (report or "").lower()).strip()
    labels = [0.0] * len(CANONICAL_CHEXPERT_14)
    if not text:
        labels[13] = 1.0
        return labels

    sentences = [s.strip() for s in re.split(r"[.;!?]+", text) if s.strip()]
    for sent in sentences:
        subclauses = [sc.strip() for sc in CONTRAST_SPLIT_RE.split(sent) if sc.strip()]
        for sub in subclauses:
            for idx, cls_name in enumerate(CANONICAL_CHEXPERT_14[:-1]):
                if labels[idx] == 1.0:
                    continue
                for kw in KEYWORDS[cls_name]:
                    for m in re.finditer(rf"\b{re.escape(kw)}\b", sub):
                        if _is_negated_occurrence(sub, m.start(), m.end()):
                            continue
                        labels[idx] = 1.0
                        break
                    if labels[idx] == 1.0:
                        break

    # No Finding = 1 nếu không phát hiện bệnh lý nào trong 12 nhóm đầu (0..11; Support Devices có thể đi kèm bình thường)
    if sum(labels[:12]) == 0.0:
        labels[13] = 1.0
    return labels
