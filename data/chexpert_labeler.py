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
    r"\b(?:no|not|without|nor|negative for|clear of|free of|absence of|"
    r"no evidence of|without evidence of|resolved|resolution of|ruled out|unlikely)\b"
)
NORMAL_SENTENCE_RE = re.compile(
    r"\b(?:within normal limits|unremarkable|lungs are clear|no acute|"
    r"normal heart size|heart size is normal|no focal|normal chest)\b"
)


def rule_based_label(report: str) -> list[float]:
    """
    Phân tích báo cáo tiếng Anh theo từng câu và trả về vector 14 phần tử [0.0/1.0]
    khớp chuẩn CANONICAL_CHEXPERT_14 (tự bật No Finding = 1 nếu không có bệnh lý 0..12).
    """
    text = re.sub(r"\s+", " ", (report or "").lower()).strip()
    labels = [0.0] * len(CANONICAL_CHEXPERT_14)
    if not text:
        labels[13] = 1.0
        return labels

    sentences = [s.strip() for s in re.split(r"[.;!?]+", text) if s.strip()]
    for sent in sentences:
        if NORMAL_SENTENCE_RE.search(sent) and "except" not in sent and "however" not in sent:
            # Nếu câu thuần bình thường mà không có mệnh đề ngoại lệ -> bỏ qua các từ khóa bệnh bên trong
            if not any(k in sent for k in ("cardiomegaly", "pneumonia", "edema", "fracture", "nodule", "catheter", "pacemaker", "sternotomy", "clips")):
                continue

        for idx, cls_name in enumerate(CANONICAL_CHEXPERT_14[:-1]):
            if labels[idx] == 1.0:
                continue
            for kw in KEYWORDS[cls_name]:
                for m in re.finditer(rf"\b{re.escape(kw)}\b", sent):
                    # Kiểm tra ngữ cảnh phủ định từ đầu mệnh đề gần nhất đến trước từ khóa
                    clause_start = max(sent.rfind(",", 0, m.start()), 0)
                    prefix = sent[clause_start:m.start()]
                    # Nếu trước từ khóa có phủ định (và không bị ngắt bởi "except"/"but")
                    if NEGATION_PREFIX_RE.search(prefix) and not re.search(r"\b(?:but|however|except)\b", prefix):
                        continue
                    labels[idx] = 1.0
                    break
                if labels[idx] == 1.0:
                    break

    # No Finding = 1 nếu không phát hiện bệnh lý nào trong 12 nhóm đầu (0..11; Support Devices có thể đi kèm bình thường)
    if sum(labels[:12]) == 0.0:
        labels[13] = 1.0
    return labels
