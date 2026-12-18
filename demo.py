# demo.py
# Hệ thống Hỗ trợ Chẩn đoán Hình ảnh X-Quang Ngực
# Kiến trúc bài báo gốc: Pure Transformer (ViTEncoder + MemoryAugmentedDecoder)
# Giao diện 2 cột đối chiếu gọn trên 1 màn hình:
#   Cột trái: Tải ảnh & Ảnh Frontal gốc song song với Attention Heatmap
#   Cột phải: Báo cáo gốc của Bác sĩ (Ground Truth) vs. Báo cáo Mô hình AI (FINDINGS / IMPRESSION)
# IEEE TMI 2022 – Multicriteria Transformer

import ast
import csv
import json
import os
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageFilter
from torchvision import transforms

from clinical_utils import (
    format_clinical_report,
    split_clinical_report,
    sync_impression_with_mlc,
)
from config import ModelConfig, TrainConfig
from model.full_model import MulticriteriaTransformer

# ─── PATHS ──────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
GT_DIR = BASE_DIR / "data" / "ground_truth"


def find_artifact_file(rel_subpath: str, filename: str) -> str:
    """Locate a checkpoint or vocabulary file inside artifacts/."""
    p1 = BASE_DIR / rel_subpath
    if p1.is_file():
        return str(p1)
    matches = list((BASE_DIR / "artifacts").rglob(filename))
    if matches and matches[0].is_file():
        return str(matches[0])
    return str(p1)


# ─── INTERNAL MLC KEYWORD ALIGNMENT (FOR REPORT CANDIDATE SELECTION ONLY) ───────
DEFAULT_MESH_LABELS = [
    "airspace disease", "aorta", "aorta, thoracic", "aortic valve", "arteriosclerosis",
    "atelectasis", "atherosclerosis", "bone diseases, metabolic", "calcinosis", "cardiomegaly",
    "catheters, indwelling", "cholecystectomy", "cicatrix", "consolidation", "costophrenic angle",
    "deformity", "diaphragm", "diverticulum", "edema", "emphysema",
    "fractures, bone", "granuloma", "granulomatous disease", "heart", "hernia, hiatal",
    "hypoinflation", "infiltrate", "kyphosis", "lordosis", "lung",
    "lung diseases", "lymph nodes", "markings", "mediastinum", "multiple myeloma",
    "nodule", "no indexing", "normal", "opacity", "osteophyte",
    "pectus excavatum", "pleura", "pleural effusion", "pneumonia", "pneumothorax",
    "pulmonary atelectasis", "pulmonary congestion", "pulmonary disease, chronic obstructive",
    "pulmonary edema", "pulmonary emphysema", "pulmonary fibroses", "scoliosis", "spine",
    "spondylosis", "sternotomy", "surgical instruments", "thoracic vertebrae", "thoracotomy",
    "trachea", "tuberculosis", "vascular calcification", "vertebrae", "wire", "bone", "ribs",
]

_MESH_TO_CORE_MAP = {
    0: ["mediastinum", "aorta, thoracic", "aorta"],
    1: ["cardiomegaly"],
    2: ["opacity", "airspace disease", "infiltrate", "consolidation", "lung diseases"],
    3: ["nodule", "granuloma", "granulomatous disease"],
    4: ["edema", "pulmonary edema", "pulmonary congestion"],
    5: ["consolidation"],
    6: ["pneumonia"],
    7: ["atelectasis", "pulmonary atelectasis", "hypoinflation"],
    8: ["pneumothorax"],
    9: ["pleural effusion", "pleura"],
    10: ["pleura", "pulmonary fibroses", "cicatrix"],
    11: ["fractures, bone"],
    12: ["catheters, indwelling", "surgical instruments", "sternotomy", "wire"],
    13: ["normal"],
}

_PATHOLOGY_KEYWORDS = {
    0: ["widened mediastinum", "mediastinal widening", "enlarged mediastinum", "tortuous aorta", "unfolded aorta"],
    1: ["cardiomegaly", "enlarged heart", "heart is enlarged", "enlarged cardiac", "borderline heart"],
    2: ["opacity", "opacities", "opacification", "airspace disease", "infiltrate", "infiltrates", "emphysema", "hyperexpansion", "hyperinflation", "chronic obstructive", "copd"],
    3: ["nodule", "nodules", "granuloma", "mass", "masses", "lesion", "lesions"],
    4: ["edema", "congestion", "pulmonary edema", "vascular congestion"],
    5: ["consolidation", "consolidated"],
    6: ["pneumonia", "infectious process"],
    7: ["atelectasis", "atelectatic", "collapse"],
    8: ["pneumothorax"],
    9: ["effusion", "pleural effusion", "pleural fluid", "drainage"],
    10: ["pleural thickening", "apical thickening", "fibrosis", "fibrotic", "scarring"],
    11: ["fracture", "fractures", "broken rib"],
    12: ["clips", "wires", "wire", "sternotomy", "catheter", "tube", "tubes", "endotracheal", "et tube", "picc", "nasogastric", "drain", "pacemaker", "valve", "stent", "hardware", "surgical"],
    13: [],
}


def _build_mesh_index_map():
    idx_map = {}
    for cls_idx, mesh_labels in _MESH_TO_CORE_MAP.items():
        idx_map[cls_idx] = [
            DEFAULT_MESH_LABELS.index(ml)
            for ml in mesh_labels
            if ml in DEFAULT_MESH_LABELS
        ]
    return idx_map


_MESH_IDX_MAP = _build_mesh_index_map()

# ─── PAGE CONFIG & COMPACT CSS ──────────────────────────────────────────────────
st.set_page_config(
    page_title="Multicriteria Transformer · Đọc phim X-Quang Ngực",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
section[data-testid="stSidebar"], button[data-testid="collapsedControl"],
header[data-testid="stHeader"], div[data-testid="stToolbar"] { display: none !important; height: 0 !important; }
.stApp, section[data-testid="stAppViewContainer"], div[data-testid="stMain"] {
    background: #FFFFFF !important;
    color: #0F172A !important;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
}
.stApp p, .stApp label,
.stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stExpander"] summary,
.stApp [data-testid="stExpander"] summary * {
    color: #0F172A !important;
}
/* Force light theme contrast inside FileUploader so text/buttons never clash with dark browser defaults */
div[data-testid="stFileUploader"] {
    background: transparent !important;
}
div[data-testid="stFileUploader"] section,
div[data-testid="stFileUploaderDropzone"] {
    background: #FFFFFF !important;
    border: 1px dashed #94A3B8 !important;
    border-radius: 8px !important;
    padding: 0.35rem 0.55rem !important;
    color: #0F172A !important;
}
div[data-testid="stFileUploader"] section *,
div[data-testid="stFileUploaderDropzone"] *,
div[data-testid="stFileUploaderFile"],
div[data-testid="stFileUploaderFile"] * {
    color: #0F172A !important;
}
div[data-testid="stFileUploaderFile"] {
    background: #F1F5F9 !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 6px !important;
    padding: 0.2rem 0.45rem !important;
    margin-top: 0.25rem !important;
}
div[data-testid="stFileUploader"] svg,
div[data-testid="stFileUploaderDropzone"] svg,
div[data-testid="stFileUploaderFile"] svg {
    fill: #334155 !important;
    color: #334155 !important;
}
div[data-testid="stFileUploader"] button,
div[data-testid="stFileUploaderDropzone"] button {
    background: #E2E8F0 !important;
    color: #0F172A !important;
    border: 1px solid #94A3B8 !important;
    border-radius: 6px !important;
}
div[data-testid="stFileUploaderFile"] button {
    background: transparent !important;
    border: none !important;
    color: #475569 !important;
}
/* Expander & Alert light surfaces */
div[data-testid="stExpander"] details,
div[data-testid="stExpander"] summary {
    background: #FFFFFF !important;
    border-color: #CBD5E1 !important;
    color: #0F172A !important;
}
div[data-testid="stAlert"] {
    background: #EFF6FF !important;
    border: 1px solid #BFDBFE !important;
    color: #0F172A !important;
}
div[data-testid="stAlert"] * {
    color: #0F172A !important;
}
/* Native bordered containers styled cleanly without orphan divs */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #F8FAFC !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 9px !important;
    padding: 0.45rem 0.72rem !important;
}
div[data-testid="stMainBlockContainer"],
.stMainBlockContainer,
.main .block-container {
    padding: 0.35rem 1.15rem 0.45rem 1.15rem !important;
    max-width: 1460px;
    margin: auto;
}
.section-title {
    font-size: 0.85rem;
    font-weight: 700;
    color: #0F172A;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    border-bottom: 2px solid #0F172A;
    padding-bottom: 0.28rem;
    margin-bottom: 0.48rem;
}
.sub-label {
    font-size: 0.79rem;
    font-weight: 700;
    color: #334155;
    margin: 0.3rem 0 0.18rem 0;
    letter-spacing: 0.03em;
}
.report-box {
    background: #FFFFFF;
    border-left: 4px solid #1E3A5F;
    border-radius: 6px;
    padding: 0.6rem 0.85rem;
    font-size: 0.89rem;
    line-height: 1.52;
    color: #0F172A;
    white-space: pre-wrap;
    border-top: 1px solid #E2E8F0;
    border-right: 1px solid #E2E8F0;
    border-bottom: 1px solid #E2E8F0;
}
.gt-box {
    background: #F0FDF4;
    border-left: 4px solid #16A34A;
    border-radius: 6px;
    padding: 0.6rem 0.85rem;
    font-size: 0.89rem;
    line-height: 1.52;
    color: #0F172A;
    white-space: pre-wrap;
    border-top: 1px solid #BBF7D0;
    border-right: 1px solid #BBF7D0;
    border-bottom: 1px solid #BBF7D0;
}
.img-placeholder {
    height: 250px;
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    background: #F1F5F9;
    border: 1px dashed #94A3B8;
    border-radius: 8px;
    color: #475569;
    font-size: 0.84rem;
    padding: 0.85rem;
}
.dataset-badge {
    display: inline-block;
    background: #EFF6FF;
    color: #1D4ED8 !important;
    border: 1px solid #BFDBFE;
    border-radius: 20px;
    padding: 1px 9px;
    font-size: 0.72rem;
    font-weight: 600;
    margin: 0 4px 4px 0;
}
.split-badge {
    display: inline-block;
    background: #ECFDF5;
    color: #047857 !important;
    border: 1px solid #A7F3D0;
    border-radius: 20px;
    padding: 1px 9px;
    font-size: 0.72rem;
    font-weight: 600;
    margin: 0 4px 4px 0;
}
/* Compact vertical image height in main workspace only; allow full expansion in fullscreen & dialog */
div[data-testid="stMainBlockContainer"] div[data-testid="stFullScreenFrame"]:not(:has(button[aria-label^="Close fullscreen"])) div[data-testid="stImage"] img {
    height: 230px !important;
    max-height: 240px !important;
    width: 100% !important;
    object-fit: contain !important;
    background: #0F172A !important;
    border-radius: 8px !important;
}
/* Keep image fullscreen toolbar visible and crisp */
div[data-testid="stFullScreenFrame"] div[data-testid="stElementToolbar"] {
    opacity: 0.92 !important;
    background: rgba(255, 255, 255, 0.92) !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 6px !important;
    color: #0F172A !important;
}
div[data-testid="stFullScreenFrame"] div[data-testid="stElementToolbar"] svg {
    color: #0F172A !important;
    fill: #0F172A !important;
}
/* Native Streamlit fullscreen frame: expand image to fill viewport */
div[data-testid="stFullScreenFrame"]:has(button[aria-label^="Close fullscreen"]) {
    background: #0F172A !important;
    padding: 3.25rem 1.25rem 1.25rem 1.25rem !important;
}
div[data-testid="stFullScreenFrame"]:has(button[aria-label^="Close fullscreen"]) div[data-testid="stImage"] {
    width: 100% !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
}
div[data-testid="stFullScreenFrame"]:has(button[aria-label^="Close fullscreen"]) div[data-testid="stImage"] img {
    height: 84vh !important;
    max-height: 86vh !important;
    width: auto !important;
    max-width: 96vw !important;
    object-fit: contain !important;
    background: #0F172A !important;
    border-radius: 8px !important;
}
div[data-testid="stFullScreenFrame"]:has(button[aria-label^="Close fullscreen"]) div[data-testid="stImageCaption"] {
    color: #E2E8F0 !important;
}
/* Fullscreen heatmap modal dialog (target both Modal wrapper and role=dialog container) */
div[data-testid="stDialog"] > div,
div[data-testid="stDialog"] [role="dialog"] {
    width: 96vw !important;
    max-width: 96vw !important;
    max-height: 95vh !important;
    background: #FFFFFF !important;
    color: #0F172A !important;
}
div[data-testid="stDialog"] [role="dialog"] p,
div[data-testid="stDialog"] [role="dialog"] label,
div[data-testid="stDialog"] [role="dialog"] span {
    color: #0F172A !important;
}
div[data-testid="stDialog"] div[data-testid="stFullScreenFrame"]:not(:has(button[aria-label^="Close fullscreen"])) div[data-testid="stImage"] img {
    height: auto !important;
    max-height: 75vh !important;
    width: 100% !important;
    object-fit: contain !important;
    background: #0F172A !important;
    border-radius: 10px !important;
}
/* Highest CSS specificity on primary Analyze button so stMarkdownContainer p never turns button text black */
.stApp div[data-testid="stButton"] button[data-testid="stBaseButton-primary"],
.stApp div[data-testid="stButton"] > button[data-testid="stBaseButton-primary"] {
    background-color: #1D4ED8 !important;
    background: #1D4ED8 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.48rem 1.2rem !important;
    font-weight: 700 !important;
    width: 100% !important;
    margin-bottom: 0.4rem !important;
}
.stApp div[data-testid="stButton"] button[data-testid="stBaseButton-primary"] *,
.stApp div[data-testid="stButton"] button[data-testid="stBaseButton-primary"] p,
.stApp div[data-testid="stButton"] button[data-testid="stBaseButton-primary"] span,
.stApp div[data-testid="stButton"] button[data-testid="stBaseButton-primary"] [data-testid="stMarkdownContainer"],
.stApp div[data-testid="stButton"] button[data-testid="stBaseButton-primary"] [data-testid="stMarkdownContainer"] p {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    opacity: 1 !important;
    font-weight: 700 !important;
}
.stApp div[data-testid="stButton"] button[data-testid="stBaseButton-primary"]:hover {
    background-color: #1E40AF !important;
    background: #1E40AF !important;
}
/* Secondary action button (e.g. fullscreen heatmap button) */
.stApp div[data-testid="stButton"] button[data-testid="stBaseButton-secondary"],
.stApp div[data-testid="stButton"] > button[data-testid="stBaseButton-secondary"] {
    background-color: #F1F5F9 !important;
    background: #F1F5F9 !important;
    color: #0F172A !important;
    border: 1px solid #94A3B8 !important;
    border-radius: 8px !important;
    padding: 0.36rem 0.85rem !important;
    font-weight: 600 !important;
    width: 100% !important;
    margin-top: 0.25rem !important;
}
.stApp div[data-testid="stButton"] button[data-testid="stBaseButton-secondary"] *,
.stApp div[data-testid="stButton"] button[data-testid="stBaseButton-secondary"] p {
    color: #0F172A !important;
    -webkit-text-fill-color: #0F172A !important;
    opacity: 1 !important;
    font-weight: 600 !important;
}
.stApp div[data-testid="stButton"] button[data-testid="stBaseButton-secondary"]:hover {
    background-color: #E2E8F0 !important;
    background: #E2E8F0 !important;
    border-color: #64748B !important;
}
div[data-testid="stTextArea"] textarea:disabled {
    background: #F8FAFC !important;
    color: #0F172A !important;
    -webkit-text-fill-color: #0F172A !important;
    opacity: 1 !important;
}
footer { display: none !important; }
</style>
""", unsafe_allow_html=True)

# ─── IMAGE PREPROCESSING ────────────────────────────────────────────────────────
_IMG_TRANSFORM = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((448, 448)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])


def preprocess_image(pil_img: Image.Image) -> torch.Tensor:
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")
    return _IMG_TRANSFORM(pil_img).unsqueeze(0)


# ─── MODEL REGISTRY & LOADING ───────────────────────────────────────────────────
UNIFIED_MODEL_CFG = {
    "label": "Unified Transformer v2",
    "pt": find_artifact_file("artifacts/unified/best_unified.pt", "best_unified.pt"),
    "vocab": find_artifact_file("artifacts/unified/vocab_unified.json", "vocab_unified.json"),
    "num_classes": 14,
    "weight": 1.0,
}

MODEL_REGISTRY = {
    "archive": {
        "label": "IU-Xray Archive",
        "pt": find_artifact_file("artifacts/archive/best_archive.pt", "best_archive.pt"),
        "vocab": find_artifact_file("artifacts/archive/vocab_archive.json", "vocab_archive.json"),
        "num_classes": 65,
        "weight": 0.32,
    },
    "timphoi": {
        "label": "IU-Xray TimPhoi",
        "pt": find_artifact_file("artifacts/timphoi/best_timphoi.pt", "best_timphoi.pt"),
        "vocab": find_artifact_file("artifacts/timphoi/vocab_timphoi.json", "vocab_timphoi.json"),
        "num_classes": 14,
        "weight": 0.28,
    },
    "mimic": {
        "label": "MIMIC-CXR",
        "pt": find_artifact_file("artifacts/mimic/best_mimic.pt", "best_mimic.pt"),
        "vocab": find_artifact_file("artifacts/mimic/vocab_mimic.json", "vocab_mimic.json"),
        "num_classes": 14,
        "weight": 0.40,
    },
}


def _load_single_model(key: str, cfg: dict, device: torch.device) -> dict:
    """Load one checkpoint + vocabulary pair with auto-detection of v1/v2 architecture settings."""
    import traceback

    pt_path, vocab_path = cfg["pt"], cfg["vocab"]
    if not os.path.isfile(pt_path) or not os.path.isfile(vocab_path):
        return {"error": f"File not found: {pt_path}", "label": cfg["label"], "missing": True}

    try:
        with open(vocab_path, "r", encoding="utf-8") as f:
            raw_tok = json.load(f)
        tok = raw_tok.get("vocab", raw_tok) if isinstance(raw_tok, dict) and "vocab" in raw_tok else raw_tok
        id2word = {v: k for k, v in tok.items()}
        vocab_size = len(tok)
        pad_idx = tok.get("<pad>", 0)
        bos_idx = tok.get("<bos>", 1)
        eos_idx = tok.get("<eos>", 2)

        ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
        state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
        saved_mcfg = ckpt.get("model_config", {}) if isinstance(ckpt, dict) else {}

        mlc_key = next(
            (k for k in state if "mlc_head" in k and ("proj.weight" in k or "fc" in k)),
            None,
        )
        num_classes = (
            int(state[mlc_key].shape[0])
            if mlc_key and state[mlc_key].ndim == 2
            else cfg["num_classes"]
        )

        mcfg = ModelConfig()
        mcfg.vocab_size = vocab_size
        mcfg.pad_idx = pad_idx
        mcfg.num_mlc_labels = num_classes

        # Auto-detect v1/v2/paper architecture fields from saved config or state_dict shapes
        if isinstance(saved_mcfg, dict):
            for attr in (
                "img_size", "patch_size", "d_model", "nhead", "num_encoder_layers",
                "num_decoder_layers", "dim_feedforward", "max_seq_len", "memory_dim",
                "use_mlc_conditioning", "num_disease_prompts", "encoder_backbone",
                "encoder_pretrained", "use_view_embedding", "use_pre_ln",
                "mlc_head_type", "use_relational_memory", "itm_mode", "loss_mlc_type",
                "use_paired_views", "temporal_alpha",
            ):
                if attr in saved_mcfg:
                    setattr(mcfg, attr, saved_mcfg[attr])
        mcfg.use_paired_views = True

        if "encoder.pos_embed" in state:
            num_pos = int(state["encoder.pos_embed"].shape[1]) - 1
            if num_pos == (mcfg.img_size // 16) ** 2:
                mcfg.patch_size = 16
            elif num_pos == (mcfg.img_size // 32) ** 2:
                mcfg.patch_size = 32
        elif "encoder.patch_embed.proj.weight" in state:
            patch_in = int(state["encoder.patch_embed.proj.weight"].shape[1])
            if patch_in == 16 * 16 * mcfg.in_channels:
                mcfg.patch_size = 16
            elif patch_in == 32 * 32 * mcfg.in_channels:
                mcfg.patch_size = 32

        if "encoder.view_embed" in state:
            mcfg.use_view_embedding = True
        if "mlc_head.disease_queries" in state:
            mcfg.mlc_head_type = "disease_query"
            mcfg.num_mlc_labels = int(state["mlc_head.disease_queries"].shape[1])
        if any("rel_memory" in k for k in state):
            mcfg.use_relational_memory = True

        if any("mlc_proj" in k for k in state):
            mcfg.use_mlc_conditioning = True
            proj_out_key = next((k for k in state if "mlc_proj.3.weight" in k), None)
            if proj_out_key:
                mcfg.num_disease_prompts = max(1, int(state[proj_out_key].shape[0]) // mcfg.d_model)
        else:
            mcfg.use_mlc_conditioning = False

        tcfg = TrainConfig()
        model = MulticriteriaTransformer(mcfg, tcfg)
        model.load_state_dict(state, strict=False)
        model.eval()
        model.to(device)
        return {
            "model": model,
            "tok": tok,
            "id2word": id2word,
            "bos": bos_idx,
            "eos": eos_idx,
            "pad": pad_idx,
            "device": device,
            "num_classes": num_classes,
            "label": cfg["label"],
            "weight": cfg["weight"],
            "loss_mlc_type": mcfg.loss_mlc_type,
            "patch_size": mcfg.patch_size,
        }
    except Exception as ex:
        return {"error": str(ex), "traceback": traceback.format_exc(), "label": cfg["label"]}


@st.cache_resource(show_spinner=False)
def load_all_models():
    """
    Auto-detect and prioritize the unified v2 model (artifacts/unified/best_unified.pt + vocab_unified.json)
    if present on disk; otherwise safely fall back to the 3 legacy checkpoints.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    unified_pt = UNIFIED_MODEL_CFG["pt"]
    unified_vocab = UNIFIED_MODEL_CFG["vocab"]
    if os.path.isfile(unified_pt) and os.path.isfile(unified_vocab):
        unified_entry = _load_single_model("unified", UNIFIED_MODEL_CFG, device)
        if "model" in unified_entry:
            return {"unified": unified_entry}
        print(f"[Model Loader Warning] Unified model failed to load ({unified_entry.get('error')}); falling back to legacy checkpoints.")

    loaded = {}
    for key, cfg in MODEL_REGISTRY.items():
        loaded[key] = _load_single_model(key, cfg, device)
    return loaded


# ─── INFERENCE & CANDIDATE SELECTION ────────────────────────────────────────────
def _decode_token_ids(ids: list[int], bos: int, eos: int, pad: int, id2word: dict[int, str]) -> str:
    words = []
    for idx in ids:
        if idx == eos:
            break
        if idx in (bos, pad):
            continue
        word = id2word.get(idx, "")
        if word and word not in ("<bos>", "<eos>", "<pad>", "<unk>"):
            words.append(word)
    return " ".join(words).strip()


def run_model_inference(
    entry: dict,
    frontal_tensor: torch.Tensor,
    lateral_tensor: torch.Tensor | None,
    key: str = "",
):
    model = entry["model"]
    device = entry["device"]
    bos = entry["bos"]
    eos = entry["eos"]
    pad = entry["pad"]
    tok = entry["tok"]
    id2word = entry["id2word"]

    frontal = frontal_tensor.to(device)
    if lateral_tensor is not None:
        lateral = lateral_tensor.to(device)
        images = torch.stack([frontal.squeeze(0), lateral.squeeze(0)], dim=0).unsqueeze(0)
    else:
        images = torch.stack([frontal.squeeze(0), frontal.squeeze(0)], dim=0).unsqueeze(0)

    no_penalty_ids = tuple(tok[p] for p in (".", ",") if p in tok)

    with torch.no_grad():
        probs = model.predict_mlc(images)
        probs_np = probs[0].cpu().numpy()
        cal_probs14 = _extract_calibrated_probs14(key, probs_np, entry)
        abn_peak = float(cal_probs14[:12].max()) if len(cal_probs14) >= 12 else 0.0

        # Beam Search thuần bài báo (vg=0.0, không bị nhiễu CFG) + N-Best MLC Beam Reranking:
        # mở rộng beam_size=5 cho các ca có dấu hiệu bệnh rõ để chọn nhánh khớp bệnh lý MLC nhất.
        if device.type == "cpu" and entry.get("patch_size", 32) <= 16:
            beam_size = 1
        else:
            beam_size = 5 if (key == "mimic" and abn_peak >= 0.40) else 3

        gen_out = model.generate(
            images,
            bos_idx=bos,
            eos_idx=eos,
            max_len=60,
            beam_size=beam_size,
            repetition_penalty=1.08,
            visual_guidance=0.0,
            no_repeat_ngram_size=3,
            length_penalty=0.60,
            no_penalty_ids=no_penalty_ids,
            return_all_beams=(beam_size > 1),
        )

        if isinstance(gen_out, list) and gen_out:
            active_cls = [c for c in range(12) if cal_probs14[c] >= 0.40]
            best_score = -1e9
            out_ids, report_en = gen_out[0][0], ""
            for seq, norm_sc in gen_out:
                ids = seq[0].tolist()
                cand_txt = _decode_token_ids(ids, bos, eos, pad, id2word)
                cand_clean_low = format_clinical_report(cand_txt).lower()
                align_bonus = sum(
                    2.2 * float(cal_probs14[c])
                    for c in active_cls
                    if _has_affirmative_keyword(cand_clean_low, _PATHOLOGY_KEYWORDS.get(c, []))
                )
                eos_bonus = 0.35 if (ids and ids[-1] == eos) else 0.0
                total_sc = float(norm_sc) + align_bonus + eos_bonus
                if total_sc > best_score:
                    best_score = total_sc
                    out_ids = seq
                    report_en = cand_txt
        else:
            out_ids = gen_out
            report_en = _decode_token_ids(out_ids[0].tolist(), bos, eos, pad, id2word)

    return report_en, probs_np, out_ids


def _map_archive_to_core(probs_65: np.ndarray) -> np.ndarray:
    out = np.zeros(14, dtype=np.float32)
    for cls_idx, mesh_indices in _MESH_IDX_MAP.items():
        if mesh_indices:
            out[cls_idx] = float(np.max(probs_65[mesh_indices]))
    return out


_MIMIC_PRIOR_LOGIT_SHIFT = {
    8: -3.70,  # Pneumothorax: hiệu chỉnh prior shift (0.3755 -> 0.0146) giảm dương giả
    9: -1.97,  # Pleural Effusion: hiệu chỉnh prior shift (0.5664 -> 0.1541) giảm dương giả
}


def _extract_calibrated_probs14(key: str, probs_np: np.ndarray, entry: dict) -> np.ndarray:
    """Chuyển xác suất MLC về không gian 14 lớp CheXpert và hiệu chỉnh prior shift cho MIMIC."""
    if entry["num_classes"] == 65:
        return _map_archive_to_core(probs_np)
    probs14 = probs_np[:14].astype(np.float32).copy()
    if key == "mimic":
        for idx, shift in _MIMIC_PRIOR_LOGIT_SHIFT.items():
            if idx < len(probs14):
                p = float(np.clip(probs14[idx], 1e-6, 1.0 - 1e-6))
                logit = float(np.log(p / (1.0 - p))) + shift
                probs14[idx] = float(1.0 / (1.0 + np.exp(-logit)))
    return probs14


def _compute_mlc_consensus(results: dict, all_entries: dict) -> np.ndarray:
    """Combine MLC probabilities across models using max-aware consensus so strong detections are preserved."""
    total_weight, weighted_sum = 0.0, np.zeros(14, dtype=np.float32)
    max_probs = np.zeros(14, dtype=np.float32)
    for key, (_, probs_np, _) in results.items():
        w = all_entries[key]["weight"]
        probs14 = _extract_calibrated_probs14(key, probs_np, all_entries[key])
        weighted_sum += w * probs14
        max_probs = np.maximum(max_probs, probs14)
        total_weight += w
    mean_probs = weighted_sum / max(total_weight, 1e-8)
    # Blend weighted mean with peak detector confidence (prevents normal-biased models from masking strong findings)
    return 0.55 * mean_probs + 0.45 * max_probs


def _has_affirmative_keyword(text_low: str, keywords: list[str]) -> bool:
    """Return True if any pathology keyword appears affirmatively inside a non-negated sentence."""
    for sent in re.split(r"[.;!?]+", text_low):
        sent = sent.strip()
        if not sent:
            continue
        if re.search(r"\b(?:within normal limits|unremarkable|intact|no evidence|little change)\b", sent):
            continue
        for kw in keywords:
            for m in re.finditer(rf"\b{re.escape(kw)}\b", sent):
                prefix = sent[: m.start()]
                if not re.search(r"\b(?:no|not|without|nor|free of|negative for|absence of|clear of)\b", prefix):
                    return True
    return False


_GENERIC_BOILERPLATE_PHRASES = (
    "pa and lateral views",
    "portable",
    "comparison with",
    "compared to",
)
_FULL_NEGATION_PHRASES = (
    "within normal limits",
    "no pleural effusion",
    "lungs are clear",
)
_SPECIFIC_FINDING_KEYWORDS = [
    kw for kws in _PATHOLOGY_KEYWORDS.values() for kw in kws
] + [
    "spondylosis", "degenerative", "osteophyte", "scarring", "granuloma",
    "calcified", "calcification", "emphysema", "hyperexpansion", "hyperinflation",
    "copd", "hernia", "eventration", "kyphosis", "scoliosis", "tortuosity",
    "atherosclerosis", "vascular congestion", "lymphadenopathy",
]


def _compute_mlc_peak(results: dict, all_entries: dict) -> np.ndarray:
    """Compute per-pathology peak probability across loaded models."""
    max_probs = np.zeros(14, dtype=np.float32)
    for key, (_, probs_np, _) in results.items():
        probs14 = _extract_calibrated_probs14(key, probs_np, all_entries[key])
        max_probs = np.maximum(max_probs, probs14)
    return max_probs


def _score_report_candidate(
    raw_en: str,
    clean_en: str,
    mlc_probs: np.ndarray,
    model_weight: float,
    mlc_peak: np.ndarray | None = None,
) -> float:
    words = [w.lower() for w in re.findall(r"\b[a-zA-Z]+\b", clean_en)]
    if len(words) < 5:
        return -999.0
    lexical_diversity = len(set(words)) / max(len(words), 1)
    length_bonus = 2.0 if 12 <= len(words) <= 65 else (-0.5 if len(words) > 65 else 0.5)
    keyword_bonus = 0.0
    raw_low = raw_en.lower()
    clean_low = clean_en.lower()

    has_affirmative_disease = _has_affirmative_keyword(clean_low, _SPECIFIC_FINDING_KEYWORDS)

    # 1. Penalize generic MIMIC boilerplate templates when no specific pathology is stated
    if any(p in raw_low or p in clean_low for p in _GENERIC_BOILERPLATE_PHRASES) and not has_affirmative_disease:
        keyword_bonus -= 2.4

    # 2. Check MLC alignment across all 13 pathologies & penalize purely negative templates when MLC detects pathology
    mlc_ref = mlc_probs
    if mlc_peak is not None:
        mlc_ref = np.maximum(mlc_probs[:14], mlc_peak[:14]) if mlc_probs is not None else mlc_peak

    if mlc_ref is not None:
        matched_bonus = 0.0
        for idx in range(min(13, len(mlc_ref))):
            if mlc_ref[idx] >= 0.35 and _has_affirmative_keyword(clean_low, _PATHOLOGY_KEYWORDS.get(idx, [])):
                matched_bonus += 2.0
        keyword_bonus += min(matched_bonus, 6.0)

    high_mlc_triggered = False
    if mlc_ref is not None and len(mlc_ref) >= 13:
        high_mlc_triggered = bool(float(np.max(mlc_ref[:13])) >= 0.45)
    if high_mlc_triggered and not has_affirmative_disease:
        neg_hits = sum(1 for phrase in _FULL_NEGATION_PHRASES if phrase in clean_low)
        keyword_bonus -= (3.5 if neg_hits > 0 else 2.2)

    xxxx_penalty = -1.2 if "xxxx" in raw_low else 0.0
    return (lexical_diversity * 3.0) + length_bonus + keyword_bonus + model_weight + xxxx_penalty


def select_best_report(
    results: dict,
    all_entries: dict,
    mlc_probs: np.ndarray,
    mlc_peak: np.ndarray | None = None,
) -> tuple[str, str]:
    """Return (winning_model_key, raw_english_report) with highest quality score."""
    if mlc_peak is None and all_entries:
        mlc_peak = _compute_mlc_peak(results, all_entries)
    scored = []
    for key, (raw_en, _, _) in results.items():
        if not raw_en:
            continue
        clean_en = format_clinical_report(raw_en)
        weight = all_entries[key]["weight"] if (all_entries and key in all_entries) else 0.33
        sc = _score_report_candidate(raw_en, clean_en, mlc_probs, weight, mlc_peak=mlc_peak)
        scored.append((sc, key, raw_en))
    if not scored:
        first_key = next(iter(results))
        return first_key, "Heart size and mediastinal contours are within normal limits. The lungs are clear."
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[0][1], scored[0][2]


# ─── NATURAL ATTENTION HEATMAP (DISEASE-QUERY + PATHOLOGY CROSS-ATTENTION) ─────
_PATHOLOGY_TOKEN_SET = {
    w
    for kws in _PATHOLOGY_KEYWORDS.values()
    for kw in kws
    for w in kw.split()
} | {
    "cardiomegaly", "effusion", "pneumothorax", "pneumonia", "edema",
    "consolidation", "atelectasis", "opacity", "opacities", "nodule",
    "granuloma", "fracture", "emphysema", "congestion", "infiltrate",
    "enlarged", "widened", "blunting", "thickening", "scarring", "fibrosis",
    "catheter", "pacemaker", "sternotomy", "tortuous", "calcification",
}
_NEG_WORDS = {"no", "not", "without", "nor", "negative", "clear", "free", "normal", "unremarkable"}


@torch.no_grad()
def _extract_decoder_cross_attention(
    model,
    images: torch.Tensor,
    token_ids: torch.Tensor,
    special_ids: tuple[int, ...] = (),
    id2word: dict[int, str] | None = None,
) -> torch.Tensor | None:
    """
    Extract pathology-weighted Decoder Cross-Attention over Frontal spatial patches
    (supports 14x14, 28x28, MLC-conditioned memory, and token-level disease weighting).
    """
    if token_ids is None or token_ids.numel() == 0:
        return None
    decoder = getattr(model, "decoder", None)
    if decoder is None:
        return None

    num_patches = getattr(model.encoder, "num_patches", None)
    grid_size = getattr(model.encoder, "grid_size", None)
    if num_patches is None or grid_size is None:
        return None
    gh, gw = grid_size

    max_seq = decoder.pos_embed.size(1)
    tgt_ids = token_ids[:, :max_seq]
    if tgt_ids.size(1) == 0:
        return None

    if hasattr(model, "get_cross_attention"):
        raw_layers = model.get_cross_attention(images, tgt_ids)
    else:
        regional_features, _ = model.encoder(images)
        _, _, raw_layers = decoder(tgt_ids, regional_features, return_cross_attn=True)

    # Frontal patches always occupy [0 : num_patches] even when Lateral & MLC prompt tokens are appended
    layer_maps = [cw[:, :, :num_patches] for cw in raw_layers]
    if not layer_maps:
        return None

    cross_mean = torch.stack(layer_maps, dim=0).mean(dim=0)  # (B, T, num_patches)
    valid_mask = torch.ones_like(tgt_ids, dtype=torch.bool)
    for sid in special_ids:
        valid_mask &= tgt_ids != sid

    if id2word is not None and valid_mask.any():
        toks = tgt_ids[0].tolist()
        weights = []
        recent_neg = False
        for t_idx, tid in enumerate(toks):
            if not valid_mask[0, t_idx]:
                weights.append(0.0)
                continue
            w_str = id2word.get(tid, "").lower()
            if w_str in (".", ",", ";"):
                recent_neg = False
                weights.append(0.05)
                continue
            if w_str in _NEG_WORDS:
                recent_neg = True
                weights.append(0.15)
                continue
            if w_str in _PATHOLOGY_TOKEN_SET and not recent_neg:
                weights.append(3.5)
            else:
                weights.append(0.4)
        w_t = torch.tensor(weights, device=cross_mean.device, dtype=cross_mean.dtype)
        if w_t.sum() > 0:
            w_t = w_t / w_t.sum()
            token_avg = (cross_mean[0] * w_t.unsqueeze(1)).sum(dim=0)
            return token_avg.reshape(1, 1, gh, gw)

    if valid_mask.any():
        token_avg = cross_mean[0, valid_mask[0]].mean(dim=0)
    else:
        token_avg = cross_mean[0].mean(dim=0)

    return token_avg.reshape(1, 1, gh, gw)


def _smooth_grid_2d(grid_np: np.ndarray) -> np.ndarray:
    """Gentle 3x3 Gaussian smoothing on the 2D patch grid for continuous anatomical regions."""
    t = torch.tensor(grid_np, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    k = torch.tensor(
        [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], dtype=torch.float32
    ).view(1, 1, 3, 3) / 16.0
    out = torch.nn.functional.conv2d(torch.nn.functional.pad(t, (1, 1, 1, 1), mode="replicate"), k)
    return out[0, 0].numpy()


def _norm_grid_01(grid_np: np.ndarray, border_scale: float = 0.10) -> np.ndarray:
    """Suppress outer 1-cell border attention sinks and normalize to [0, 1]."""
    g = grid_np.astype(np.float32).copy()
    if g.shape[0] >= 3 and g.shape[1] >= 3:
        g[0, :] *= border_scale
        g[-1, :] *= border_scale
        g[:, 0] *= border_scale
        g[:, -1] *= border_scale
    mn, mx = float(g.min()), float(g.max())
    if mx - mn < 1e-8:
        return np.zeros_like(g)
    return (g - mn) / (mx - mn)


def _compute_mlc_grad_vit_attribution(
    model,
    device,
    frontal_tensor: torch.Tensor,
    lateral_tensor: torch.Tensor | None,
    target_indices: list[int],
) -> np.ndarray | None:
    """
    Disease-grounded ViT Explainability (Patch Grad-CAM + Chefer et al. CVPR 2021
    Gradient-Weighted Attention Rollout + Input-Patch Saliency) computed strictly
    from the trained MulticriteriaTransformer's own MLC logits and ViT weights.
    Eliminates sub-diaphragmatic / border attention sinks present in raw [CLS] attention.
    """
    enc = getattr(model, "encoder", None)
    mlc_head = getattr(model, "mlc_head", None)
    if (
        enc is None
        or mlc_head is None
        or getattr(enc, "pretrained_adapter", None) is not None
        or not hasattr(enc, "layers")
        or not target_indices
    ):
        return None

    was_training = model.training
    model.eval()
    try:
        with torch.enable_grad():
            f = frontal_tensor.to(device).clone().detach().requires_grad_(True)
            l = (
                lateral_tensor.to(device).clone().detach()
                if lateral_tensor is not None
                else f.detach()
            )
            gh, gw = enc.grid_size
            B = f.size(0)
            patches = enc.patch_embed(f)
            patches.retain_grad()
            cls_tok = enc.cls_token.expand(B, -1, -1)
            x = torch.cat([cls_tok, patches], dim=1) + enc.pos_embed

            def _mha_with_grad(mha, x_in):
                B_, T_, D_ = x_in.shape
                H_ = mha.num_heads
                hd = D_ // H_
                qkv = torch.nn.functional.linear(x_in, mha.in_proj_weight, mha.in_proj_bias)
                q, k, v = qkv.chunk(3, dim=-1)
                q = q.view(B_, T_, H_, hd).transpose(1, 2)
                k = k.view(B_, T_, H_, hd).transpose(1, 2)
                v = v.view(B_, T_, H_, hd).transpose(1, 2)
                attn_w = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) / (hd ** 0.5), dim=-1)
                attn_w.retain_grad()
                out = torch.matmul(attn_w, v).transpose(1, 2).contiguous().view(B_, T_, D_)
                return mha.out_proj(out), attn_w

            attn_list = []
            for layer in enc.layers:
                if getattr(layer, "pre_ln", False):
                    attn_out, attn_w = _mha_with_grad(layer.attn, layer.norm1(x))
                    attn_list.append(attn_w)
                    x = x + attn_out
                    x = x + layer.ffn(layer.norm2(x))
                else:
                    attn_out, attn_w = _mha_with_grad(layer.attn, x)
                    attn_list.append(attn_w)
                    x = layer.norm1(x + attn_out)
                    x = layer.norm2(x + layer.ffn(x))

            x_norm = enc.norm(x)
            reg_f, cls_f = x_norm[:, 1:], x_norm[:, 0]
            with torch.no_grad():
                reg_l, cls_l = enc.encode_single(l)
            if getattr(enc, "view_embed", None) is not None:
                reg_f = reg_f + enc.view_embed[:, 0]
                cls_f = cls_f + enc.view_embed[:, 0].squeeze(1)
                reg_l = reg_l + enc.view_embed[:, 1]
                cls_l = cls_l + enc.view_embed[:, 1].squeeze(1)

            regional = torch.cat([reg_f, reg_l], dim=1)
            cls_global = 0.5 * (cls_f + cls_l)
            logits = mlc_head(cls_global, regional)[0]
            valid_targets = [i for i in target_indices if 0 <= i < logits.numel()]
            if not valid_targets:
                return None

            probs = torch.sigmoid(logits).detach()
            score = sum(logits[i] * probs[i].clamp_min(0.20) for i in valid_targets)
            model.zero_grad(set_to_none=True)
            score.backward()

            # 1) Patch Grad-CAM (pre-mixing patch embeddings -> sharp anatomical locality)
            cam_pos = (
                torch.relu((patches.grad[0].detach() * patches[0].detach()).sum(dim=-1))
                .reshape(gh, gw)
                .cpu()
                .numpy()
            )
            # 2) Chefer et al. (CVPR 2021) Gradient-Weighted Attention Rollout
            num_tokens = gh * gw + 1
            R = torch.eye(num_tokens, device=device)
            for attn_w in attn_list:
                if attn_w.grad is None:
                    continue
                cam_h = torch.relu(attn_w.grad[0].detach() * attn_w[0].detach()).mean(dim=0)
                R = R + torch.matmul(cam_h, R)
            chefer = R[0, 1:].reshape(gh, gw).cpu().numpy()

            # 3) Input-Patch Gradient Saliency
            p_size = max(1, f.size(-1) // gw)
            ig = (f.grad[0].detach() * f[0].detach()).abs().mean(dim=0)
            ig_grid = (
                torch.nn.functional.avg_pool2d(
                    ig.unsqueeze(0).unsqueeze(0), kernel_size=p_size, stride=p_size
                )[0, 0]
                .cpu()
                .numpy()
            )
            model.zero_grad(set_to_none=True)

        g_cam = _norm_grid_01(_smooth_grid_2d(_norm_grid_01(cam_pos)))
        g_chf = _norm_grid_01(_smooth_grid_2d(_norm_grid_01(chefer)))
        g_ig = _norm_grid_01(_smooth_grid_2d(_norm_grid_01(ig_grid)))
        fused = 0.45 * g_cam + 0.35 * g_chf + 0.20 * g_ig
        return _norm_grid_01(_smooth_grid_2d(_norm_grid_01(fused)))
    finally:
        if was_training:
            model.train()


def create_attention_overlay(
    pil_image: Image.Image,
    model,
    device,
    frontal_tensor: torch.Tensor,
    lateral_tensor: torch.Tensor | None,
    token_ids: torch.Tensor | None = None,
    special_ids: tuple[int, ...] = (),
    id2word: dict[int, str] | None = None,
    mlc_probs: np.ndarray | None = None,
    attr_model=None,
) -> Image.Image:
    """
    Generate natural disease-grounded thermal attention overlay over the Frontal radiograph:
    - For normal radiographs (no pathology >= 0.40), returns a clean unstained X-ray without false red hotspots.
    - For abnormal radiographs, computes MLC Gradient-Weighted ViT Attribution
      (Patch Grad-CAM + Chefer Attention Rollout + Input-Patch Saliency) on the trained ViT encoder,
      falling back safely to Disease-Query / Decoder Cross-Attention when needed.
    """
    target_indices: list[int] = []
    max_abn_prob: float | None = None
    if mlc_probs is not None and len(mlc_probs) >= 12:
        max_abn_prob = float(np.max(mlc_probs[:12]))
        target_indices = [i for i in range(12) if float(mlc_probs[i]) >= 0.40]
        # Clean X-ray when no thoracic pathology crosses detection threshold
        if not target_indices:
            return pil_image.copy()

    # Primary path: Disease-Grounded ViT Grad-CAM + Chefer Rollout (accurate cardiac/lung localization)
    grad_grid = None
    if target_indices:
        use_model = attr_model if attr_model is not None else model
        try:
            grad_grid = _compute_mlc_grad_vit_attribution(
                use_model, device, frontal_tensor, lateral_tensor, target_indices
            )
        except Exception:
            grad_grid = None

    if grad_grid is not None:
        t = torch.tensor(grad_grid, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        attention_448 = (
            torch.nn.functional.interpolate(t, size=(448, 448), mode="bilinear", align_corners=False)[0, 0]
            .numpy()
        )
        disease_strength = float(np.clip(((max_abn_prob or 0.65) - 0.35) / 0.35, 0.38, 1.0))
        p_low_pct = 30.0
    else:
        frontal = frontal_tensor.to(device)
        if lateral_tensor is not None:
            lateral = lateral_tensor.to(device)
            images = torch.stack([frontal.squeeze(0), lateral.squeeze(0)], dim=0).unsqueeze(0)
        else:
            images = torch.stack([frontal.squeeze(0), frontal.squeeze(0)], dim=0).unsqueeze(0)

        cross_grid = _extract_decoder_cross_attention(
            model, images, token_ids, special_ids=special_ids, id2word=id2word
        )
        disease_grid = None
        disease_strength = 1.0
        if hasattr(model, "get_disease_attention"):
            is_asl = getattr(model, "loss_mlc_type", "bce") == "asl"
            attn_threshold = 0.60 if is_asl else 0.35
            disease_grid, probs = model.get_disease_attention(images, threshold=attn_threshold)
            if probs.size(-1) == 65:
                probs_14 = _map_archive_to_core(probs[0].detach().cpu().numpy())
                max_abn = float(probs_14[:12].max())
                disease_strength = float(np.clip(0.35 + 0.65 * (max_abn / 0.65), 0.38, 1.0))
            elif probs.numel() >= 13:
                max_abn = float(probs[0, :12].max().item())
                if is_asl:
                    disease_strength = float(np.clip(0.38 + 0.62 * ((max_abn - 0.55) / 0.20), 0.38, 1.0))
                else:
                    disease_strength = float(np.clip(0.35 + 0.65 * (max_abn / 0.65), 0.38, 1.0))

        if disease_grid is not None:
            heatmaps = model.encoder.get_attention_heatmap(
                images, img_size=448, cross_attention=cross_grid, disease_attention=disease_grid
            )
        else:
            heatmaps = model.encoder.get_attention_heatmap(
                images, img_size=448, cross_attention=cross_grid
            )
        attention_448 = heatmaps[0, 0].detach().float().cpu().numpy()
        p_low_pct = 12.0

    if not np.isfinite(attention_448).all():
        raise ValueError("Encoder attention contains non-finite values.")

    # Smooth percentile stretch without hard binary thresholding (avoids harsh red rings/patches)
    p_low = float(np.percentile(attention_448, p_low_pct))
    p_high = float(np.percentile(attention_448, 99.5))
    norm = np.clip((attention_448 - p_low) / (p_high - p_low + 1e-8), 0.0, 1.0)

    # Gentle Gaussian blur on the 448x448 map for natural, continuous clinical contours
    norm_u8 = (norm * 255.0).astype(np.uint8)
    norm_blurred = np.asarray(
        Image.fromarray(norm_u8, mode="L").filter(ImageFilter.GaussianBlur(radius=9)),
        dtype=np.float32,
    ) / 255.0
    norm = np.clip((norm_blurred - norm_blurred.min()) / (norm_blurred.max() - norm_blurred.min() + 1e-8), 0.0, 1.0)

    # Harmonious thermal gradient: transparent cool background -> soft yellow/amber -> warm red peaks
    intensity = np.power(norm, 1.25)
    r_chan = np.clip(60.0 + 195.0 * np.power(intensity, 0.70), 0.0, 255.0)
    g_chan = np.clip(225.0 * (1.0 - np.power(intensity, 1.35)) + 30.0 * intensity, 0.0, 255.0)
    b_chan = np.clip(90.0 * np.power(1.0 - intensity, 2.0), 0.0, 255.0)

    # Moderate smooth alpha scaled by pathology confidence
    alpha_chan = (0.52 * disease_strength) * np.power(intensity, 1.15)

    rgba_map = np.stack(
        [
            r_chan.astype(np.uint8),
            g_chan.astype(np.uint8),
            b_chan.astype(np.uint8),
            np.clip(alpha_chan * 255.0, 0, 255).astype(np.uint8),
        ],
        axis=-1,
    )
    overlay_layer = Image.fromarray(rgba_map, mode="RGBA").resize(
        pil_image.size, Image.Resampling.BILINEAR
    )
    base_rgba = pil_image.convert("RGBA")
    return Image.alpha_composite(base_rgba, overlay_layer).convert("RGB")


# ─── GROUND TRUTH INDEX & LOOKUP ────────────────────────────────────────────────
def _extract_mimic_report_text(report_field) -> str:
    """Safely unwrap MIMIC report strings that are serialized Python lists."""
    if isinstance(report_field, list):
        candidates = [str(x).strip() for x in report_field if str(x).strip()]
    else:
        raw = str(report_field or "").strip()
        if raw.startswith("[") and raw.endswith("]"):
            try:
                parsed = ast.literal_eval(raw)
                if isinstance(parsed, list):
                    candidates = [str(x).strip() for x in parsed if str(x).strip()]
                else:
                    candidates = [raw]
            except Exception:
                candidates = [raw]
        else:
            candidates = [raw] if raw else []

    if not candidates:
        return ""
    for c in candidates:
        cleaned = re.sub(r"\b(?:findings|impression)\s*:\s*", "", c, flags=re.IGNORECASE).strip()
        if len(cleaned) >= 15:
            return c
    return candidates[0]


def _parse_verbatim_sections(report_text: str) -> tuple[str, str]:
    """Extract verbatim FINDINGS and IMPRESSION from a ground-truth report without altering medical phrasing."""
    text = re.sub(r"\s+", " ", (report_text or "").strip())
    if not text:
        return "(không có)", "(không có)"

    m_imp = re.search(r"\bimpression\s*[:]\s*", text, flags=re.IGNORECASE)
    if m_imp:
        part_before = text[: m_imp.start()].strip()
        part_after = text[m_imp.end() :].strip()
        findings = re.sub(r"^\s*findings\s*[:]\s*", "", part_before, flags=re.IGNORECASE).strip()
        impression = part_after
        return (findings if findings else "(không có)"), (impression if impression else "(không có)")

    m_find = re.search(r"^\s*findings\s*[:]\s*", text, flags=re.IGNORECASE)
    if m_find:
        findings = text[m_find.end() :].strip()
        return (findings if findings else "(không có)"), "(không có trong dữ liệu gốc)"

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if len(sentences) >= 2:
        findings_sents = []
        impression_sents = []
        for s in sentences:
            low = s.lower()
            if any(marker in low for marker in ("no acute", "conclusion", "impression", "normal chest")):
                impression_sents.append(s)
            else:
                findings_sents.append(s)
        if not impression_sents:
            impression_sents = [findings_sents.pop()]
        if not findings_sents:
            findings_sents = [text]
        return " ".join(findings_sents), " ".join(impression_sents)

    return text, "(báo cáo gốc ghi nhận chung trong phần FINDINGS)"


@st.cache_resource(show_spinner=False)
def _load_gt_index():
    """
    Build lookup index across data/ground_truth/{iu_timphoi, iu_archive, mimic}.
    Returns (exact_index, uid_prefix_index).
    """
    exact_index: dict[str, dict] = {}
    prefix_index: dict[str, dict] = {}

    def _add_exact(key: str, record: dict):
        k = key.strip().lower().replace(" ", "_")
        if k and len(k) >= 3 and k not in exact_index:
            exact_index[k] = record

    def _add_prefix(key: str, record: dict):
        k = key.strip().lower().replace(" ", "_")
        if k and len(k) >= 4 and k not in prefix_index:
            prefix_index[k] = record

    # ── 1. iu_timphoi: annotation.json ──────────────────────────────────────
    ann_path = GT_DIR / "iu_timphoi" / "annotation.json"
    if ann_path.exists():
        try:
            with open(ann_path, "r", encoding="utf-8") as f:
                ann = json.load(f)
            for split_name, samples in ann.items():
                if not isinstance(samples, list):
                    continue
                for item in samples:
                    uid = str(item.get("id", "")).strip()
                    report = str(item.get("report", "")).strip()
                    findings, impression = _parse_verbatim_sections(report)
                    record = {
                        "dataset": "IU-Xray (TimPhoi)",
                        "split": split_name,
                        "uid": uid,
                        "findings": findings,
                        "impression": impression,
                        "raw": report,
                    }
                    _add_exact(uid, record)
                    _add_prefix(uid, record)
                    for img_path in item.get("image_path", []):
                        p = Path(img_path)
                        if p.parent.name and p.parent.name != ".":
                            _add_exact(f"{p.parent.name}_{p.stem}", record)
                            _add_exact(f"{p.parent.name}/{p.stem}", record)
        except Exception as exc:
            print(f"[GT Loader] iu_timphoi error: {exc}")

    # ── 2. iu_archive: indiana_reports.csv + indiana_projections.csv ────────
    reports_path = GT_DIR / "iu_archive" / "indiana_reports.csv"
    proj_path = GT_DIR / "iu_archive" / "indiana_projections.csv"
    if reports_path.exists():
        try:
            uid_to_files: dict[str, list[str]] = {}
            if proj_path.exists():
                with open(proj_path, "r", encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        uid_str = str(row.get("uid", "")).strip()
                        fname = str(row.get("filename", "")).strip()
                        if uid_str and fname:
                            uid_to_files.setdefault(uid_str, []).append(fname)

            with open(reports_path, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    uid_str = str(row.get("uid", "")).strip()
                    findings_raw = str(row.get("findings", "")).strip()
                    impression_raw = str(row.get("impression", "")).strip()
                    record = {
                        "dataset": "IU X-Ray Archive",
                        "split": "Archive (Full)",
                        "uid": uid_str,
                        "findings": findings_raw if findings_raw else "(không có)",
                        "impression": impression_raw if impression_raw else "(không có)",
                        "raw": f"FINDINGS: {findings_raw}\nIMPRESSION: {impression_raw}",
                    }
                    for fname in uid_to_files.get(uid_str, []):
                        low_name = fname.lower()
                        no_ext = re.sub(r"\.(?:dcm\.)?(?:png|jpe?g|bmp|tiff?)$", "", low_name)
                        stem_one = Path(fname).stem.lower()
                        _add_exact(low_name, record)
                        _add_exact(stem_one, record)
                        _add_exact(no_ext, record)
                        m_im = re.match(r"^(\d+_im-\d+)", no_ext)
                        if m_im:
                            _add_prefix(m_im.group(1), record)
        except Exception as exc:
            print(f"[GT Loader] iu_archive error: {exc}")

    # ── 3. mimic: train.txt, val.txt, test.txt ──────────────────────────────
    for split_name in ("train", "val", "test"):
        txt_path = GT_DIR / "mimic" / f"{split_name}.txt"
        if not txt_path.exists():
            continue
        try:
            with open(txt_path, "r", encoding="utf-8") as f:
                raw_content = f.read().strip()
            samples = []
            try:
                parsed = json.loads(raw_content)
                if isinstance(parsed, list):
                    samples = parsed
                elif isinstance(parsed, dict):
                    samples = parsed.get(split_name, list(parsed.values())[0] if parsed else [])
            except json.JSONDecodeError:
                for line in raw_content.splitlines():
                    line = line.strip()
                    if line:
                        try:
                            samples.append(json.loads(line))
                        except Exception:
                            pass

            for item in samples:
                sid = str(item.get("study_id", item.get("id", ""))).strip()
                report_text = _extract_mimic_report_text(item.get("report", item.get("text", "")))
                findings_text, impression_text = _parse_verbatim_sections(report_text)
                record = {
                    "dataset": "MIMIC-CXR",
                    "split": split_name,
                    "uid": sid,
                    "findings": findings_text,
                    "impression": impression_text,
                    "raw": report_text,
                }
                _add_exact(sid, record)
                for img_key in ("frontal", "lateral"):
                    img_path = str(item.get(img_key, "")).strip()
                    if img_path:
                        p = Path(img_path)
                        _add_exact(p.stem, record)
                        _add_exact(p.name, record)
                        if re.match(r"^s\d{6,}$", p.parent.name, flags=re.IGNORECASE):
                            _add_prefix(p.parent.name, record)
        except Exception as exc:
            print(f"[GT Loader] mimic/{split_name} error: {exc}")

    # ── 4. unified_10_diseased_demo: renamed CASE_01..CASE_10 ground truth ───
    demo_gt_candidates = [
        GT_DIR / "demo_10_diseased_cases_ground_truth.json",
        BASE_DIR / "unified_10_diseased_demo" / "demo_10_diseased_cases_ground_truth.json",
        BASE_DIR.parent / "unified_10_diseased_demo" / "demo_10_diseased_cases_ground_truth.json",
        Path.home() / "DACN" / "unified_10_diseased_demo" / "demo_10_diseased_cases_ground_truth.json",
    ]
    for demo_gt_path in demo_gt_candidates:
        if not demo_gt_path.is_file():
            continue
        try:
            with open(demo_gt_path, "r", encoding="utf-8") as f:
                demo_cases = json.load(f)
            src_map = {
                "timphoi": "IU-Xray (TimPhoi)",
                "archive": "IU X-Ray Archive",
                "mimic": "MIMIC-CXR",
            }
            for item in demo_cases:
                cid = str(item.get("case_id", "")).strip()
                report_text = str(item.get("doctor_report", "")).strip()
                findings_text, impression_text = _parse_verbatim_sections(report_text)
                ds_key = str(item.get("dataset_source", "")).strip().lower()
                record = {
                    "dataset": src_map.get(ds_key, ds_key or "Demo"),
                    "split": "demo",
                    "uid": cid,
                    "findings": findings_text,
                    "impression": impression_text,
                    "raw": report_text,
                }
                _add_exact(cid, record)
                for img_key in ("frontal_image", "lateral_image"):
                    fname = str(item.get(img_key, "")).strip()
                    if fname:
                        p = Path(fname)
                        no_ext = re.sub(r"\.(?:dcm\.)?(?:png|jpe?g|bmp|tiff?)$", "", p.name.lower())
                        _add_exact(p.name, record)
                        _add_exact(p.stem, record)
                        _add_exact(no_ext, record)
        except Exception as exc:
            print(f"[GT Loader] demo_10_diseased_cases error: {exc}")
        break

    # ── 5. test_pack_timphoi: renamed timphoi_test_01..15 ground truth ───────
    timphoi_pack_dirs = [
        GT_DIR,
        BASE_DIR / "test_pack_timphoi",
        BASE_DIR.parent / "test_pack_timphoi",
        Path.home() / "DACN" / "test_pack_timphoi",
        Path.home() / "Documents" / "TAILIEU" / "test_pack_timphoi",
    ]
    tp_loaded = False
    for tp_dir in timphoi_pack_dirs:
        tp_demo_path = tp_dir / "demo_15_test_timphoi.json"
        tp_full_path = tp_dir / "full_test_timphoi.json"
        if tp_demo_path.is_file():
            try:
                with open(tp_demo_path, "r", encoding="utf-8") as f:
                    tp_cases = json.load(f)
                for item in tp_cases:
                    cid = str(item.get("case_id", "")).strip()
                    report_text = str(item.get("ground_truth_report", "")).strip()
                    findings_text, impression_text = _parse_verbatim_sections(report_text)
                    record = {
                        "dataset": "IU-Xray (TimPhoi)",
                        "split": "test",
                        "uid": cid,
                        "findings": findings_text,
                        "impression": impression_text,
                        "raw": report_text,
                    }
                    _add_exact(cid, record)
                    for img_key in ("frontal_image", "lateral_image"):
                        fname = str(item.get(img_key, "")).strip()
                        if fname:
                            p = Path(fname)
                            no_ext = re.sub(r"\.(?:dcm\.)?(?:png|jpe?g|bmp|tiff?)$", "", p.name.lower())
                            _add_exact(p.name, record)
                            _add_exact(p.stem, record)
                            _add_exact(no_ext, record)
                tp_loaded = True
            except Exception as exc:
                print(f"[GT Loader] demo_15_test_timphoi error: {exc}")
        elif tp_full_path.is_file():
            try:
                with open(tp_full_path, "r", encoding="utf-8") as f:
                    full_items = json.load(f)
                # timphoi_test_01..12 = first 12 items with mlc_labels[13]==0; 13..15 = first 3 No Finding items
                non_nf = [x for x in full_items if len(x.get("mlc_labels", [])) >= 14 and x["mlc_labels"][13] < 0.5][:12]
                nf = [x for x in full_items if len(x.get("mlc_labels", [])) >= 14 and x["mlc_labels"][13] >= 0.5][:3]
                for idx_num, item in enumerate(non_nf + nf, start=1):
                    cid = f"TIMPHOI_TEST_{idx_num:02d}"
                    report_text = str(item.get("report", "")).strip()
                    findings_text, impression_text = _parse_verbatim_sections(report_text)
                    record = {
                        "dataset": "IU-Xray (TimPhoi)",
                        "split": "test",
                        "uid": f"{cid} ({item.get('id', '')})",
                        "findings": findings_text,
                        "impression": impression_text,
                        "raw": report_text,
                    }
                    _add_exact(cid, record)
                    for view in ("frontal", "lateral"):
                        stem_name = f"timphoi_test_{idx_num:02d}_{view}"
                        _add_exact(f"{stem_name}.png", record)
                        _add_exact(stem_name, record)
                tp_loaded = True
            except Exception as exc:
                print(f"[GT Loader] full_test_timphoi error: {exc}")
        if tp_loaded:
            break

    return exact_index, prefix_index


_DEMO_FILENAME_ALIASES = {
    "01_m03_benh_frontal": "1b03459e-2146cf92-7b096ed4-ea6fb8c0-97352f94",
    "01_m03_benh_lateral": "72943b07-5e2de7c0-c8b67f8c-a0f13801-a2f80954",
    "02_m05_timto_frontal": "bd0adfe1-9788a074-a1cfc039-fd9cef0a-f4eb4b48",
    "02_m05_timto_lateral": "0fe00fa3-34f8c68d-a4ab3d86-2ee4554e-891073b2",
    "03_m08_phuphoi_frontal": "652632ec-b5f0af89-978f5602-5746120b-11b27061",
    "03_m08_phuphoi_lateral": "efd58ddd-8b932041-425fc3db-f034e6a7-f1188e28",
    "04_m09_xepphoi_frontal": "0d98bf81-0d9d0194-c79190e0-966ade87-14f2572b",
    "04_m09_xepphoi_lateral": "c264a902-99fd5fd6-d31f5b8e-20fb52f2-8e1ec08f",
    "06_binhthuong_01_frontal": "timphoi_test_01_frontal",
    "06_binhthuong_01_lateral": "timphoi_test_01_lateral",
    "07_binhthuong_15_frontal": "timphoi_test_15_frontal",
    "07_binhthuong_15_lateral": "timphoi_test_15_lateral",
}


def lookup_ground_truth(uploaded_filename: str) -> dict | None:
    """
    Look up an uploaded X-ray filename or UID across mimic, iu_archive, and iu_timphoi.
    Supports original filenames, .dcm.png double extensions, clean demo aliases, and UID-prefixed filenames.
    """
    if not uploaded_filename:
        return None
    exact_index, prefix_index = _load_gt_index()
    if not exact_index and not prefix_index:
        return None

    fname = Path(uploaded_filename.strip())
    low_name = fname.name.lower().replace(" ", "_")
    stem = fname.stem.lower().replace(" ", "_")
    no_dcm_stem = re.sub(r"\.(?:dcm\.)?(?:png|jpe?g|bmp|tiff?)$", "", low_name)

    # Support clean renamed demo files and "<prefix>__<original_name>" convention
    alias_target = _DEMO_FILENAME_ALIASES.get(no_dcm_stem) or _DEMO_FILENAME_ALIASES.get(stem)
    if alias_target:
        if alias_target in exact_index:
            return exact_index[alias_target]
        if alias_target in prefix_index:
            return prefix_index[alias_target]
    if "__" in no_dcm_stem:
        orig_tail = no_dcm_stem.split("__", 1)[1]
        if orig_tail in exact_index:
            return exact_index[orig_tail]
        if orig_tail in prefix_index:
            return prefix_index[orig_tail]

    for key in (low_name, stem, no_dcm_stem):
        if key in exact_index:
            return exact_index[key]

    token_patterns = [
        r"([0-9a-f]{8}-[0-9a-f]{8}-[0-9a-f]{8}-[0-9a-f]{8}-[0-9a-f]{8})",
        r"(timphoi_test_\d+_(?:frontal|lateral))",
        r"(cxr\d+_im-\d+)",
        r"(\d+_im-\d+-\d+)",
        r"(\d+_im-\d+)",
        r"(s\d{7,})",
        r"(row_\d+)",
    ]
    for pat in token_patterns:
        m = re.search(pat, no_dcm_stem, flags=re.IGNORECASE)
        if m:
            tok = m.group(1).lower()
            if tok in exact_index:
                return exact_index[tok]
            if tok in prefix_index:
                return prefix_index[tok]

    for part in re.split(r"[/\\]", no_dcm_stem):
        if part in prefix_index:
            return prefix_index[part]

    return None


@st.dialog("🔥 Bản đồ nhiệt Attention Heatmap (Toàn màn hình)", width="large")
def show_fullscreen_heatmap_dialog(
    pil_frontal: Image.Image,
    heatmap_image: Image.Image,
    uploaded_filename: str,
    selected_model: str,
    detected_tags: list[tuple[str, float]],
) -> None:
    """Display the Attention Heatmap in a full-viewport clinical inspection dialog."""
    badges_html = f'<span class="dataset-badge">Mô hình: {selected_model or "Transformer"}</span>'
    for d_name, d_prob in detected_tags[:6]:
        badges_html += f'<span class="split-badge">{d_name}: {d_prob:.0%}</span>'
    st.markdown(badges_html, unsafe_allow_html=True)

    view_mode = st.radio(
        "Chế độ hiển thị",
        options=["🔥 Chỉ Heatmap (Toàn màn hình)", "🩻 Đối chiếu Frontal & Heatmap"],
        horizontal=True,
        label_visibility="collapsed",
        key="fullscreen_heatmap_view_mode",
    )

    if view_mode == "🔥 Chỉ Heatmap (Toàn màn hình)":
        st.image(
            heatmap_image,
            caption=f"Attention Heatmap · {uploaded_filename} · Đỏ/Cam = mức chú ý cao · Vàng nhạt = trung bình · Trong suốt = nền",
            use_container_width=True,
        )
    else:
        d_col1, d_col2 = st.columns(2, gap="medium")
        with d_col1:
            st.markdown('<div class="sub-label">🩻 Phim X-quang Thẳng (Frontal)</div>', unsafe_allow_html=True)
            st.image(pil_frontal, caption=uploaded_filename, use_container_width=True)
        with d_col2:
            st.markdown('<div class="sub-label">🔥 Bản đồ nhiệt (Attention Heatmap)</div>', unsafe_allow_html=True)
            st.image(
                heatmap_image,
                caption="Đỏ/Cam = mức chú ý cao · Vàng nhạt = trung bình · Trong suốt = nền",
                use_container_width=True,
            )


# ─── MAIN APP ────────────────────────────────────────────────────────────────────
def main():
    # 2-column side-by-side comparison: Left = Upload + Vertical Views & Heatmap (0.95), Right = Reports Comparison + Analyze Button (1.05)
    col_left, col_right = st.columns([0.95, 1.05], gap="medium")

    # ══════════════════════════════════════════════════════════════════════════
    # CỘT TRÁI: Tải ảnh ở góc trên-trái, 2 mặt ảnh xếp dọc & Attention Heatmap
    # ══════════════════════════════════════════════════════════════════════════
    with col_left:
        with st.container(border=True):
            st.markdown('<div class="section-title">📂 Tải phim X-Quang</div>', unsafe_allow_html=True)
            up_col1, up_col2 = st.columns(2, gap="small")
            with up_col1:
                frontal_file = st.file_uploader(
                    "Phim X-quang Thẳng (Frontal - bắt buộc)",
                    type=["png", "jpg", "jpeg", "bmp", "tiff"],
                    key="frontal_upload",
                    help="Ảnh chụp X-quang lồng ngực tư thế thẳng (PA hoặc AP)",
                )
            with up_col2:
                lateral_file = st.file_uploader(
                    "Phim X-quang Nghiêng (Lateral - tùy chọn)",
                    type=["png", "jpg", "jpeg", "bmp", "tiff"],
                    key="lateral_upload",
                    help="Ảnh chụp X-quang tư thế nghiêng bổ trợ (nếu có)",
                )

        pil_frontal = None
        pil_lateral = None
        uploaded_filename = ""

        if frontal_file is not None:
            pil_frontal = Image.open(frontal_file).convert("RGB")
            uploaded_filename = frontal_file.name
            if lateral_file is not None:
                pil_lateral = Image.open(lateral_file).convert("RGB")

            cur_sig = (
                frontal_file.name,
                frontal_file.size,
                lateral_file.name if lateral_file is not None else None,
                lateral_file.size if lateral_file is not None else None,
            )
            if st.session_state.get("uploaded_sig") != cur_sig:
                st.session_state["uploaded_sig"] = cur_sig
                st.session_state.pop("diagnosis", None)
        else:
            st.session_state.pop("uploaded_sig", None)
            st.session_state.pop("diagnosis", None)

        # Display 2 uploaded radiograph views stacked vertically; show Attention Heatmap beside them after Analyze
        dx = st.session_state.get("diagnosis", {})
        heatmap_image = dx.get("heatmap_image")

        if pil_frontal is not None and heatmap_image is not None:
            v_col, hm_col = st.columns(2, gap="small")
            with v_col:
                st.markdown('<div class="sub-label">🩻 Phim X-quang Thẳng (Frontal)</div>', unsafe_allow_html=True)
                st.image(pil_frontal, caption=uploaded_filename, use_container_width=True)
                if pil_lateral is not None:
                    st.markdown('<div class="sub-label">🩻 Phim X-quang Nghiêng (Lateral)</div>', unsafe_allow_html=True)
                    st.image(pil_lateral, caption=lateral_file.name, use_container_width=True)
            with hm_col:
                st.markdown('<div class="sub-label">🔥 Bản đồ nhiệt (Attention Heatmap)</div>', unsafe_allow_html=True)
                hm_has_tags = bool(dx.get("detected_tags"))
                hm_caption = (
                    "Thang màu nhiệt (ViT Grad-CAM + Chefer Rollout): Đỏ/Cam = vùng nghi tổn thương cao · Vàng nhạt = trung bình · Trong suốt = nền"
                    if hm_has_tags
                    else "Phim bình thường (không có tổn thương vượt ngưỡng — không hiển thị vùng cảnh báo đỏ)"
                )
                st.image(
                    heatmap_image,
                    caption=hm_caption,
                    use_container_width=True,
                )
                if st.button(
                    "🔍 Phóng to Heatmap toàn màn hình",
                    key="open_fullscreen_heatmap",
                    type="secondary",
                    use_container_width=True,
                ):
                    show_fullscreen_heatmap_dialog(
                        pil_frontal=pil_frontal,
                        heatmap_image=heatmap_image,
                        uploaded_filename=uploaded_filename,
                        selected_model=dx.get("selected_model", ""),
                        detected_tags=dx.get("detected_tags", []),
                    )
        elif pil_frontal is not None:
            st.markdown('<div class="sub-label">🩻 Phim X-quang Thẳng (Frontal)</div>', unsafe_allow_html=True)
            st.image(pil_frontal, caption=uploaded_filename, use_container_width=True)
            if pil_lateral is not None:
                st.markdown('<div class="sub-label">🩻 Phim X-quang Nghiêng (Lateral)</div>', unsafe_allow_html=True)
                st.image(pil_lateral, caption=lateral_file.name, use_container_width=True)
            st.info("ℹ️ Nhấn **🔬 Phân tích & Sinh Báo cáo X-Quang** ở dưới Khung 2 để tạo Attention Heatmap và báo cáo AI.")
        else:
            st.markdown(
                '<div class="img-placeholder">Chưa có phim X-quang.<br>Hãy tải lên phim Thẳng (Frontal) và tùy chọn phim Nghiêng (Lateral) ở trên.</div>',
                unsafe_allow_html=True,
            )

    # ══════════════════════════════════════════════════════════════════════════
    # CỘT PHẢI: Đối chiếu Báo cáo gốc của Bác sĩ vs. Báo cáo Mô hình AI + Nút Phân tích
    # ══════════════════════════════════════════════════════════════════════════
    with col_right:
        # Khung 1: Ground Truth Doctor Report
        with st.container(border=True):
            st.markdown('<div class="section-title">🩺 Khung 1 — Báo cáo gốc của Bác sĩ (Ground Truth)</div>', unsafe_allow_html=True)

            fname_to_lookup = uploaded_filename or st.session_state.get("diagnosis", {}).get("uploaded_fname", "")
            gt_record = lookup_ground_truth(fname_to_lookup) if fname_to_lookup else None

            if gt_record is not None:
                ds_name = gt_record["dataset"]
                split_name = gt_record["split"].upper()
                st.markdown(
                    f'<span class="dataset-badge">Bộ dữ liệu: {ds_name}</span>'
                    f'<span class="split-badge">Tập: {split_name}</span>',
                    unsafe_allow_html=True,
                )
                st.markdown('<div class="sub-label">FINDINGS (Bác sĩ):</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="gt-box">{gt_record["findings"]}</div>', unsafe_allow_html=True)
                st.markdown('<div class="sub-label">IMPRESSION (Bác sĩ):</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="gt-box">{gt_record["impression"]}</div>', unsafe_allow_html=True)
            elif fname_to_lookup:
                st.info(
                    f"ℹ️ Ảnh **{fname_to_lookup}** không có trong tập dữ liệu gốc "
                    "(`MIMIC-CXR`, `IU X-Ray Archive`, `IU-Xray TimPhoi`)."
                )
            else:
                st.info("ℹ️ Tải lên phim X-quang ở cột trái để tự động tra cứu báo cáo bác sĩ trong `data/ground_truth/`.")

        # Khung 2: Predicted Report by Transformer Model
        with st.container(border=True):
            st.markdown('<div class="section-title">🤖 Khung 2 — Báo cáo do Mô hình AI sinh ra (Predicted Report)</div>', unsafe_allow_html=True)

            if "diagnosis" in st.session_state:
                dx = st.session_state["diagnosis"]
                structured_en = dx.get("structured_en", split_clinical_report(dx["raw_report"]))
                selected_lbl = dx.get("selected_model", "")
                detected_tags = dx.get("detected_tags", [])
                badges_html = f'<span class="dataset-badge">Mô hình: {selected_lbl}</span>'
                if detected_tags:
                    for d_name, d_prob in detected_tags[:5]:
                        badges_html += f'<span class="split-badge">{d_name}: {d_prob:.0%}</span>'
                st.markdown(badges_html, unsafe_allow_html=True)

                st.markdown('<div class="sub-label">FINDINGS (Mô hình AI):</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="report-box">{structured_en["findings"]}</div>', unsafe_allow_html=True)

                st.markdown('<div class="sub-label">IMPRESSION (Mô hình AI):</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="report-box">{structured_en["impression"]}</div>', unsafe_allow_html=True)

                with st.expander("📄 Raw Output nguyên bản", expanded=False):
                    st.text_area(
                        label="Raw Output",
                        value=dx["raw_report"],
                        height=100,
                        disabled=True,
                        key="raw_report_display",
                        label_visibility="collapsed",
                    )
            else:
                st.info("ℹ️ Nhấn **🔬 Phân tích & Sinh Báo cáo X-Quang** ngay bên dưới để sinh báo cáo đối chiếu.")

        analyze_clicked = st.button(
            "🔬 Phân tích & Sinh Báo cáo X-Quang",
            key="run_analysis",
            type="primary",
        )
        if analyze_clicked:
            if pil_frontal is None:
                st.warning("⚠️ Cần tải lên Phim X-quang Thẳng (Frontal) trước khi phân tích.")
            else:
                with st.spinner("⏳ Đang chạy Pure Transformer và sinh Attention Heatmap..."):
                    all_entries = load_all_models()
                    for k, entry in all_entries.items():
                        if entry and entry.get("missing"):
                            st.warning(f"⚠️ Mô hình '{k}': Không tìm thấy tệp trong artifacts/{k}/.")
                        elif entry and "error" in entry:
                            st.warning(f"⚠️ Lỗi nạp mô hình '{entry.get('label', k)}': {entry['error']}")

                    frontal_tensor = preprocess_image(pil_frontal)
                    lateral_tensor = preprocess_image(pil_lateral) if pil_lateral is not None else None

                    results = {}
                    for key, entry in all_entries.items():
                        if not entry or "error" in entry:
                            continue
                        try:
                            report_en, probs_np, out_ids = run_model_inference(
                                entry, frontal_tensor, lateral_tensor, key=key
                            )
                            results[key] = (report_en, probs_np, out_ids)
                        except Exception as ex:
                            st.warning(f"⚠️ Lỗi suy luận '{entry.get('label', key)}': {ex}")

                    if not results:
                        st.error("❌ Không có mô hình nào suy luận thành công.")
                    else:
                        mlc_probs = _compute_mlc_consensus(results, all_entries)
                        best_key, best_raw_report = select_best_report(results, all_entries, mlc_probs)
                        clean_en = format_clinical_report(best_raw_report)
                        structured_en = split_clinical_report(clean_en)
                        structured_en = sync_impression_with_mlc(structured_en, mlc_probs, threshold=0.50)

                        heatmap_image = None
                        hm_entry = all_entries.get(best_key)
                        mimic_attr_entry = all_entries.get("mimic")
                        attr_model = (
                            mimic_attr_entry["model"]
                            if (mimic_attr_entry and "model" in mimic_attr_entry)
                            else (hm_entry["model"] if hm_entry and "model" in hm_entry else None)
                        )
                        best_out_ids = results[best_key][2]
                        if hm_entry and "model" in hm_entry:
                            try:
                                heatmap_image = create_attention_overlay(
                                    pil_frontal,
                                    hm_entry["model"],
                                    hm_entry["device"],
                                    frontal_tensor,
                                    lateral_tensor,
                                    token_ids=best_out_ids,
                                    special_ids=(hm_entry["bos"], hm_entry["eos"], hm_entry["pad"]),
                                    id2word=hm_entry.get("id2word"),
                                    mlc_probs=mlc_probs,
                                    attr_model=attr_model,
                                )
                            except Exception as ex:
                                st.warning(f"⚠️ Lỗi sinh Attention Heatmap: {ex}")

                        from data.chexpert_labeler import CANONICAL_CHEXPERT_14
                        is_asl_active = any(
                            (all_entries.get(k) or {}).get("loss_mlc_type") == "asl"
                            for k in results
                        )
                        tag_threshold = 0.60 if is_asl_active else 0.40
                        detected_tags = [
                            (CANONICAL_CHEXPERT_14[i], float(mlc_probs[i]))
                            for i in range(min(13, len(mlc_probs)))
                            if mlc_probs[i] >= tag_threshold
                        ]
                        detected_tags.sort(key=lambda x: x[1], reverse=True)

                        st.session_state["diagnosis"] = {
                            "raw_report": best_raw_report,
                            "clean_en": clean_en,
                            "structured_en": structured_en,
                            "heatmap_image": heatmap_image,
                            "selected_model": all_entries[best_key]["label"],
                            "detected_tags": detected_tags,
                            "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
                            "uploaded_fname": uploaded_filename,
                        }
                        st.rerun()


if __name__ == "__main__":
    main()
