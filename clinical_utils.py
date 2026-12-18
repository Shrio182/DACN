# clinical_utils.py
# Tiện ích chuẩn hóa ngắt câu và phân tách báo cáo X-quang thành 2 phần chuẩn bài báo:
# FINDINGS và IMPRESSION.

import re


def format_clinical_report(raw_text: str) -> str:
    """Normalize generated English radiology text into concise clinical sentences."""
    if not raw_text or not isinstance(raw_text, str):
        return ""

    text = raw_text.replace("xxxx", " ").replace("XXXX", " ")
    text = re.sub(r"_{2,}", " ", text)
    text = re.sub(r"<(?:bos|eos|pad|unk)>", " ", text, flags=re.IGNORECASE)
    text = re.sub(
        r"\b(?:in comparison with|compared (?:to|with))\s+(?:the\s+)?(?:earlier\s+|prior\s+|previous\s+)?(?:study|radiograph|radiographs|exam|examination)(?:\s+(?:of|from)\s+(?:earlier\s+(?:in\s+)?this\s+date|this\s+date|[^,.]*))?\s*[,.]?",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\s*\n+\s*", ". ", text)
    text = re.sub(r"\s+", " ", text).strip()
    # Bảo toàn số thập phân (vd "3 . 6 cm" -> "3.6 cm") trước khi xử lý dấu chấm câu
    text = re.sub(r"(\d)\s*\.\s*(\d)", r"\1__DEC__\2", text)
    # Lưới an toàn: nếu báo cáo chạm trần max_len (~45+ từ) và đuôi sau dấu chấm cuối bị cắt lửng
    # (quá ngắn <5 từ hoặc kết thúc bằng từ nối/giới từ/động từ lửng), bỏ mảnh cụt đó;
    # ngược lại giữ nguyên nếu là một câu bệnh lý hoàn chỉnh (vd "...compressive atelectasis").
    _trunc_endings = {
        "and", "or", "nor", "but", "with", "without", "of", "in", "on", "at", "to", "from",
        "for", "by", "as", "the", "a", "an", "this", "that", "which", "both", "no", "not",
        "is", "are", "was", "were", "be", "been", "has", "have", "had", "could", "may",
        "might", "should", "would", "can", "will", "there", "appears", "appear", "remain",
        "remains", "suggest", "suggests", "suggestive", "compatible", "consistent", "related",
        "compared", "evidence", "subsequent", "associated", "demonstrating", "showing",
    }
    if len(text.split()) >= 45 and "." in text and not text.rstrip().endswith((".", "!", "?")):
        last_dot = text.rfind(".")
        tail_words = re.findall(r"[a-z']+", text[last_dot + 1 :].lower())
        if last_dot >= 20 and (len(tail_words) < 5 or tail_words[-1] in _trunc_endings):
            text = text[: last_dot + 1].strip()
    text = re.sub(r"\s*,\s*\.", ",", text)
    text = re.sub(r"\s+,", ",", text)
    text = re.sub(r",\s*", ", ", text)
    text = re.sub(r"\s*\.\s*", ". ", text)
    text = re.sub(r"\.{2,}", ".", text)
    text = re.sub(r"\s+", " ", text).strip(" .")

    landmarks = (
        "there is", "there are", "bony structures", "no pneumothorax",
        "no pleural", "no focal", "no acute", "cardiomediastinal",
        "lungs are", "lungs", "heart", "mediastinum", "lung", "pleural",
        "osseous", "pneumothorax", "pneumonia", "cardiomegaly",
        "consolidation", "edema", "effusion", "acute", "impression",
    )
    connectors = {
        "no", "or", "nor", "without", "for", "of", "with", "and",
        "the", "a", "an", "is", "are", "demonstrate", "demonstrates",
        "show", "shows", "reveal", "reveals", "indicate", "suggest", "suggests",
    }
    compound_predecessors = {
        "heart": {"normal", "enlarged", "large", "stable"},
        "cardiomegaly": {"mild", "moderate", "severe", "borderline", "stable", "unchanged", "chronic"},
        "consolidation": {"focal", "lobar", "airspace", "pulmonary", "dense", "bibasilar", "multifocal", "bilateral", "left", "right", "basal"},
        "edema": {"pulmonary", "mild", "moderate", "severe", "interstitial", "alveolar", "reexpansion"},
        "effusion": {"pleural", "small", "large", "moderate", "trace", "bilateral", "left", "right", "residual", "visible", "definite", "layering"},
        "pleural": {"small", "large", "moderate", "trace", "bilateral", "left", "right", "visible", "definite", "layering"},
        "pneumothorax": {"small", "large", "moderate", "left", "right", "apical", "visible", "definite", "residual"},
        "pneumonia": {"multifocal", "bilateral", "focal", "acute", "lobar", "infectious", "left", "right"},
        "atelectasis": {"compressive", "bibasilar", "basilar", "subsegmental", "linear", "streaky", "retrocardiac", "mild", "moderate", "left", "right", "underlying"},
        "acute": {"no"},
    }
    insertion_points = set()
    for landmark in sorted(landmarks, key=len, reverse=True):
        pattern = re.compile(rf"\b{re.escape(landmark)}\b", re.IGNORECASE)
        for match in pattern.finditer(text):
            start = match.start()
            if landmark in {"heart", "lung", "lungs", "mediastinum", "pleural"}:
                article = re.search(r"\b(the|a|an)\s+$", text[:start], re.IGNORECASE)
                if article:
                    start -= len(article.group(0))
            if landmark in {"osseous", "bony structures"}:
                vis_prefix = re.search(r"\b(?:the\s+)?visualized\s+$", text[:start], re.IGNORECASE)
                if vis_prefix:
                    start -= len(vis_prefix.group(0))
            prefix = text[:start]
            if prefix.endswith(". ") or not prefix:
                continue
            previous = prefix.rstrip()
            if previous.endswith(","):
                continue
            words = re.findall(r"[a-z']+", previous.lower())
            if words and words[-1] in connectors:
                continue
            if words and words[-1] in compound_predecessors.get(landmark, set()):
                continue
            if landmark == "consolidation" and len(words) >= 2:
                if words[-2:] == ["no", "focal"]:
                    continue
            # Preserve negated pathology lists (e.g., "no pneumonia effusions edema pneumothorax ...")
            if landmark in {"pleural", "pneumothorax", "pneumonia", "consolidation", "edema", "effusion", "cardiomegaly"}:
                recent_cut = max([p for p in insertion_points if p < start], default=0)
                last_clause = previous[recent_cut:].split(".")[-1].lower()
                neg_split = re.split(r"\b(?:no|without|nor|negative for|free of|clear of)\b", last_clause)
                if len(neg_split) > 1 and not re.search(
                    r"\b(?:is|are|was|were|seen|identified|present|noted|demonstrated)\b",
                    neg_split[-1],
                ):
                    continue

            if start > 0 and not text[:start].endswith(". "):
                insertion_points.add(start)

    for point in sorted(insertion_points, reverse=True):
        text = text[:point].rstrip() + ". " + text[point:].lstrip()

    text = re.sub(r"\s*,\s*\.", ",", text)
    text = re.sub(r"\s+,", ",", text)
    text = re.sub(r"\s*\.\s*", ". ", text)
    text = re.sub(r"\.{2,}", ".", text)
    text = re.sub(r"\s+", " ", text).strip(" .")

    dangling = {
        "and", "or", "nor", "with", "of", "in", "to", "from", "the", "a", "an",
        "has", "have", "had", "is", "are", "was", "were", "be", "been", "being",
        "do", "does", "did", "without", "such", "as", "yet", "although", "however",
    }
    sentences = []
    for sentence in (part.strip(" .") for part in text.split(".")):
        sentence = re.sub(
            r"^(?:findings|impression)\s*[:=-]?\s*",
            "",
            sentence,
            flags=re.IGNORECASE,
        ).strip(" ,")
        words = sentence.split()
        was_truncated = False
        ended_with_auxiliary = False
        while words and words[-1].lower() in dangling:
            removed = words.pop().lower()
            was_truncated = True
            ended_with_auxiliary = ended_with_auxiliary or removed in {
                "has", "have", "had", "is", "are", "was", "were", "be", "been",
                "being", "do", "does", "did",
            }
        if was_truncated and "and" in [word.lower() for word in words]:
            last_conjunction = max(
                index for index, word in enumerate(words) if word.lower() == "and"
            )
            words = words[:last_conjunction]
        elif ended_with_auxiliary or len(words) < 3:
            continue
        if len(words) >= 2:
            normalized = " ".join(words)
            normalized = normalized[0].upper() + normalized[1:]
            sentences.append(normalized)

    if not sentences:
        return "Heart size and mediastinal contours are within normal limits. The lungs are clear."
    return (". ".join(sentences) + ".").replace("__DEC__", ".")


def split_clinical_report(raw_text: str) -> dict:
    """Split normalized text into FINDINGS and IMPRESSION sections."""
    if not raw_text or not isinstance(raw_text, str):
        return {
            "findings": "No focal abnormality is described.",
            "impression": "No acute cardiopulmonary abnormality.",
            "raw": "",
        }

    # Respect explicit FINDINGS: / IMPRESSION: headers when present
    m_imp = re.search(r"\bimpression\s*[:=-]\s*", raw_text, flags=re.IGNORECASE)
    if m_imp:
        raw_findings = raw_text[: m_imp.start()].strip()
        raw_impression = raw_text[m_imp.end() :].strip()
        findings_norm = format_clinical_report(raw_findings) if raw_findings else ""
        impression_norm = format_clinical_report(raw_impression) if raw_impression else ""
        if findings_norm or impression_norm:
            return {
                "findings": findings_norm or "No focal abnormality is described.",
                "impression": impression_norm or "No acute cardiopulmonary abnormality.",
                "raw": format_clinical_report(raw_text),
            }

    text = format_clinical_report(raw_text)
    sentences = [sentence.strip() for sentence in text.split(".") if sentence.strip()]

    findings = []
    impression = []
    for sentence in sentences:
        low = sentence.lower()
        if any(marker in low for marker in ("no acute", "conclusion", "impression")):
            impression.append(sentence)
        else:
            findings.append(sentence)

    if not impression:
        negative = [s for s in findings if s.lower().startswith("no ")]
        if negative:
            impression = negative[-1:]
            findings = [s for s in findings if s not in impression]
        elif len(findings) > 1:
            impression = findings[-1:]
            findings = findings[:-1]
        elif len(findings) == 1:
            impression = ["Correlate clinically with findings above"]

    if not findings:
        findings = ["No focal abnormality is described"]
    if not impression:
        impression = ["No acute cardiopulmonary abnormality"]

    return {
        "findings": ". ".join(findings) + ".",
        "impression": ". ".join(impression) + ".",
        "raw": text,
    }


_MLC_IMPRESSION_PHRASES = {
    0: "cardiomediastinal widening",
    1: "cardiomegaly",
    2: "pulmonary opacity",
    3: "pulmonary nodule/lesion",
    4: "pulmonary edema/vascular congestion",
    5: "parenchymal consolidation",
    6: "possible pneumonia/infectious infiltrate",
    7: "atelectasis",
    8: "pneumothorax",
    9: "pleural effusion",
    10: "pleural thickening/scarring",
    11: "osseous fracture",
}

_MLC_CHECK_TERMS = {
    0: ("widened mediastinum", "mediastinal widening", "enlarged cardiomediastinal"),
    1: ("cardiomegaly", "enlarged heart", "enlargement of the cardiac", "cardiac silhouette is enlarged"),
    2: ("opacity", "opacities", "opacification", "infiltrate", "airspace disease"),
    3: ("nodule", "nodules", "mass", "lesion", "granuloma"),
    4: ("edema", "vascular congestion", "pulmonary congestion", "elevated pulmonary venous"),
    5: ("consolidation", "consolidations", "consolidated"),
    6: ("pneumonia", "infectious", "infection"),
    7: ("atelectasis", "atelectatic", "collapse"),
    8: ("pneumothorax",),
    9: ("effusion", "effusions", "pleural fluid"),
    10: ("pleural thickening", "scarring", "fibrosis"),
    11: ("fracture", "fractures"),
}


def _text_mentions_pathology_affirmatively(text_low: str, terms: tuple[str, ...]) -> bool:
    for sent in re.split(r"[.;!?]+", text_low):
        sent = sent.strip()
        if not sent:
            continue
        for term in terms:
            for m in re.finditer(rf"\b{re.escape(term)}\b", sent):
                prefix = sent[: m.start()]
                if not re.search(r"\b(?:no|not|without|nor|free of|negative for|absence of|clear of)\b", prefix):
                    return True
    return False


def sync_impression_with_mlc(
    structured: dict,
    mlc_probs,
    threshold: float = 0.50,
    max_items: int = 3,
) -> dict:
    """
    Đồng bộ mục IMPRESSION giữa nhánh Text Decoder và nhánh MLC Head của Multicriteria Transformer:
    - Giữ nguyên 100% văn bản sinh thật của Text Decoder ở mục FINDINGS.
    - Khi nhánh MLC phát hiện bệnh lý rõ (>= threshold) mà câu Decoder bị chạm trần max_len chưa kịp nhắc,
      bổ sung câu kết luận lâm sàng đồng bộ từ nhánh MLC vào IMPRESSION.
    """
    if mlc_probs is None or len(mlc_probs) < 12:
        return structured

    findings_text = structured.get("findings", "")
    impression_text = structured.get("impression", "")
    combined_low = f"{findings_text} {impression_text}".lower()

    # Sắp xếp các bệnh lý lâm sàng (0..11, không tính Support Devices / No Finding) theo xác suất giảm dần
    detected = [
        (idx, float(mlc_probs[idx]))
        for idx in range(12)
        if float(mlc_probs[idx]) >= threshold
    ]
    if not detected:
        return structured
    detected.sort(key=lambda x: x[1], reverse=True)

    # Nếu đã có bệnh đặc hiệu hơn (Edema/Consolidation/Pneumonia/Atelectasis) thì bỏ bớt nhãn chung Lung Opacity
    specific_present = any(idx in (4, 5, 6, 7) for idx, _ in detected)
    missing_phrases = []
    for idx, _ in detected:
        if idx == 2 and specific_present:
            continue
        terms = _MLC_CHECK_TERMS.get(idx, ())
        if not _text_mentions_pathology_affirmatively(combined_low, terms):
            phrase = _MLC_IMPRESSION_PHRASES.get(idx)
            if phrase and phrase not in missing_phrases:
                missing_phrases.append(phrase)
        if len(missing_phrases) >= max_items:
            break

    if not missing_phrases:
        return structured

    if len(missing_phrases) == 1:
        listed = missing_phrases[0]
    elif len(missing_phrases) == 2:
        listed = f"{missing_phrases[0]} and {missing_phrases[1]}"
    else:
        listed = ", ".join(missing_phrases[:-1]) + f", and {missing_phrases[-1]}"

    mlc_sentence_append = (
        f"Multicriteria MLC evaluation also indicates probable {listed}; "
        f"clinical correlation is recommended."
    )
    mlc_sentence_standalone = (
        f"Multicriteria MLC evaluation indicates probable {listed}; "
        f"clinical correlation is recommended."
    )

    # Loại bỏ các câu phủ định chung chung hoặc mâu thuẫn trực tiếp với bệnh lý MLC đã khẳng định rõ
    generic_fillers = (
        "no acute cardiopulmonary",
        "correlate clinically with findings above",
        "no acute findings",
        "no acute intrathoracic",
        "no acute disease",
    )
    kept_sentences = []
    for sent in re.split(r"(?<=[.!?])\s+", impression_text.strip()):
        s_clean = sent.strip()
        if not s_clean:
            continue
        s_low = s_clean.lower()
        if any(p in s_low for p in generic_fillers):
            continue
        # Kiểm tra xem câu này có phủ định trực tiếp 1 bệnh lý MLC đang kích hoạt mạnh không
        contradicts_mlc = False
        if re.search(r"\b(?:no|not|without|nor|free of|negative for|absence of)\b", s_low):
            for idx, _ in detected:
                if idx == 2 and specific_present:
                    continue
                terms = _MLC_CHECK_TERMS.get(idx, ())
                if any(re.search(rf"\b{re.escape(t)}\b", s_low) for t in terms) and not _text_mentions_pathology_affirmatively(s_low, terms):
                    contradicts_mlc = True
                    break
        if contradicts_mlc:
            continue
        kept_sentences.append(s_clean)

    if not kept_sentences:
        new_impression = mlc_sentence_standalone
    else:
        base_imp = " ".join(kept_sentences).rstrip(". ")
        new_impression = f"{base_imp}. {mlc_sentence_append}"

    out = dict(structured)
    out["impression"] = new_impression
    return out
