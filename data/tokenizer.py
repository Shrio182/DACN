# tokenizer.py
# Bộ tách từ và mã hóa (Word-Level Tokenizer) chuyên dụng cho báo cáo y tế tiếng Anh.
# Xây dựng từ điển dựa trên tần số xuất hiện của từ trong tập huấn luyện (Vocabulary).
# Các ký hiệu đặc biệt quy ước:
# <pad> = 0 : Đệm chuỗi cho bằng độ dài batch
# <bos> = 1 : Bắt đầu chuỗi (Beginning of Sentence)
# <eos> = 2 : Kết thúc chuỗi (End of Sentence)
# <unk> = 3 : Từ không có trong từ điển (Unknown token)

import re
import json
from collections import Counter

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
SPECIAL = [PAD, BOS, EOS, UNK]


class SimpleTokenizer:
    def __init__(self, vocab: dict = None, keep_punct: bool = False):
        self.vocab = vocab or {}
        self.keep_punct = keep_punct
        # Từ điển ngược chuyển từ mã ID sang từ vựng (itos: index-to-string)
        self.itos = {i: s for s, i in self.vocab.items()}

    @staticmethod
    def clean_report_text(text: str) -> str:
        """Làm sạch placeholder ẩn danh (xxxx, ___) và chuẩn hóa dấu câu tiếng Anh."""
        s = str(text or "").lower()
        s = re.sub(r"\bx{2,}\b", " ", s)
        s = re.sub(r"_{2,}", " ", s)
        s = re.sub(r"\s+", " ", s).strip()
        return s

    @staticmethod
    def tokenize(text: str, keep_punct: bool = False):
        # Tách từ giữ lại chữ, số, từ viết tắt y tế (patient's) và tùy chọn giữ dấu câu (. ,)
        cleaned = SimpleTokenizer.clean_report_text(text) if keep_punct else str(text).lower()
        if keep_punct:
            return re.findall(r"[a-z0-9]+(?:'[a-z]+)?|[.,]", cleaned)
        return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", cleaned)

    def build_vocab(self, reports, min_freq: int = 1, keep_punct: bool | None = None):
        kp = self.keep_punct if keep_punct is None else keep_punct
        self.keep_punct = kp
        # Đếm tần số xuất hiện của từng từ trong toàn bộ tập văn bản
        counter = Counter()
        for r in reports:
            counter.update(self.tokenize(r, keep_punct=kp))
        # Khởi tạo 4 token đặc biệt
        self.vocab = {s: i for i, s in enumerate(SPECIAL)}
        # Thêm các từ đạt ngưỡng tần suất tối thiểu min_freq
        for w, c in counter.most_common():
            if c >= min_freq:
                self.vocab[w] = len(self.vocab)
        self.itos = {i: s for s, i in self.vocab.items()}
        return self.vocab

    def encode(self, text: str, max_len: int, keep_punct: bool | None = None):
        kp = self.keep_punct if keep_punct is None else keep_punct
        tokens = self.tokenize(text, keep_punct=kp)[: max_len - 2]
        ids = [self.vocab.get(t, self.vocab[UNK]) for t in tokens]
        return [self.vocab[BOS]] + ids + [self.vocab[EOS]]

    def decode(self, ids):
        # Giải mã danh sách ID số nguyên ngược lại thành chuỗi văn bản tiếng Anh
        words = [self.itos.get(int(i), UNK) for i in ids]
        if EOS in words:
            words = words[: words.index(EOS)]
        filtered = [w for w in words if w not in (PAD, BOS)]
        text = " ".join(filtered)
        # Gắn dấu chấm/phẩy sát về phía trước cho tự nhiên
        text = re.sub(r"\s+([.,])", r"\1", text)
        return text.strip()

    def save(self, path: str):
        # Lưu từ điển ra file định dạng JSON
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.vocab, f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str):
        # Nạp từ điển từ file JSON có sẵn (hỗ trợ cả dict phẳng lẫn {"vocab": ...})
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        vocab = raw.get("vocab", raw) if isinstance(raw, dict) and "vocab" in raw else raw
        keep_punct = "." in vocab or "," in vocab
        return cls(vocab, keep_punct=keep_punct)

    def __len__(self):
        return len(self.vocab)
