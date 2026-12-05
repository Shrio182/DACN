# config.py
# Tập hợp toàn bộ siêu tham số cấu hình của mô hình và quá trình huấn luyện.
# Hỗ trợ ba chế độ:
# - paper (Chuẩn bài báo IEEE TMI 2022: patch 32x32 -> 392 patches cho 2 góc chụp, Pre-LN,
#   Causal Relational Memory, MLC=[CLS]+BCE, ITM=cls_cosine, không dùng mở rộng v2).
# - v1 (Tương thích ngược 100% với các checkpoint lưu sẵn trong artifacts/).
# - v2 (Tái cấu trúc nâng cao: patch 16x16, Pre-LN, View Embedding, Disease-Query MLC,
#   Relational Memory MLN, Region-Token ITM, MLC Conditioning và Asymmetric Loss).

from dataclasses import dataclass


@dataclass
class ModelConfig:
    # --- Cấu hình ảnh đầu vào (32x32=196 patches cho v1, 16x16=784 patches cho v2) ---
    img_size: int = 448            # Kích thước ảnh chuẩn hóa: 448 x 448
    patch_size: int = 32           # 32 -> 14x14 (196 patches); 16 -> 28x28 (784 patches)
    in_channels: int = 1           # Ảnh X-quang Grayscale 1 kênh

    # --- Tùy chọn Backbone Encoder tiền huấn luyện y khoa / thị giác ---
    encoder_backbone: str = "vit"  # "vit" (thuần từ đầu), hoặc "biomedclip" / "timm:<name>" / "open_clip:<model>:<pretrained>"
    encoder_pretrained: bool = False
    use_view_embedding: bool = False   # v2: Phân biệt góc chụp Frontal (0) và Lateral (1)
    use_pre_ln: bool = False           # v2: Pre-LayerNorm chuẩn IEEE TMI 2022

    # --- Dẫn đường trực tiếp từ nhánh MLC sang Decoder ---
    use_mlc_conditioning: bool = False  # True -> chiếu xác suất MLC thành Disease Prompt Tokens ghép vào Decoder Memory
    num_disease_prompts: int = 4        # Số token ngữ cảnh bệnh lý sinh ra từ mlc_proj
    mlc_head_type: str = "cls"          # "cls" (v1) hoặc "disease_query" (v2: Spatial Cross-Attention theo từng bệnh)

    # --- Kích thước mô hình Transformer (d_model = 512, 8 heads, 3 tầng) ---
    d_model: int = 512             # Chiều vector ẩn chung cho cả Encoder và Decoder
    nhead: int = 8                 # Số lượng cơ chế tập trung (Attention Heads)
    num_encoder_layers: int = 3    # 3 lớp Vision Transformer Encoder
    num_decoder_layers: int = 3    # 3 lớp Memory-Augmented Text Decoder
    dim_feedforward: int = 2048    # Chiều ẩn của mạng FFN
    dropout: float = 0.1           # Tỉ lệ Dropout chống quá khớp (Overfitting)

    # --- Cấu hình văn bản báo cáo ---
    max_seq_len: int = 60          # Độ dài chuỗi từ tối đa của báo cáo y khoa (60 từ)
    vocab_size: int = 1000         # Kích thước từ vựng (tự động cập nhật theo vocab.json)
    pad_idx: int = 0               # Mã ID của token đệm <pad>

    # --- Phân loại bệnh lý đa nhãn (Multi-Label Classification) ---
    # Archive dùng 65 nhãn MeSH; Unified/TimPhoi/MIMIC dùng 14 nhãn CheXpert chuẩn
    num_mlc_labels: int = 65
    loss_mlc_type: str = "bce"     # "bce" (v1) hoặc "asl" (Asymmetric Loss chống lệch nhãn âm/dương)

    # --- Chuẩn hóa lớp điều khiển bởi bộ nhớ (Memory-Driven LayerNorm) ---
    memory_dim: int = 64           # Chiều của vector bộ nhớ điều khiển tham số chuẩn hóa
    use_relational_memory: bool = False  # v2: Bộ nhớ tuần tự nhân quả cập nhật theo từng từ đã sinh

    # --- Ghép nối ảnh - văn bản (Image-Text Matching) ---
    itm_dim: int = 512             # Chiều không gian biểu diễn chung giữa ảnh và từ vựng
    itm_mode: str = "cls_cosine"   # "cls_cosine" (v1) hoặc "region_token" (v2: Patch-to-Token Temporal Alignment)
    use_paired_views: bool = True  # Sử dụng cặp 2 góc chụp (Frontal + Lateral)
    temporal_alpha: float = 0.5    # Trọng số thời gian (N_r - i + 1)^(-alpha)

    @classmethod
    def paper(cls, **overrides) -> "ModelConfig":
        """Cấu hình chuẩn bài báo IEEE TMI 2022 (Pure Transformer, 2 góc chụp = 392 patches)."""
        cfg = cls(
            img_size=448,
            patch_size=32,
            in_channels=1,
            encoder_backbone="vit",
            encoder_pretrained=False,
            use_view_embedding=False,
            use_pre_ln=True,
            use_mlc_conditioning=False,
            num_disease_prompts=4,
            mlc_head_type="cls",
            d_model=512,
            nhead=8,
            num_encoder_layers=3,
            num_decoder_layers=3,
            dim_feedforward=2048,
            dropout=0.1,
            max_seq_len=60,
            num_mlc_labels=65,
            loss_mlc_type="bce",
            memory_dim=64,
            use_relational_memory=True,
            itm_dim=512,
            itm_mode="cls_cosine",
            use_paired_views=True,
            temporal_alpha=0.5,
        )
        for k, v in overrides.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg

    @classmethod
    def v2_unified(cls, **overrides) -> "ModelConfig":
        """Cấu hình tái cấu trúc v2 tối ưu nhận diện bệnh lý và bản đồ nhiệt định vị tổn thương."""
        cfg = cls(
            img_size=448,
            patch_size=16,
            in_channels=1,
            encoder_backbone="vit",
            encoder_pretrained=False,
            use_view_embedding=True,
            use_pre_ln=True,
            use_mlc_conditioning=True,
            num_disease_prompts=4,
            mlc_head_type="disease_query",
            d_model=512,
            nhead=8,
            num_encoder_layers=3,
            num_decoder_layers=3,
            dim_feedforward=2048,
            dropout=0.1,
            max_seq_len=60,
            num_mlc_labels=14,
            loss_mlc_type="asl",
            memory_dim=64,
            use_relational_memory=True,
            itm_dim=512,
            itm_mode="region_token",
            use_paired_views=True,
            temporal_alpha=0.5,
        )
        for k, v in overrides.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg


@dataclass
class TrainConfig:
    batch_size: int = 16            # Kích thước mini-batch = 16
    epochs: int = 30                # Huấn luyện trong 30 epochs
    lr_encoder: float = 5e-5        # Tốc độ học riêng cho Vision Transformer Encoder
    lr_rest: float = 1e-4           # Tốc độ học cho Text Decoder và các đầu phụ trợ
    weight_decay: float = 1e-4      # Hệ số suy giảm trọng số L2
    warmup_epochs: int = 2          # Số epoch khởi động tuyến tính (Linear Warmup)
    min_lr_ratio: float = 0.05      # Tỉ lệ LR tối thiểu cuối chu kỳ Cosine Annealing
    use_cosine_lr: bool = True      # Bật lịch trình Warmup + Cosine Annealing
    grad_clip: float = 1.0          # Ngưỡng cắt gradient tránh bùng nổ
    use_weighted_sampler: bool = True  # Tăng tần suất lấy mẫu các ca có bệnh hiếm

    # Trọng số các thành phần hàm mất mát theo Công thức 12 trong bài báo:
    # L_total = lambda_rg * L_RG + lambda_mlc * L_MLC + lambda_itm * L_ITM
    lambda_rg: float = 1.0          # Trọng số mất mát sinh báo cáo
    lambda_mlc: float = 2.0         # Trọng số mất mát phân loại bệnh lý
    lambda_itm_max: float = 5.0     # Trọng số mất mát ghép cặp ảnh-văn bản

    # Siêu tham số cho hàm mất mát ITM Triplet Loss (Công thức 9 và 10)
    itm_epsilon: float = 0.05       # Biên cách biệt Triplet Margin
    itm_mu: float = 0.025           # Hệ số chuẩn hóa Frobenius norm

    # Siêu tham số Asymmetric Loss cho MLC mất cân bằng dữ liệu
    asl_gamma_neg: float = 4.0
    asl_gamma_pos: float = 1.0
    asl_clip: float = 0.05
