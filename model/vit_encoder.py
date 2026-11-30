# vit_encoder.py
# Vision Transformer Encoder linh hoạt:
# 1. Hỗ trợ cấu hình patch_size=32 (lưới 14x14 = 196 patches, tương thích checkpoint cũ)
#    và patch_size=16 (lưới 28x28 = 784 patches, giữ chi tiết tổn thương nhỏ như nốt phổi, tràn khí viền).
# 2. Hỗ trợ tùy chọn khởi tạo từ backbone tiền huấn luyện y khoa/thị giác (BiomedCLIP qua open_clip hoặc ViT qua timm)
#    với lớp chiếu tuyến tính về d_model và cơ chế fallback an toàn về ViTEncoder thuần khi chạy offline.
# 3. Trích xuất bản đồ nhiệt Attention Heatmap với kích thước lưới 2D (grid_h x grid_w) tự động,
#    triệt tiêu attention sink ở viền ngoài cùng và làm mượt Gaussian trước khi nội suy.

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbedding(nn.Module):
    # Tách ảnh thành các vùng cục bộ (Patches) và chiếu tuyến tính lên chiều ẩn d_model
    def __init__(self, img_size: int, patch_size: int, in_channels: int, d_model: int):
        super().__init__()
        assert img_size % patch_size == 0, "img_size phải chia hết cho patch_size"
        self.grid_h = img_size // patch_size
        self.grid_w = img_size // patch_size
        self.grid_size = (self.grid_h, self.grid_w)
        self.num_patches = self.grid_h * self.grid_w
        # Chiếu trực tiếp flattened patch (P*P*C) -> d_model theo Fig.1 của bài báo
        self.proj = nn.Linear(patch_size * patch_size * in_channels, d_model)
        self.patch_size = patch_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Đầu vào: x có kích thước (B, C, H, W)
        # Đầu ra: (B, num_patches, d_model), với 448x448: patch 32 -> 196, patch 16 -> 784
        B, C, H, W = x.shape
        p = self.patch_size
        x = x.unfold(2, p, p).unfold(3, p, p)               # (B, C, nH, nW, p, p)
        x = x.reshape(B, C, -1, p * p).permute(0, 2, 1, 3)  # (B, num_patches, C, p*p)
        x = x.reshape(B, -1, C * p * p)                     # (B, num_patches, C*p*p)
        return self.proj(x)


class TransformerEncoderLayer(nn.Module):
    # Khối Transformer Encoder: hỗ trợ Post-LN (v1) và Pre-LN (v2 chuẩn bài báo)
    def __init__(self, d_model: int, nhead: int, dim_ff: int, dropout: float, pre_ln: bool = False):
        super().__init__()
        self.pre_ln = pre_ln
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, capture_attention: bool = False) -> torch.Tensor:
        if self.pre_ln:
            nx = self.norm1(x)
            a, attention = self.attn(
                nx, nx, nx, need_weights=capture_attention, average_attn_weights=True
            )
            if capture_attention:
                self.last_attention = attention
            x = x + a
            x = x + self.ffn(self.norm2(x))
            return x

        a, attention = self.attn(
            x,
            x,
            x,
            need_weights=capture_attention,
            average_attn_weights=True,
        )
        if capture_attention:
            self.last_attention = attention
        x = self.norm1(x + a)
        x = self.norm2(x + self.ffn(x))
        return x


class _PretrainedViTAdapter(nn.Module):
    """
    Wrapper tùy chọn cho backbone tiền huấn luyện (BiomedCLIP qua open_clip hoặc ViT qua timm)
    với lớp chiếu tuyến tính về d_model và trích xuất spatial attention grid.
    """

    def __init__(self, backbone: nn.Module, backbone_kind: str, in_dim: int, d_model: int, input_size: int, grid_size: tuple[int, int]):
        super().__init__()
        self.backbone = backbone
        self.backbone_kind = backbone_kind
        self.input_size = input_size
        self.grid_size = grid_size
        self.num_patches = grid_size[0] * grid_size[1]
        self.proj = nn.Linear(in_dim, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward_features_and_attn(self, x: torch.Tensor, capture_attention: bool = False):
        # Convert 1-channel grayscale X-ray to 3 channels & resize to backbone's expected resolution
        if x.size(1) == 1:
            x_rgb = x.repeat(1, 3, 1, 1)
        else:
            x_rgb = x
        if x_rgb.shape[-2:] != (self.input_size, self.input_size):
            x_rgb = F.interpolate(x_rgb, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)

        # Forward through timm/open_clip ViT trunk while extracting patch + cls tokens
        vit = self.backbone
        if hasattr(vit, "trunk"):  # open_clip TimmModel wrapper
            vit = vit.trunk

        tokens = vit.forward_features(x_rgb)
        if isinstance(tokens, dict):
            tokens = tokens.get("x_norm_clstoken", tokens.get("last_hidden_state"))

        cls_raw = tokens[:, 0]
        reg_raw = tokens[:, 1:]
        regional = self.norm(self.proj(reg_raw))
        cls_out = self.norm(self.proj(cls_raw))

        attn_map = None
        if capture_attention:
            # Cosine similarity fallback between projected [CLS] and patch tokens when attention blocks are fused
            sim = torch.bmm(
                F.normalize(cls_raw.unsqueeze(1), dim=-1),
                F.normalize(reg_raw, dim=-1).transpose(1, 2),
            ).squeeze(1)
            attn_map = torch.softmax(sim * 6.0, dim=-1)
        return regional, cls_out, attn_map


def _try_build_pretrained_adapter(cfg) -> _PretrainedViTAdapter | None:
    """Thử khởi tạo backbone tiền huấn luyện y khoa/thị giác; trả về None nếu offline/thiếu thư viện."""
    spec = getattr(cfg, "encoder_backbone", "vit") or "vit"
    use_pretrained = bool(getattr(cfg, "encoder_pretrained", False))
    if spec.lower() == "vit" and not use_pretrained:
        return None

    try:
        if spec.lower() == "biomedclip" or spec.lower().startswith("open_clip:"):
            import open_clip

            if spec.lower() == "biomedclip":
                model_name = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
                pretrained = None
            else:
                parts = spec.split(":", 2)
                model_name = parts[1]
                pretrained = parts[2] if len(parts) > 2 else None

            clip_model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
            visual = clip_model.visual
            in_dim = getattr(visual, "embed_dim", 768)
            trunk = getattr(visual, "trunk", visual)
            if hasattr(trunk, "embed_dim"):
                in_dim = trunk.embed_dim
            img_sz = 224
            patch_sz = 16
            if hasattr(trunk, "patch_embed") and hasattr(trunk.patch_embed, "img_size"):
                isz = trunk.patch_embed.img_size
                img_sz = isz[0] if isinstance(isz, (tuple, list)) else int(isz)
            if hasattr(trunk, "patch_embed") and hasattr(trunk.patch_embed, "patch_size"):
                psz = trunk.patch_embed.patch_size
                patch_sz = psz[0] if isinstance(psz, (tuple, list)) else int(psz)
            grid = (img_sz // patch_sz, img_sz // patch_sz)
            return _PretrainedViTAdapter(visual, "open_clip", in_dim, cfg.d_model, img_sz, grid)

        import timm

        timm_name = spec.split(":", 1)[1] if spec.lower().startswith("timm:") else "vit_base_patch16_224"
        vit = timm.create_model(timm_name, pretrained=True, num_classes=0)
        in_dim = getattr(vit, "num_features", getattr(vit, "embed_dim", 768))
        isz = getattr(vit.patch_embed, "img_size", 224)
        psz = getattr(vit.patch_embed, "patch_size", cfg.patch_size)
        img_sz = isz[0] if isinstance(isz, (tuple, list)) else int(isz)
        patch_sz = psz[0] if isinstance(psz, (tuple, list)) else int(psz)
        grid = (img_sz // patch_sz, img_sz // patch_sz)
        return _PretrainedViTAdapter(vit, "timm", in_dim, cfg.d_model, img_sz, grid)
    except Exception as exc:
        print(
            f"[ViTEncoder] Pretrained backbone '{spec}' unavailable ({type(exc).__name__}: {exc}); "
            f"falling back to pure ViTEncoder(patch_size={cfg.patch_size})."
        )
        return None


class ViTEncoder(nn.Module):
    # Bộ trích xuất đặc trưng thị giác hoàn chỉnh từ cặp ảnh X-quang
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.use_view_embedding = bool(getattr(cfg, "use_view_embedding", False))
        self.use_pre_ln = bool(getattr(cfg, "use_pre_ln", False))
        adapter = _try_build_pretrained_adapter(cfg)

        if adapter is not None:
            self.pretrained_adapter = adapter
            self.grid_size = adapter.grid_size
            self.num_patches = adapter.num_patches
        else:
            self.pretrained_adapter = None
            self.patch_embed = PatchEmbedding(cfg.img_size, cfg.patch_size, cfg.in_channels, cfg.d_model)
            self.grid_size = self.patch_embed.grid_size
            self.num_patches = self.patch_embed.num_patches
            # [CLS] token đại diện thông tin tổng quan của ảnh (dùng cho phân loại bệnh lý MLC & ITM)
            self.cls_token = nn.Parameter(torch.randn(1, 1, cfg.d_model) * 0.02)
            # Vector nhúng vị trí không gian cho num_patches + 1 [CLS] token
            self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches + 1, cfg.d_model) * 0.02)
            # Các lớp Transformer Encoder xếp chồng
            self.layers = nn.ModuleList([
                TransformerEncoderLayer(
                    cfg.d_model, cfg.nhead, cfg.dim_feedforward, cfg.dropout, pre_ln=self.use_pre_ln
                )
                for _ in range(cfg.num_encoder_layers)
            ])
            self.norm = nn.LayerNorm(cfg.d_model)

        if self.use_view_embedding:
            # Nhúng phân biệt góc chụp Frontal (0) và Lateral (1) trên cả regional & cls tokens
            self.view_embed = nn.Parameter(torch.randn(1, 2, 1, cfg.d_model) * 0.02)
        else:
            self.view_embed = None

    def encode_single(self, x: torch.Tensor):
        # Trích xuất đặc trưng cho một góc chụp đơn lẻ: (B, C, H, W) -> regional (B, N, d), cls (B, d)
        if self.pretrained_adapter is not None:
            regional, cls_out, _ = self.pretrained_adapter.forward_features_and_attn(x, capture_attention=False)
            return regional, cls_out

        B = x.size(0)
        x = self.patch_embed(x)                                    # (B, N, d)
        cls = self.cls_token.expand(B, -1, -1)                     # (B, 1, d)
        x = torch.cat([cls, x], dim=1) + self.pos_embed            # (B, N+1, d)
        for index, layer in enumerate(self.layers):
            x = layer(x, capture_attention=(index == len(self.layers) - 1))
        x = self.norm(x)
        return x[:, 1:], x[:, 0]                                   # regional features, cls token

    @staticmethod
    def _suppress_border_attention(grid: torch.Tensor, border_scale: float = 0.15) -> torch.Tensor:
        """Làm dịu 1 hàng/cột viền ngoài cùng (attention sink ở nền đen/mô mềm ngoài lồng ngực)."""
        if grid.size(-1) < 3 or grid.size(-2) < 3:
            return grid
        attenuated = grid.clone()
        interior_mean = attenuated[..., 1:-1, 1:-1].mean(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
        cap = 0.5 * interior_mean
        mask = torch.ones_like(attenuated)
        mask[..., 0, :] = border_scale
        mask[..., -1, :] = border_scale
        mask[..., :, 0] = border_scale
        mask[..., :, -1] = border_scale
        attenuated = attenuated * mask
        border_capped = torch.minimum(attenuated, cap)
        is_border = mask < 1.0
        attenuated = torch.where(is_border, border_capped, attenuated)
        return attenuated / attenuated.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-8)

    @staticmethod
    def _gaussian_blur_grid(grid: torch.Tensor) -> torch.Tensor:
        """Làm mượt nhẹ bản đồ chú ý 2D bằng bộ lọc Gaussian 3x3 trước khi nội suy."""
        b, v, h, w = grid.shape
        kernel = torch.tensor(
            [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]],
            device=grid.device,
            dtype=grid.dtype,
        ) / 16.0
        kernel = kernel.view(1, 1, 3, 3)
        flat = grid.reshape(b * v, 1, h, w)
        padded = F.pad(flat, (1, 1, 1, 1), mode="replicate")
        smoothed = F.conv2d(padded, kernel)
        return smoothed.reshape(b, v, h, w)

    @staticmethod
    def _minmax_norm_grid(grid: torch.Tensor) -> torch.Tensor:
        g_min = grid.amin(dim=(-2, -1), keepdim=True)
        g_max = grid.amax(dim=(-2, -1), keepdim=True)
        return (grid - g_min) / (g_max - g_min + 1e-8)

    @torch.no_grad()
    def get_attention_heatmap(
        self,
        images: torch.Tensor,
        img_size: int = 448,
        cross_attention: torch.Tensor = None,
        disease_attention: torch.Tensor = None,
        return_patch_grid: bool = False,
    ):
        """
        Trích trọng số Self-Attention từ [CLS] tới lưới patch (grid_h x grid_w) ở tầng Encoder cuối,
        triệt tiêu attention sink ở viền ngoài cùng, ưu tiên kết hợp Disease-Query Spatial Attention
        và Decoder Cross-Attention (tập trung vào vùng bệnh lý), rồi làm mượt Gaussian nhẹ
        trước khi nội suy lên (img_size, img_size).
        """
        if images.dim() == 4:
            images = images.unsqueeze(1)
        if images.dim() != 5:
            raise ValueError("Expected (B,C,H,W) or (B,V,C,H,W)")

        batch_size, view_count = images.shape[:2]
        grid_h, grid_w = self.grid_size
        heatmaps = []

        for view_index in range(view_count):
            view = images[:, view_index]
            if self.pretrained_adapter is not None:
                _, _, cls_attention = self.pretrained_adapter.forward_features_and_attn(
                    view, capture_attention=True
                )
            else:
                patches = self.patch_embed(view)
                cls = self.cls_token.expand(batch_size, -1, -1)
                tokens = torch.cat((cls, patches), dim=1) + self.pos_embed

                for index, layer in enumerate(self.layers):
                    tokens = layer(
                        tokens,
                        capture_attention=(index == len(self.layers) - 1),
                    )
                tokens = self.norm(tokens)
                cls_attention = self.layers[-1].last_attention[:, 0, 1:]

            cls_attention = cls_attention / cls_attention.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            if grid_h * grid_w != cls_attention.size(-1):
                side = int(cls_attention.size(-1) ** 0.5)
                if side * side != cls_attention.size(-1):
                    raise RuntimeError("Patch count cannot form a 2D attention grid")
                gh, gw = side, side
            else:
                gh, gw = grid_h, grid_w

            grid = cls_attention.reshape(batch_size, 1, gh, gw)
            grid = self._suppress_border_attention(grid)
            heatmaps.append(grid)

        patch_grid = torch.cat(heatmaps, dim=1)  # (B, V, gh, gw)

        def _align_spatial_map(spatial: torch.Tensor) -> torch.Tensor:
            m = spatial.to(device=patch_grid.device, dtype=patch_grid.dtype)
            if m.dim() == 3:
                m = m.unsqueeze(1)
            if m.size(1) == 1 and view_count > 1:
                m = m.expand(-1, view_count, -1, -1)
            if m.shape[-2:] != patch_grid.shape[-2:]:
                m = F.interpolate(m, size=patch_grid.shape[-2:], mode="bilinear", align_corners=False)
            return self._suppress_border_attention(m)

        if disease_attention is not None and cross_attention is not None:
            disease = _align_spatial_map(disease_attention)
            cross = _align_spatial_map(cross_attention)
            patch_grid = (
                0.50 * self._minmax_norm_grid(disease)
                + 0.35 * self._minmax_norm_grid(cross)
                + 0.15 * self._minmax_norm_grid(patch_grid)
            )
            patch_grid = patch_grid / patch_grid.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
        elif disease_attention is not None:
            disease = _align_spatial_map(disease_attention)
            patch_grid = 0.75 * self._minmax_norm_grid(disease) + 0.25 * self._minmax_norm_grid(patch_grid)
            patch_grid = patch_grid / patch_grid.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
        elif cross_attention is not None:
            cross = _align_spatial_map(cross_attention)
            patch_grid = 0.65 * self._minmax_norm_grid(cross) + 0.35 * self._minmax_norm_grid(patch_grid)
            patch_grid = patch_grid / patch_grid.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-8)

        smoothed_grid = self._gaussian_blur_grid(patch_grid)
        upsampled = F.interpolate(
            smoothed_grid,
            size=(img_size, img_size),
            mode="bilinear",
            align_corners=False,
        )
        if return_patch_grid:
            return upsampled, smoothed_grid
        return upsampled

    def forward(self, images: torch.Tensor):
        # Đầu vào:
        # - Ảnh đơn: (B, C, H, W) hoặc Cặp ảnh 2 góc: (B, V, C, H, W) với V=2 (Frontal + Lateral)
        # Đầu ra:
        # - regional_features: (B, V*N, d_model) — đặc trưng vùng cho Cross-Attention (392 với patch 32, 1568 với patch 16)
        # - cls_global: (B, d_model) — trung bình cộng vector CLS để phân loại bệnh lý và so khớp ITM
        if images.dim() == 4:
            images = images.unsqueeze(1)                            # (B, 1, C, H, W)
        B, V = images.shape[:2]
        regionals, clss = [], []
        for v in range(V):
            reg, cls = self.encode_single(images[:, v])
            if self.view_embed is not None:
                v_idx = min(v, self.view_embed.size(1) - 1)
                ve = self.view_embed[:, v_idx]                      # (1, 1, d_model)
                reg = reg + ve
                cls = cls + ve.squeeze(1)
            regionals.append(reg)
            clss.append(cls)
        regional_features = torch.cat(regionals, dim=1)             # (B, V*N, d)
        cls_global = torch.stack(clss, dim=0).mean(dim=0)           # (B, d)
        return regional_features, cls_global
