# heads.py
# Các đầu dự đoán phụ trợ (Auxiliary Heads) cho mô hình giám sát đa tiêu chí:
# 1. MLC Head (Multi-Label Classification):
#    - "cls" (v1): Dự đoán từ vector CLS toàn cục.
#    - "disease_query" (v2): Dùng K Learnable Disease Queries thực hiện Cross-Attention
#      lên các patch ảnh vùng, vừa nâng cao độ chính xác chẩn đoán từng bệnh,
#      vừa xuất trực tiếp bản đồ không gian bệnh lý (Disease Spatial Attention) cho Heatmap.
# 2. ITM Head (Image-Text Matching):
#    - "cls_cosine" (v1): Tương đồng cosine giữa CLS ảnh và đặc trưng từng từ.
#    - "region_token" (v2): Khớp cục bộ Patch-to-Token (max over patches) kèm trọng số thời gian.

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLCHead(nn.Module):
    # Đầu phân loại đa nhãn bệnh lý hỗ trợ cả v1 ("cls") và v2 ("disease_query")
    def __init__(
        self,
        d_model: int,
        num_labels: int,
        head_type: str = "cls",
        nhead: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.head_type = head_type
        self.num_labels = num_labels

        if head_type == "disease_query":
            self.disease_queries = nn.Parameter(torch.randn(1, num_labels, d_model) * 0.02)
            self.norm_q = nn.LayerNorm(d_model)
            self.norm_kv = nn.LayerNorm(d_model)
            self.cross_attn = nn.MultiheadAttention(
                d_model, nhead, dropout=dropout, batch_first=True
            )
            self.ffn = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 2, d_model),
                nn.Dropout(dropout),
            )
            self.norm_out = nn.LayerNorm(d_model)
            self.classifier = nn.Linear(d_model, 1)
            self.cls_residual = nn.Linear(d_model, num_labels)
        else:
            self.norm = nn.LayerNorm(d_model)
            self.proj = nn.Linear(d_model, num_labels)

    def forward(
        self,
        cls_token: torch.Tensor,
        regional_features: torch.Tensor | None = None,
        return_attention: bool = False,
    ):
        if self.head_type != "disease_query" or regional_features is None:
            logits = self.proj(self.norm(cls_token)) if hasattr(self, "proj") else self.cls_residual(cls_token)
            if return_attention:
                return logits, None
            return logits

        B = regional_features.size(0)
        q = self.norm_q(self.disease_queries.expand(B, -1, -1))
        kv = self.norm_kv(regional_features)
        attended, attn_w = self.cross_attn(
            q, kv, kv, need_weights=return_attention, average_attn_weights=True
        )
        h = q + attended
        h = h + self.ffn(h)
        h = self.norm_out(h)
        spatial_logits = self.classifier(h).squeeze(-1)             # (B, K)
        logits = spatial_logits + 0.25 * self.cls_residual(cls_token)
        if return_attention:
            return logits, attn_w                                   # attn_w: (B, K, V*N)
        return logits

    @torch.no_grad()
    def get_disease_heatmap(
        self,
        cls_token: torch.Tensor,
        regional_features: torch.Tensor,
        num_patches: int,
        grid_size: tuple[int, int],
        threshold: float = 0.35,
        no_finding_idx: int | None = 13,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """
        Trích bản đồ không gian tổng hợp từ các bệnh lý có xác suất vượt ngưỡng trên phim Frontal.
        Trả về (disease_grid (B, 1, gh, gw) hoặc None nếu không có bệnh vượt ngưỡng, probs (B, K)).
        """
        logits, attn_w = self.forward(cls_token, regional_features, return_attention=True)
        probs = torch.sigmoid(logits)
        if attn_w is None:
            return None, probs

        gh, gw = grid_size
        frontal_attn = attn_w[:, :, :num_patches]                   # (B, K, N)
        weights = probs.clone()
        if no_finding_idx is not None and 0 <= no_finding_idx < weights.size(1):
            weights[:, no_finding_idx] = 0.0

        active_mask = (weights >= threshold).float()
        # Nếu có ít nhất 1 bệnh vượt ngưỡng thì tập trung vào đúng các bệnh đó;
        # nếu chưa vượt ngưỡng thì chỉ trả về None để tránh tô giả vùng bệnh.
        has_disease = active_mask.sum(dim=1, keepdim=True) > 0
        eff_w = (weights ** 2) * active_mask                        # (B, K)
        denom = eff_w.sum(dim=1, keepdim=True).clamp_min(1e-8)
        eff_w = torch.where(has_disease, eff_w / denom, torch.zeros_like(eff_w))

        if not has_disease.any():
            return None, probs

        combined = torch.bmm(eff_w.unsqueeze(1), frontal_attn).squeeze(1)  # (B, N)
        return combined.reshape(cls_token.size(0), 1, gh, gw), probs


class ITMHead(nn.Module):
    # Đầu so khớp ảnh - văn bản với trọng số thời gian (Temporal-Weighted ITM)
    # Hỗ trợ cả "cls_cosine" (v1) và "region_token" (v2: Patch-to-Token Max-Sim Alignment).
    def __init__(
        self,
        d_model: int,
        itm_dim: int,
        temporal_alpha: float = 0.5,
        mode: str = "cls_cosine",
    ):
        super().__init__()
        self.img_proj = nn.Linear(d_model, itm_dim)
        self.txt_proj = nn.Linear(d_model, itm_dim)
        self.temporal_alpha = temporal_alpha
        self.mode = mode

    def _temporal_weights(self, padding_mask: torch.Tensor, device, dtype) -> torch.Tensor:
        B, T = padding_mask.shape
        valid_lengths = padding_mask.sum(dim=-1)                    # (B,)
        pos = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
        dist_to_end = (valid_lengths.unsqueeze(1) - pos).float()    # N_r - i + 1
        valid_pos_mask = (dist_to_end >= 1.0) & padding_mask
        dist_to_end_safe = dist_to_end.clamp(min=1.0)
        return (dist_to_end_safe.pow(-self.temporal_alpha) * valid_pos_mask.float()).to(dtype)

    def forward(
        self,
        img_cls: torch.Tensor,              # (B, d_model)
        txt_features: torch.Tensor,         # (B, T, d_model)
        padding_mask: torch.Tensor,         # (B, T)
        regional_features: torch.Tensor | None = None,  # (B, M, d_model) cho mode="region_token"
    ) -> torch.Tensor:
        B, T, _ = txt_features.shape
        txt = F.normalize(self.txt_proj(txt_features), dim=-1)      # (B, T, D)

        if self.mode == "region_token" and regional_features is not None:
            # Fine-grained Patch-to-Token alignment (FILIP-style) + CLS global residual
            reg = F.normalize(self.img_proj(regional_features), dim=-1)  # (B, M, D)
            # sim_patch_tok[i, m, j, t] -> lấy max theo m (patch khớp nhất cho từ t của báo cáo j)
            patch_tok_sim = torch.einsum("bmd,jtd->bjmt", reg, txt)      # (B, B, M, T)
            sim_region = patch_tok_sim.max(dim=2).values                 # (B, B, T)
            img = F.normalize(self.img_proj(img_cls), dim=-1)
            sim_cls = torch.einsum("bd,jtd->bjt", img, txt)              # (B, B, T)
            sim_per_token = 0.70 * sim_region + 0.30 * sim_cls
        else:
            img = F.normalize(self.img_proj(img_cls), dim=-1)            # (B, D)
            sim_per_token = torch.einsum("bd,jtd->bjt", img, txt)        # (B, B, T)

        temporal_weights = self._temporal_weights(padding_mask, txt_features.device, sim_per_token.dtype)
        w = temporal_weights.unsqueeze(0).expand(B, -1, -1)         # (B, B, T)
        w_sum = w.sum(dim=-1).clamp(min=1e-6)                       # (B, B)
        return (sim_per_token * w).sum(dim=-1) / w_sum              # (B, B)
