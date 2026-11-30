# memory_layernorm.py
# Memory-Driven LayerNorm (Cơ chế chuẩn hóa lớp điều khiển bởi bộ nhớ)
# Hỗ trợ cả 2 chế độ:
# - v1 (Static memory parameter): Giữ nguyên tương thích ngược với các checkpoint cũ.
# - v2 (Causal Relational Memory): Cập nhật vector bộ nhớ tuần tự theo các từ đã sinh
#   (tuân thủ cơ chế nhân quả, không rò rỉ tương lai) trước khi điều biến gamma & beta.

import torch
import torch.nn as nn


class CausalRelationalMemory(nn.Module):
    """
    Bộ nhớ quan hệ tuần tự nhân quả (Causal Relational Memory):
    Tại mỗi bước thời gian t, kết hợp trạng thái từ hiện tại với bộ nhớ tích lũy
    từ các bước 0..t qua GRU và Multi-Head Self-Attention trên các slot bộ nhớ
    (tương thích chạy song song toàn bộ chuỗi khi Teacher Forcing).
    """

    def __init__(self, d_model: int, memory_dim: int = 64, nhead: int = 4):
        super().__init__()
        self.rnn = nn.GRU(d_model, memory_dim, batch_first=True)
        self.slot_proj = nn.Linear(memory_dim, d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, memory_dim),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor, causal_mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        x: (B, T, d_model) -> memory_seq: (B, T, memory_dim)
        """
        h_seq, _ = self.rnn(x)                     # (B, T, memory_dim), nhân quả chặt theo t
        q = self.slot_proj(h_seq)                  # (B, T, d_model)
        if causal_mask is None:
            T = x.size(1)
            causal_mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        rel, _ = self.attn(q, q, q, attn_mask=causal_mask, need_weights=False)
        return self.out_proj(q + rel)              # (B, T, memory_dim)


class MemoryDrivenLayerNorm(nn.Module):
    # Khối chuẩn hóa thích ứng với vector memory tĩnh (v1) hoặc memory tuần tự (v2)
    def __init__(self, d_model: int, memory_dim: int = 64, eps: float = 1e-5):
        super().__init__()
        self.ln = nn.LayerNorm(d_model, eps=eps)
        self.memory = nn.Parameter(torch.randn(memory_dim) * 0.02)
        self.to_gamma = nn.Linear(memory_dim, d_model)
        self.to_beta = nn.Linear(memory_dim, d_model)

    def forward(self, x: torch.Tensor, memory_state: torch.Tensor | None = None) -> torch.Tensor:
        # x: (B, T, d_model); memory_state: None -> dùng self.memory; hoặc (B, T, memory_dim) / (B, memory_dim)
        x = self.ln(x)
        mem = self.memory if memory_state is None else memory_state
        gamma = self.to_gamma(mem)
        beta = self.to_beta(mem)
        if gamma.dim() == 2:
            gamma = gamma.unsqueeze(1)
            beta = beta.unsqueeze(1)
        return x * (1.0 + gamma) + beta
