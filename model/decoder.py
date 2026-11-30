# decoder.py
# Memory-Augmented Transformer Decoder (Mô-đun giải mã văn bản tăng cường bộ nhớ)
# Theo cấu trúc đề xuất trong IEEE TMI 2022 (Hình 1), mở rộng hỗ trợ dẫn đường trực tiếp từ MLC Head:
# 1. Nhúng từ vựng (Word Embedding) + Nhúng vị trí thứ tự câu (Positional Embedding).
# 2. Mặt nạ nhân quả (Causal Mask) đảm bảo giải mã tự hồi quy.
# 3. Cơ chế Cross-Attention liên kết từ vựng với đặc trưng vùng ảnh X-quang (+ Disease Prompt Embeddings khi bật use_mlc_conditioning).
# 4. Memory-Driven LayerNorm (MLN) và Decoders Average Output.

import torch
import torch.nn as nn
from .memory_layernorm import MemoryDrivenLayerNorm, CausalRelationalMemory


class MemoryAugmentedDecoderLayer(nn.Module):
    # Một tầng Decoder: Causal Self-Attention -> Cross-Attention -> Feed-Forward
    # Hỗ trợ cả Post-LN + static memory (v1) và Pre-LN + causal relational memory (v2)
    def __init__(self, d_model, nhead, dim_ff, dropout, memory_dim, pre_ln: bool = False):
        super().__init__()
        self.pre_ln = pre_ln
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
            nn.Dropout(dropout),
        )
        self.norm1 = MemoryDrivenLayerNorm(d_model, memory_dim)
        self.norm2 = MemoryDrivenLayerNorm(d_model, memory_dim)
        self.norm3 = MemoryDrivenLayerNorm(d_model, memory_dim)

    def forward(
        self,
        x,
        memory,
        causal_mask,
        capture_cross_attn: bool = False,
        memory_state: torch.Tensor | None = None,
    ):
        if self.pre_ln:
            nx = self.norm1(x, memory_state)
            a, _ = self.self_attn(nx, nx, nx, attn_mask=causal_mask, need_weights=False)
            x = x + a

            nx = self.norm2(x, memory_state)
            a, cross_w = self.cross_attn(
                nx,
                memory,
                memory,
                need_weights=capture_cross_attn,
                average_attn_weights=True,
            )
            if capture_cross_attn:
                self.last_cross_attention = cross_w
            x = x + a
            x = x + self.ffn(self.norm3(x, memory_state))
            return x

        a, _ = self.self_attn(x, x, x, attn_mask=causal_mask, need_weights=False)
        x = self.norm1(x + a, memory_state)

        a, cross_w = self.cross_attn(
            x,
            memory,
            memory,
            need_weights=capture_cross_attn,
            average_attn_weights=True,
        )
        if capture_cross_attn:
            self.last_cross_attention = cross_w
        x = self.norm2(x + a, memory_state)
        x = self.norm3(x + self.ffn(x), memory_state)
        return x


class MemoryAugmentedDecoder(nn.Module):
    # Bộ giải mã sinh báo cáo hoàn chỉnh tích hợp vector bộ nhớ & tùy chọn Disease Prompt Embeddings từ MLC
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.use_pre_ln = bool(getattr(cfg, "use_pre_ln", False))
        self.use_relational_memory = bool(getattr(cfg, "use_relational_memory", False))
        self.token_embed = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_idx)
        self.pos_embed = nn.Parameter(torch.randn(1, cfg.max_seq_len, cfg.d_model) * 0.02)
        self.layers = nn.ModuleList([
            MemoryAugmentedDecoderLayer(
                cfg.d_model,
                cfg.nhead,
                cfg.dim_feedforward,
                cfg.dropout,
                cfg.memory_dim,
                pre_ln=self.use_pre_ln,
            )
            for _ in range(cfg.num_decoder_layers)
        ])
        if self.use_relational_memory:
            self.rel_memory = CausalRelationalMemory(
                cfg.d_model, cfg.memory_dim, nhead=min(4, cfg.nhead)
            )
        else:
            self.rel_memory = None
        self.final_norm = MemoryDrivenLayerNorm(cfg.d_model, cfg.memory_dim)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size)

        # Tùy chọn dẫn đường trực tiếp từ vector xác suất MLC sang Cross-Attention của Decoder
        # Giữ use_mlc_conditioning=False mặc định để tương thích hoàn toàn với các checkpoint cũ
        self.use_mlc_conditioning = bool(getattr(cfg, "use_mlc_conditioning", False))
        self.num_disease_prompts = int(getattr(cfg, "num_disease_prompts", 4))
        if self.use_mlc_conditioning:
            self.mlc_proj = nn.Sequential(
                nn.Linear(cfg.num_mlc_labels, cfg.d_model),
                nn.GELU(),
                nn.LayerNorm(cfg.d_model),
                nn.Linear(cfg.d_model, self.num_disease_prompts * cfg.d_model),
            )
            self.mlc_prompt_norm = nn.LayerNorm(cfg.d_model)
        else:
            self.mlc_proj = None
            self.mlc_prompt_norm = None

    @staticmethod
    def _causal_mask(T: int, device):
        return torch.triu(torch.ones(T, T, device=device, dtype=torch.bool), diagonal=1)

    def build_conditioned_memory(
        self,
        memory: torch.Tensor,
        mlc_probs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Chiếu vector xác suất bệnh lý từ MLC Head thành Disease Prompt Embeddings
        và ghép nối vào cuối Visual Memory (giữ nguyên chỉ số patch thị giác ở đầu chuỗi).
        """
        if not self.use_mlc_conditioning or self.mlc_proj is None or mlc_probs is None:
            return memory
        B = memory.size(0)
        disease_tokens = self.mlc_proj(mlc_probs).reshape(
            B, self.num_disease_prompts, self.cfg.d_model
        )
        disease_tokens = self.mlc_prompt_norm(disease_tokens)
        return torch.cat([memory, disease_tokens], dim=1)

    def forward(
        self,
        tgt_ids: torch.Tensor,
        memory: torch.Tensor,
        mlc_probs: torch.Tensor | None = None,
        return_cross_attn: bool = False,
    ):
        B, T = tgt_ids.shape
        x = self.token_embed(tgt_ids) + self.pos_embed[:, :T, :]
        mask = self._causal_mask(T, x.device)
        memory_cond = self.build_conditioned_memory(memory, mlc_probs)
        memory_state = self.rel_memory(x, mask) if self.rel_memory is not None else None

        layer_outs = []
        cross_attns = []
        for layer in self.layers:
            x = layer(
                x,
                memory_cond,
                mask,
                capture_cross_attn=return_cross_attn,
                memory_state=memory_state,
            )
            layer_outs.append(x)
            if return_cross_attn:
                cross_attns.append(layer.last_cross_attention)

        x_avg = torch.stack(layer_outs, dim=0).mean(dim=0)
        x = self.final_norm(x_avg, memory_state)
        logits = self.lm_head(x)
        txt_features = x
        if return_cross_attn:
            return logits, txt_features, cross_attns
        return logits, txt_features
