# full_model.py
# Mô hình hoàn chỉnh: Multicriteria Supervised Transformer (IEEE TMI 2022).
# Tích hợp toàn diện:
# - Vision Transformer Encoder (hỗ trợ patch_size 32 hoặc 16, và tùy chọn backbone tiền huấn luyện y khoa).
# - Memory-Augmented Text Decoder (hỗ trợ dẫn đường trực tiếp từ MLC Head khi use_mlc_conditioning=True).
# - Ba nhánh giám sát: Sinh từ (RG), Phân loại bệnh lý (MLC), So khớp ảnh-văn bản (ITM).
# - Cơ chế giải mã Visual-Grounded Contrastive Guidance phá vỡ Mode Collapse.

import torch
import torch.nn as nn

from .vit_encoder import ViTEncoder
from .decoder import MemoryAugmentedDecoder
from .heads import MLCHead, ITMHead
from .losses import (
    term_weighted_cross_entropy,
    mlc_bce_loss,
    asymmetric_mlc_loss,
    itm_triplet_loss,
)


class MulticriteriaTransformer(nn.Module):
    def __init__(self, mcfg, tcfg):
        super().__init__()
        self.mcfg = mcfg
        self.tcfg = tcfg
        self.use_mlc_conditioning = bool(getattr(mcfg, "use_mlc_conditioning", False))
        self.mlc_head_type = getattr(mcfg, "mlc_head_type", "cls")
        self.loss_mlc_type = getattr(mcfg, "loss_mlc_type", "bce")
        self.itm_mode = getattr(mcfg, "itm_mode", "cls_cosine")

        self.encoder = ViTEncoder(mcfg)
        self.decoder = MemoryAugmentedDecoder(mcfg)
        self.mlc_head = MLCHead(
            mcfg.d_model,
            mcfg.num_mlc_labels,
            head_type=self.mlc_head_type,
            nhead=mcfg.nhead,
            dropout=mcfg.dropout,
        )
        self.itm_head = ITMHead(
            mcfg.d_model,
            mcfg.itm_dim,
            mcfg.temporal_alpha,
            mode=self.itm_mode,
        )

    def _compute_mlc_loss(self, mlc_logits: torch.Tensor, mlc_labels: torch.Tensor) -> torch.Tensor:
        if self.loss_mlc_type == "asl":
            return asymmetric_mlc_loss(
                mlc_logits,
                mlc_labels,
                gamma_neg=getattr(self.tcfg, "asl_gamma_neg", 4.0),
                gamma_pos=getattr(self.tcfg, "asl_gamma_pos", 1.0),
                clip=getattr(self.tcfg, "asl_clip", 0.05),
            )
        return mlc_bce_loss(mlc_logits, mlc_labels)

    def forward_mlc_only(self, images: torch.Tensor, mlc_labels: torch.Tensor):
        """Giai đoạn 1: Tiền huấn luyện Encoder + Disease-Query MLC để khóa vùng bệnh lý."""
        regional_features, cls_global = self.encoder(images)
        mlc_logits = self.mlc_head(cls_global, regional_features)
        l_mlc = self._compute_mlc_loss(mlc_logits, mlc_labels)
        return l_mlc, {"mlc": l_mlc.item(), "total": l_mlc.item()}, mlc_logits

    def forward(
        self,
        images: torch.Tensor,                  # (B, C, H, W) hoặc (B, V, C, H, W)
        report_ids: torch.Tensor,              # (B, T)
        mlc_labels: torch.Tensor = None,       # (B, num_labels)
        term_weight_table: torch.Tensor = None,
        use_gt_mlc_ratio: float = 0.0,
    ):
        # 1. Trích xuất đặc trưng thị giác qua Vision Transformer
        regional_features, cls_global = self.encoder(images)

        # 2. Dự đoán bệnh lý từ MLC Head (dùng cho loss MLC và/hoặc dẫn đường Decoder)
        mlc_logits = None
        mlc_probs = None
        if self.use_mlc_conditioning or mlc_labels is not None:
            mlc_logits = self.mlc_head(cls_global, regional_features)
            if self.use_mlc_conditioning:
                pred_probs = torch.sigmoid(mlc_logits)
                if mlc_labels is not None and use_gt_mlc_ratio > 0.0:
                    mlc_probs = (1.0 - use_gt_mlc_ratio) * pred_probs + use_gt_mlc_ratio * mlc_labels
                else:
                    mlc_probs = pred_probs

        # 3. Chuẩn bị đầu vào cho Decoder theo nguyên tắc Teacher Forcing
        dec_input = report_ids[:, :-1]
        logits, txt_features = self.decoder(
            dec_input,
            regional_features,
            mlc_probs=mlc_probs,
        )

        total_loss = torch.tensor(0.0, device=images.device)
        loss_dict = {}

        # Tiêu chí 1: Term-Weighted Report Generation Loss (L_RG)
        if term_weight_table is not None:
            l_rg = term_weighted_cross_entropy(
                logits, report_ids[:, 1:], term_weight_table, self.mcfg.pad_idx
            )
            total_loss = total_loss + self.tcfg.lambda_rg * l_rg
            loss_dict["rg"] = l_rg.item()

        # Tiêu chí 2: Multi-Label Classification Loss (L_MLC)
        if mlc_labels is not None:
            l_mlc = self._compute_mlc_loss(mlc_logits, mlc_labels)
            total_loss = total_loss + self.tcfg.lambda_mlc * l_mlc
            loss_dict["mlc"] = l_mlc.item()

        # Tiêu chí 3: Temporal-Weighted Image-Text Matching Loss (L_ITM)
        if term_weight_table is not None:
            padding_mask = (dec_input != self.mcfg.pad_idx)
            sim_matrix = self.itm_head(
                cls_global,
                txt_features,
                padding_mask,
                regional_features=regional_features if self.itm_mode == "region_token" else None,
            )
            l_itm = itm_triplet_loss(sim_matrix, self.tcfg.itm_epsilon, self.tcfg.itm_mu)
            total_loss = total_loss + self.tcfg.lambda_itm_max * l_itm
            loss_dict["itm"] = l_itm.item()

        loss_dict["total"] = total_loss.item()
        return total_loss, loss_dict

    @torch.no_grad()
    def predict_mlc(self, images: torch.Tensor) -> torch.Tensor:
        regional_features, cls_global = self.encoder(images)
        logits = self.mlc_head(cls_global, regional_features)
        return torch.sigmoid(logits)

    @torch.no_grad()
    def get_disease_attention(
        self,
        images: torch.Tensor,
        threshold: float = 0.35,
        no_finding_idx: int | None = 13,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Trích bản đồ không gian vùng bệnh từ Disease-Query MLC Head (nếu bật v2)."""
        regional_features, cls_global = self.encoder(images)
        if self.mlc_head_type != "disease_query":
            probs = torch.sigmoid(self.mlc_head(cls_global, regional_features))
            return None, probs
        return self.mlc_head.get_disease_heatmap(
            cls_global,
            regional_features,
            num_patches=self.encoder.num_patches,
            grid_size=self.encoder.grid_size,
            threshold=threshold,
            no_finding_idx=no_finding_idx,
        )

    @torch.no_grad()
    def get_cross_attention(
        self,
        images: torch.Tensor,
        token_ids: torch.Tensor,
    ) -> list[torch.Tensor]:
        """Extract Decoder Cross-Attention layers (with optional MLC disease prompts)."""
        regional_features, cls_global = self.encoder(images)
        mlc_probs = (
            torch.sigmoid(self.mlc_head(cls_global, regional_features))
            if self.use_mlc_conditioning
            else None
        )
        max_seq = self.decoder.pos_embed.size(1)
        tgt_ids = token_ids[:, :max_seq]
        _, _, cross_attns = self.decoder(
            tgt_ids,
            regional_features,
            mlc_probs=mlc_probs,
            return_cross_attn=True,
        )
        return cross_attns

    @torch.no_grad()
    def get_attention_heatmap(
        self,
        images: torch.Tensor,
        img_size: int = 448,
        cross_attention: torch.Tensor = None,
        disease_attention: torch.Tensor = None,
        return_patch_grid: bool = False,
    ):
        return self.encoder.get_attention_heatmap(
            images,
            img_size=img_size,
            cross_attention=cross_attention,
            disease_attention=disease_attention,
            return_patch_grid=return_patch_grid,
        )

    @torch.no_grad()
    def generate(
        self,
        images: torch.Tensor,
        bos_idx: int,
        eos_idx: int,
        max_len: int = None,
        beam_size: int = 1,
        repetition_penalty: float = 1.2,
        visual_guidance: float = 0.8,
        temperature: float = 1.0,
        no_repeat_ngram_size: int = 0,
        length_penalty: float = 0.35,
        no_penalty_ids: tuple[int, ...] = (),
        return_all_beams: bool = False,
    ) -> torch.Tensor:
        device = images.device
        regional_features, cls_global = self.encoder(images)
        mlc_probs = (
            torch.sigmoid(self.mlc_head(cls_global, regional_features))
            if self.use_mlc_conditioning
            else None
        )
        max_len = max_len or self.mcfg.max_seq_len
        B = images.size(0)
        protected_ids = {bos_idx, eos_idx, self.mcfg.pad_idx} | {int(i) for i in no_penalty_ids}

        if visual_guidance > 0.0:
            null_images = torch.zeros_like(images)
            null_features, null_cls = self.encoder(null_images)
            null_mlc_probs = (
                torch.sigmoid(self.mlc_head(null_cls, null_features))
                if self.use_mlc_conditioning
                else None
            )
        else:
            null_features = None
            null_mlc_probs = None

        def get_adjusted_logits(ys_seq, reg_feat, vis_mlc, null_feat, null_mlc):
            logits_vis, _ = self.decoder(ys_seq, reg_feat, mlc_probs=vis_mlc)
            next_l = logits_vis[:, -1, :].clone()

            if visual_guidance > 0.0 and null_feat is not None:
                logits_null, _ = self.decoder(ys_seq, null_feat, mlc_probs=null_mlc)
                next_l_null = logits_null[:, -1, :].clone()
                diff = next_l - next_l_null
                # Không để visual_guidance phạt ngược <eos> và dấu câu (tránh kéo dài câu chạm trần max_len)
                for pid in protected_ids:
                    if 0 <= pid < diff.size(-1):
                        diff[:, pid] = 0.0
                next_l = next_l + visual_guidance * diff

            if temperature != 1.0 and temperature > 0:
                next_l = next_l / temperature

            return next_l

        if beam_size <= 1:
            ys = torch.full((B, 1), bos_idx, dtype=torch.long, device=device)
            finished = torch.zeros(B, dtype=torch.bool, device=device)

            for _ in range(max_len - 1):
                next_logits = get_adjusted_logits(
                    ys, regional_features, mlc_probs, null_features, null_mlc_probs
                )

                if repetition_penalty != 1.0:
                    for b in range(B):
                        unique_tokens = torch.unique(ys[b])
                        for token_id in unique_tokens:
                            if int(token_id.item()) in protected_ids:
                                continue
                            val = next_logits[b, token_id]
                            next_logits[b, token_id] = val / repetition_penalty if val > 0 else val * repetition_penalty

                if no_repeat_ngram_size > 1:
                    for b in range(B):
                        tokens_list = ys[b].tolist()
                        n = no_repeat_ngram_size
                        if len(tokens_list) >= n - 1:
                            cur_prefix = tuple(tokens_list[-(n - 1):])
                            for i in range(len(tokens_list) - n + 1):
                                if tuple(tokens_list[i : i + n - 1]) == cur_prefix:
                                    banned_tok = tokens_list[i + n - 1]
                                    if banned_tok not in (bos_idx, eos_idx, self.mcfg.pad_idx):
                                        next_logits[b, banned_tok] = -1e9

                next_token = next_logits.argmax(dim=-1, keepdim=True)
                next_token = torch.where(finished.unsqueeze(1), torch.full_like(next_token, eos_idx), next_token)
                ys = torch.cat([ys, next_token], dim=1)
                finished = finished | (next_token.squeeze(1) == eos_idx)
                if finished.all():
                    break
            return ys

        all_best_seqs = []
        for b in range(B):
            reg_b = regional_features[b:b+1]
            mlc_b = mlc_probs[b:b+1] if mlc_probs is not None else None
            null_b = null_features[b:b+1] if null_features is not None else None
            null_mlc_b = null_mlc_probs[b:b+1] if null_mlc_probs is not None else None
            beams = [(torch.tensor([[bos_idx]], dtype=torch.long, device=device), 0.0, False)]

            for _ in range(max_len - 1):
                if all(done for _, _, done in beams):
                    break

                candidates = []
                for seq, score, done in beams:
                    if done:
                        candidates.append((seq, score, True))
                        continue

                    next_logits = get_adjusted_logits(seq, reg_b, mlc_b, null_b, null_mlc_b)
                    l_step = next_logits[0].clone()

                    if repetition_penalty != 1.0:
                        unique_tokens = torch.unique(seq[0])
                        for token_id in unique_tokens:
                            if int(token_id.item()) in protected_ids:
                                continue
                            val = l_step[token_id]
                            l_step[token_id] = val / repetition_penalty if val > 0 else val * repetition_penalty

                    if no_repeat_ngram_size > 1:
                        tokens_list = seq[0].tolist()
                        n = no_repeat_ngram_size
                        if len(tokens_list) >= n - 1:
                            cur_prefix = tuple(tokens_list[-(n - 1):])
                            for i in range(len(tokens_list) - n + 1):
                                if tuple(tokens_list[i : i + n - 1]) == cur_prefix:
                                    banned_tok = tokens_list[i + n - 1]
                                    if banned_tok not in (bos_idx, eos_idx, self.mcfg.pad_idx):
                                        l_step[banned_tok] = -1e9

                    log_probs = torch.log_softmax(l_step, dim=-1)
                    topk_log_probs, topk_indices = torch.topk(log_probs, beam_size)

                    for k in range(beam_size):
                        token = topk_indices[k].unsqueeze(0).unsqueeze(0)
                        new_seq = torch.cat([seq, token], dim=1)
                        new_score = score + topk_log_probs[k].item()
                        is_done = (token.item() == eos_idx)
                        candidates.append((new_seq, new_score, is_done))

                candidates.sort(key=lambda x: x[1] / max(1.0, float(x[0].size(1)) ** length_penalty), reverse=True)
                beams = candidates[:beam_size]

            if return_all_beams and B == 1:
                return [
                    (seq, score / max(1.0, float(seq.size(1)) ** length_penalty))
                    for seq, score, _ in beams
                ]
            all_best_seqs.append(beams[0][0])

        max_out_len = max(s.size(1) for s in all_best_seqs)
        padded_batch = torch.full((B, max_out_len), eos_idx, dtype=torch.long, device=device)
        for b, s in enumerate(all_best_seqs):
            padded_batch[b, :s.size(1)] = s[0]
        return padded_batch
