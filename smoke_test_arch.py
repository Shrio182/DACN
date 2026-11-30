"""
Local verification test for upgraded Transformer architecture and backward compatibility:
1. Upgraded mode: patch_size=16 (28x28=784 patches) + use_mlc_conditioning=True
   - forward() loss + backward() gradient check
   - generate() + get_cross_attention() + get_attention_heatmap()
   - Pretrained backbone fallback safety when offline / package absent
2. Backward-compatible mode: patch_size=32 (14x14=196 patches) + use_mlc_conditioning=False
   - Verify strict checkpoint compatibility on best_archive.pt, best_timphoi.pt, best_mimic.pt
   - Run all 6 paired cases from TAILIEU/ and evaluate updated select_best_report + Heatmap
"""

import csv
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

from config import ModelConfig, TrainConfig
from model.full_model import MulticriteriaTransformer
from clinical_utils import format_clinical_report, split_clinical_report
import demo


def test_upgraded_architecture():
    print("=== [1] TEST UPGRADED ARCHITECTURE (patch_size=16, use_mlc_conditioning=True) ===")
    mcfg = ModelConfig(
        img_size=448,
        patch_size=16,
        vocab_size=120,
        pad_idx=0,
        num_mlc_labels=14,
        use_mlc_conditioning=True,
        num_disease_prompts=4,
    )
    tcfg = TrainConfig()
    model = MulticriteriaTransformer(mcfg, tcfg)
    model.train()

    assert model.encoder.grid_size == (28, 28), f"Unexpected grid_size: {model.encoder.grid_size}"
    assert model.encoder.num_patches == 784, f"Unexpected num_patches: {model.encoder.num_patches}"
    assert model.decoder.mlc_proj is not None, "mlc_proj must be initialized when use_mlc_conditioning=True"

    B = 2
    images = torch.randn(B, 2, 1, 448, 448)
    report_ids = torch.randint(3, 120, (B, 16))
    report_ids[:, 0] = 1  # <bos>
    mlc_labels = torch.randint(0, 2, (B, 14)).float()
    term_weights = torch.ones(120)

    loss, loss_dict = model(images, report_ids, mlc_labels=mlc_labels, term_weight_table=term_weights)
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    loss.backward()
    mlc_grad = model.decoder.mlc_proj[0].weight.grad
    assert mlc_grad is not None and torch.isfinite(mlc_grad).all(), "Missing/non-finite gradient on mlc_proj"
    print(f"[PASS] Forward + Backward pass: loss={loss.item():.4f} dict={loss_dict}")

    model.eval()
    with torch.no_grad():
        out_ids = model.generate(images[:1], bos_idx=1, eos_idx=2, max_len=12, beam_size=2, visual_guidance=0.8)
        cross_attns = model.get_cross_attention(images[:1], out_ids)
        # Visual memory = 2 * 784 = 1568 patches + 4 disease prompt tokens = 1572
        assert cross_attns[-1].shape[-1] == 1568 + 4, f"Unexpected cross_attn memory len: {cross_attns[-1].shape}"

        cross_grid = demo._extract_decoder_cross_attention(model, images[:1], out_ids, special_ids=(1, 2, 0))
        assert cross_grid.shape == (1, 1, 28, 28), f"Unexpected cross_grid shape: {cross_grid.shape}"

        hm_up, hm_grid = model.get_attention_heatmap(
            images[:1], img_size=448, cross_attention=cross_grid, return_patch_grid=True
        )
        assert hm_up.shape == (1, 2, 448, 448) and hm_grid.shape == (1, 2, 28, 28)
    print(f"[PASS] Generate + CrossAttn(1568+4) + Heatmap(28x28 -> 448x448)")

    # Verify pretrained backbone safe fallback when open_clip/timm missing or offline
    fb_cfg = ModelConfig(
        img_size=448,
        patch_size=16,
        vocab_size=120,
        encoder_backbone="biomedclip",
        encoder_pretrained=True,
        use_mlc_conditioning=True,
    )
    fb_model = MulticriteriaTransformer(fb_cfg, tcfg)
    assert fb_model.encoder.grid_size == (28, 28), "Fallback encoder must retain 28x28 grid"
    with torch.no_grad():
        reg, cls_g = fb_model.encoder(images[:1])
        assert reg.shape == (1, 1568, fb_cfg.d_model) and cls_g.shape == (1, fb_cfg.d_model)
    print("[PASS] Pretrained backbone safe offline fallback -> pure ViTEncoder(patch_size=16)")


def test_legacy_checkpoints_and_tailieu():
    print("\n=== [2] TEST BACKWARD COMPATIBILITY (patch_size=32) & 6 CASES IN TAILIEU/ ===")
    all_entries = demo.load_all_models.__wrapped__()
    for k in ("archive", "timphoi", "mimic"):
        entry = all_entries.get(k)
        assert entry and "model" in entry, f"Failed to load checkpoint {k}: {entry}"
        m = entry["model"]
        assert m.encoder.grid_size == (14, 14) and m.encoder.num_patches == 196
        assert not m.use_mlc_conditioning
    print("[PASS] All 3 legacy checkpoints loaded with patch_size=32 (14x14=196) & use_mlc_conditioning=False")

    proj_map = {}
    with open("data/ground_truth/iu_archive/indiana_projections.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            proj_map[r["filename"].strip()] = (r["uid"].strip(), r["projection"].strip())

    cases = {}
    for p in sorted(Path("TAILIEU").glob("*.png")):
        uid, proj = proj_map.get(p.name, ("?", "?"))
        cases.setdefault(uid, {})[proj] = p
    assert len(cases) == 6, f"Expected 6 cases in TAILIEU, got {len(cases)}"

    for uid, views in cases.items():
        f_path = views.get("Frontal") or list(views.values())[0]
        l_path = views.get("Lateral")
        pil_f = Image.open(f_path).convert("RGB")
        pil_l = Image.open(l_path).convert("RGB") if l_path else None
        ft = demo.preprocess_image(pil_f)
        lt = demo.preprocess_image(pil_l) if pil_l else None

        results = {
            k: demo.run_model_inference(e, ft, lt)
            for k, e in all_entries.items()
            if "model" in e
        }
        mlc_cons = demo._compute_mlc_consensus(results, all_entries)
        mlc_peak = demo._compute_mlc_peak(results, all_entries)
        best_k, best_raw = demo.select_best_report(results, all_entries, mlc_cons, mlc_peak=mlc_peak)
        sp = split_clinical_report(format_clinical_report(best_raw))

        hm_entry = all_entries[best_k]
        hm_img = demo.create_attention_overlay(
            pil_f,
            hm_entry["model"],
            hm_entry["device"],
            ft,
            lt,
            token_ids=results[best_k][2],
            special_ids=(hm_entry["bos"], hm_entry["eos"], hm_entry["pad"]),
        )
        assert hm_img.size == pil_f.size
        scores = {
            k: round(
                demo._score_report_candidate(
                    r[0],
                    format_clinical_report(r[0]),
                    mlc_cons,
                    all_entries[k]["weight"],
                    mlc_peak=mlc_peak,
                ),
                2,
            )
            for k, r in results.items()
        }
        print(
            f"[PASS] UID {uid:>3} | scores={scores} -> selected=[{best_k}] "
            f"| FINDINGS={sp['findings'][:70]!r} | IMPRESSION={sp['impression'][:55]!r}"
        )


if __name__ == "__main__":
    test_upgraded_architecture()
    test_legacy_checkpoints_and_tailieu()
    print("\n=== ALL LOCAL ARCHITECTURE & COMPATIBILITY TESTS PASSED ===")
    sys.exit(0)
