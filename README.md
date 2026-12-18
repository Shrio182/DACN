# 🩻 Multicriteria Transformer — Sinh báo cáo X-quang Y tế Tự động

Tái hiện (reimplementation) bài báo khoa học: **"Automated Radiographic Report Generation Purely on Transformer: A Multicriteria Supervised Approach"** — *Zhanyu Wang et al., IEEE Transactions on Medical Imaging (TMI), 2022.*

Dự án triển khai kiến trúc **Pure Transformer** (không sử dụng mạng CNN trích xuất đặc trưng) nhằm tự động sinh báo cáo y khoa hoàn chỉnh (`FINDINGS` + `IMPRESSION`) từ cặp ảnh X-quang lồng ngực (**Frontal + Lateral = 392 patches**) kết hợp giám sát đa tiêu chí (**RG + MLC + ITM**) và giao diện đối chiếu lâm sàng (`demo.py`).

---

## 📐 Kiến trúc Chuẩn Bài Báo (`--arch paper`)

```
Cặp ảnh X-quang (Frontal PA/AP + Lateral, 448×448)
                  │
                  ▼
  ┌───────────────────────────────┐
  │   Vision Transformer (ViT)    │   3 tầng Pre-LN Encoder (shared weights)
  │    Patch 32×32, d_model=512   │   196 patches/ảnh × 2 = 392 Regional Tokens + 1 [CLS]
  └───────────────┬───────────────┘
                  │
        ┌─────────┼─────────────────┐
        │         │                 │
        ▼         ▼                 ▼
  ┌──────────┐ ┌──────────┐ ┌───────────────┐
  │ MLC Head │ │ ITM Head │ │ Text Decoder  │  3 tầng Pre-LN Decoder
  │ ([CLS] + │ │ (Cosine  │ │ (Causal       │  + Memory-Driven LayerNorm
  │   BCE)   │ │ Triplet) │ │  Rel. Memory) │  (MLN cập nhật theo t)
  └──────────┘ └──────────┘ └───────┬───────┘
                                    │
                                    ▼
                          Báo cáo Y khoa Tự động
```

### Thông số chuẩn bài báo (`ModelConfig.paper` & `TrainConfig`):
1. **Đầu vào 2 góc chụp (`use_paired_views=True`)**: Kích thước `448×448`, `patch_size=32` → `196 × 2 = 392` patch tokens (tự động sắp xếp `PA → AP → Lateral`; nếu chỉ có 1 ảnh thẳng duy nhất thì nhân đôi `[frontal, frontal]`, tuyệt đối không lấy ca chỉ có ảnh nghiêng).
2. **ViT Encoder**: `d_model=512`, `nhead=8`, `num_encoder_layers=3`, `use_pre_ln=True` (Công thức 3), `encoder_backbone="vit"` thuần từ đầu.
3. **Memory-Augmented Decoder**: `num_decoder_layers=3`, `use_pre_ln=True` (Công thức 5), `use_relational_memory=True` (`CausalRelationalMemory` cập nhật động theo từng bước thời gian), `max_seq_len=60`, trung bình đầu ra 3 tầng Decoder.
4. **3 Hàm mất mát (`model/losses.py`)**:
   - **Term-Weighted RG Loss ($\mathcal{L}_{RG}^{tw}$, Công thức 8)**: Cross-Entropy nhân trọng số IDF, chuẩn hóa theo mẫu số $\sum_i tw_i = (\text{weights} \cdot \text{mask}).\text{sum}()$.
   - **MLC Loss ($\mathcal{L}_{MLC}$, Công thức 11)**: Binary Cross-Entropy trên token `[CLS]` (65 nhãn MeSH cho `archive`, 14 nhãn CheXpert cho `timphoi` và `mimic`).
   - **Temporal-Weighted ITM Loss ($\mathcal{L}_{ITM}$, Công thức 9–10)**: $\lambda_i = (N_r - i + 1)^{-\alpha}$ ($\alpha = 0.5$), Triplet Margin $\epsilon = 0.05$, $\mu = 0.025$.
   - **Tổng hợp (Công thức 12)**: $\mathcal{L}_{all} = 1\cdot\mathcal{L}_{RG}^{tw} + 2\cdot\mathcal{L}_{MLC} + 5\cdot\mathcal{L}_{ITM}$.
5. **Tối ưu**: `lr_encoder=5e-5`, `lr_rest=1e-4`, `batch_size=16`, `epochs=30`, `grad_clip=1.0`.

*(Lưu ý: Dự án vẫn giữ chế độ `--arch v1` để nạp tương thích ngược các checkpoint cũ và `--arch v2` cho cấu hình mở rộng `patch_size=16`, `Disease-Query`, `ASL`, `Region-Token ITM`, `MLC Conditioning`.)*

---

## 📊 Ghi nhận Kết quả & Lịch sử Huấn luyện trên Kaggle

### 1. So sánh công bằng trên Kaggle GPU T4 (`artifacts/fair_benchmark_archive/fair_benchmark_archive.csv`, IU-Xray Archive 2.351 / 293 / 293):
| Mô hình | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-L | CIDEr | METEOR | Tham số | Tốc độ/Epoch (T4) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **M2Transformer** (ResNet101) | 0.1703 | 0.0985 | 0.0653 | 0.0475 | 0.2647 | 0.3655 | 0.1020 | 73.81M | 167.0s |
| **R2Gen** (ResNet101) | 0.1711 | 0.0990 | 0.0657 | 0.0477 | 0.2649 | 0.3655 | 0.1023 | 66.43M | 285.7s |
| **Pure Transformer** (bài báo) | **0.2232** | **0.1345** | **0.0915** | **0.0673** | **0.2762** | **0.4137** | **0.1154** | **25.69M** | **129.8s** |

### 2. Các checkpoint hiện có trong `artifacts/`:
- **IU-Xray Archive (`artifacts/archive/best_archive.pt`)**:
  - Tập Test (293 mẫu, 65 nhãn MeSH): `BLEU-1=0.3110`, `BLEU-2=0.1856`, `BLEU-3=0.1227`, `BLEU-4=0.0831`, `ROUGE-L=0.2998`, `CIDEr=0.3273`, `METEOR=0.1365` (Val CIDEr đỉnh ở epoch 13: `0.4304`).
- **IU-Xray TimPhoi (`artifacts/timphoi/best_timphoi.pt` — `--arch paper`, best epoch 9)**:
  - Tập Test (523 mẫu, 14 nhãn CheXpert sạch): `BLEU-1=0.2241`, `BLEU-2=0.1283`, `BLEU-3=0.0801`, `BLEU-4=0.0530`, `ROUGE-L=0.1986`, `CIDEr=0.0908` | `MLC Micro-F1=0.3803`, `mAUC=0.5338` (`Cardiomegaly AUC=0.7002`) | `CE Micro-F1=0.2767`.
- **MIMIC-CXR (`artifacts/mimic/best_mimic.pt` — `--arch paper`, full dataset, best epoch 13)**:
  - Tập Test (4.114 mẫu, 14 nhãn CheXpert): `BLEU-1=0.1893`, `BLEU-2=0.1023`, `BLEU-3=0.0655`, `BLEU-4=0.0455`, `ROUGE-L=0.1563`, `CIDEr=0.0859` | `MLC Macro-F1=0.3694`, `Micro-F1=0.5529`, `mAUC=0.6976` (`Cardiomegaly AUC=0.8306`, `Support Devices AUC=0.8229`, `Atelectasis AUC=0.8070`) | `CE Macro-F1=0.1724`, `Micro-F1=0.2477` *(tăng gần 3x so với bản cũ `0.0588`)*.
- **Tham chiếu bài báo gốc IEEE TMI 2022 (IU-Xray)**:
  - `BLEU-1=0.496`, `BLEU-2=0.327`, `BLEU-3=0.238`, `BLEU-4=0.178`, `ROUGE-L=0.381`, `CIDEr=0.445`.

---

## 🗂 Cấu trúc Thư mục Dự án

```
DACN/
├── artifacts/                      # Trọng số & log các mô hình (archive, timphoi, mimic)
├── data/
│   ├── ground_truth/               # Dữ liệu gốc để đối chiếu báo cáo bác sĩ trong demo.py
│   ├── preprocess_iu_xray.py       # Tiền xử lý IU-Xray CSV (65 nhãn MeSH, ưu tiên PA → AP → Lateral)
│   ├── prepare_kaggle_unified.py   # Tiền xử lý chuẩn hóa TimPhoi & MIMIC-CXR (chống rò rỉ subject_id, --no_resample)
│   ├── iu_xray_dataset.py          # PyTorch Dataset luôn trả cặp 2 ảnh (2, 1, 448, 448)
│   ├── tokenizer.py                # SimpleTokenizer (hỗ trợ keep_punct=True)
│   ├── mesh_labeler.py             # 65 nhãn MeSH root tags
│   └── chexpert_labeler.py         # 14 nhãn CheXpert chuẩn
├── model/
│   ├── vit_encoder.py              # ViT Encoder (Pre-LN/Post-LN) + trích xuất Attention Heatmap
│   ├── decoder.py                  # Memory-Augmented Decoder (Pre-LN/Post-LN, trung bình 3 tầng)
│   ├── memory_layernorm.py         # Memory-Driven LayerNorm & CausalRelationalMemory
│   ├── heads.py                    # MLCHead & Temporal-Weighted ITMHead
│   ├── losses.py                   # L_RG (Công thức 8), L_MLC (BCE/ASL), L_ITM (Triplet)
│   └── full_model.py               # MulticriteriaTransformer + beam search / visual guidance
├── config.py                       # ModelConfig (paper / v1 / v2_unified) & TrainConfig
├── train.py                        # Huấn luyện --arch paper + --dataset_tag (archive/timphoi/mimic)
├── eval_unified.py                 # Đánh giá BLEU-1..4, ROUGE-L, CIDEr, MLC-F1/AUC, Clinical Efficacy
├── clinical_utils.py               # Chuẩn hóa & tách báo cáo FINDINGS / IMPRESSION
├── demo.py                         # Giao diện Streamlit đối chiếu Báo cáo Bác sĩ vs AI + Attention Heatmap
└── requirements.txt
```

---

## 🚀 Hướng dẫn Chạy Demo & Huấn luyện trên Kaggle

### 1. Chạy ứng dụng Demo tại máy cục bộ
```bash
pip install -r requirements.txt
python -m streamlit run demo.py
```
Giao diện `demo.py` hiển thị song song:
- **Cột trái**: Tải phim Thẳng (`Frontal`) + tùy chọn phim Nghiêng (`Lateral`) và **Bản đồ nhiệt chú ý (`Attention Heatmap`)** giải thích bệnh lý theo **ViT Patch Grad-CAM + Chefer Attention Rollout** từ nhánh MLC (giữ sạch phim không báo đỏ giả trên ca bình thường, hỗ trợ phóng to toàn màn hình).
- **Cột phải**: **Khung 1 — Báo cáo gốc của Bác sĩ (`Ground Truth`)** tự động tra cứu từ `data/ground_truth/` đối chiếu trực tiếp với **Khung 2 — Báo cáo do Mô hình AI sinh ra (`FINDINGS` / `IMPRESSION`)** kết hợp **N-Best MLC Beam Reranking** và đồng bộ kết luận từ nhánh MLC.

### 2. Huấn luyện chuẩn bài báo (`--arch paper`) tách riêng 3 bộ dữ liệu trên Kaggle hoặc GPU cục bộ

```bash
# A. Bộ IU-Xray Archive (65 nhãn MeSH)
python data/preprocess_iu_xray.py --data_dir ./iu_archive_raw --max_len 60 --min_freq 1 --mesh_min_freq 10
python train.py --data_dir ./iu_archive_raw --output_dir ./out_archive --arch paper --dataset_tag archive --epochs 30 --batch_size 16 --amp --patience 6
python eval_unified.py --data_dir ./iu_archive_raw --ckpt ./out_archive/checkpoints/best_archive.pt --vocab ./out_archive/checkpoints/vocab_archive.json --split test --beam_size 3

# B. Bộ IU-Xray TimPhoi (14 nhãn CheXpert)
python data/prepare_kaggle_unified.py --iu_dir ./iu_timphoi_raw --out_dir ./prep_timphoi --arch paper --no_resample --max_len 60 --min_freq 3
python train.py --data_dir ./prep_timphoi --output_dir ./out_timphoi --arch paper --dataset_tag timphoi --epochs 30 --batch_size 16 --amp --patience 6
python eval_unified.py --data_dir ./prep_timphoi --ckpt ./out_timphoi/checkpoints/best_timphoi.pt --vocab ./out_timphoi/checkpoints/vocab_timphoi.json --split test --beam_size 3

# C. Bộ MIMIC-CXR (14 nhãn CheXpert, giữ phân phối tự nhiên --no_resample)
python data/prepare_kaggle_unified.py --mimic_dir ./data/ground_truth/mimic --mimic_img_root /kaggle/input/mimic-cxr-dataset/official_data_iccv_final --out_dir ./prep_mimic --arch paper --no_resample --max_mimic_train 0 --max_len 60 --min_freq 5
python train.py --data_dir ./prep_mimic --output_dir ./out_mimic --arch paper --dataset_tag mimic --epochs 30 --batch_size 16 --amp --patience 6 --max_val_batches 100 --no_weighted_sampler
python eval_unified.py --data_dir ./prep_mimic --ckpt ./out_mimic/checkpoints/best_mimic.pt --vocab ./out_mimic/checkpoints/vocab_mimic.json --split test --beam_size 3
```

---

## 📖 Trích dẫn Bài báo Gốc (Citation)

```bibtex
@article{wang2022automated,
  title={Automated Radiographic Report Generation Purely on Transformer: A Multicriteria Supervised Approach},
  author={Wang, Zhanyu and Liu, Lingqiao and Wang, Lei and Li, Xiu and Zhou, Luping},
  journal={IEEE Transactions on Medical Imaging},
  volume={41},
  number={10},
  pages={2803--2814},
  year={2022},
  publisher={IEEE}
}
```
