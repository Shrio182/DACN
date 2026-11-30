# iu_xray_dataset.py
# Lớp Dataset nạp dữ liệu X-quang (IU-Xray, MIMIC-CXR hoặc tập hợp nhất Unified) cho PyTorch DataLoader.
# Hỗ trợ:
# - Nạp 2 góc chụp (Frontal + Lateral) kích thước 448x448.
# - Đường dẫn tương đối (image_root/path) hoặc tuyệt đối trên Kaggle (/kaggle/input/...).
# - Data Augmentation an toàn cho X-quang (xoay nhẹ ±5 độ, dịch chuyển, chỉnh sáng/tương phản; không lật ngang).

import os
import json
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms


class IUXrayDataset(Dataset):
    def __init__(
        self,
        processed_json: str,
        image_root: str = "",
        max_len: int = 60,
        img_size: int = 448,
        augment: bool = False,
    ):
        with open(processed_json, "r", encoding="utf-8") as f:
            self.items = json.load(f)
        self.image_root = image_root
        self.max_len = max_len
        self.augment = augment

        tf_list = [transforms.Grayscale(num_output_channels=1), transforms.Resize((img_size, img_size))]
        if augment:
            tf_list.extend([
                transforms.RandomAffine(degrees=5.0, translate=(0.03, 0.03), scale=(0.96, 1.04)),
                transforms.ColorJitter(brightness=0.10, contrast=0.10),
            ])
        tf_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])
        self.transform = transforms.Compose(tf_list)

    def __len__(self):
        return len(self.items)

    def _resolve_path(self, path: str) -> str:
        if os.path.isabs(path) or not self.image_root:
            return path
        if os.path.exists(path):
            return path
        return os.path.join(self.image_root, path)

    def _load_image(self, path: str) -> torch.Tensor:
        full = self._resolve_path(path)
        with Image.open(full) as im:
            img = im.convert("L")
            return self.transform(img)

    def __getitem__(self, idx):
        d = self.items[idx]
        paths = list(d["image_path"][:2])
        if len(paths) == 1:
            paths = [paths[0], paths[0]]
        images = torch.stack([self._load_image(p) for p in paths], dim=0)

        ids = d["report_ids"][: self.max_len]
        ids = ids + [0] * (self.max_len - len(ids))

        mlc = torch.tensor(d["mlc_labels"], dtype=torch.float)
        return images, torch.tensor(ids, dtype=torch.long), mlc
