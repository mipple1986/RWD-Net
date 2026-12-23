"""
Dataset: load retinal patches by dataset and split.
[v28] 增强数据增强（DGSSA 风格 + CoarseDropout）。
"""
import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations as A

PATCH_SIZE = 512


def get_train_transforms():
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        A.Rotate(limit=25, p=0.6, border_mode=cv2.BORDER_CONSTANT),
        # DGSSA 风格增强（加强）
        A.RandomBrightnessContrast(brightness_limit=0.5, contrast_limit=0.5, p=0.8),
        A.RandomGamma(gamma_limit=(50, 150), p=0.6),
        A.HueSaturationValue(hue_shift_limit=25, sat_shift_limit=35,
                             val_shift_limit=25, p=0.8),
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 9), p=1.0),
            A.Sharpen(alpha=(0.3, 0.7), p=1.0),
        ], p=0.6),
        A.GaussNoise(var_limit=(10.0, 40.0), p=0.2),
        # 新增：CoarseDropout 模拟遮挡
        A.CoarseDropout(max_holes=8, max_height=32, max_width=32, p=0.3),
    ])


def get_val_transforms():
    return None


class RetinalPatchDataset(Dataset):
    def __init__(self, processed_root, dataset_names, split="train",
                 transform=None, dataset_id_map=None):
        self.samples = []
        self.transform = transform
        self.dataset_id_map = dataset_id_map or {
            name: i for i, name in enumerate(dataset_names)}
        for ds_name in dataset_names:
            base = os.path.join(processed_root, ds_name, split)
            img_dir = os.path.join(base, "images")
            mask_dir = os.path.join(base, "masks")
            fov_dir = os.path.join(base, "fov")
            if not os.path.isdir(img_dir):
                continue
            for f in sorted(os.listdir(img_dir)):
                if not f.endswith(".png"):
                    continue
                mask_path = os.path.join(mask_dir, f)
                if not os.path.exists(mask_path):
                    continue
                fov_path = os.path.join(fov_dir, f)
                if not os.path.exists(fov_path):
                    fov_path = None
                self.samples.append({
                    "img": os.path.join(img_dir, f),
                    "mask": mask_path,
                    "fov": fov_path,
                    "dataset": ds_name,
                    "dataset_id": self.dataset_id_map[ds_name]})
        print(f"[split={split}] loaded {len(self.samples)} patches "
              f"({', '.join(dataset_names)})")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        img = cv2.imread(s["img"])
        mask = cv2.imread(s["mask"], cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            img = np.zeros((PATCH_SIZE, PATCH_SIZE, 3), dtype=np.uint8)
            mask = np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
        if img.shape[0] != PATCH_SIZE or img.shape[1] != PATCH_SIZE:
            img = cv2.resize(img, (PATCH_SIZE, PATCH_SIZE),
                             interpolation=cv2.INTER_LINEAR)
        if mask.shape[0] != PATCH_SIZE or mask.shape[1] != PATCH_SIZE:
            mask = cv2.resize(mask, (PATCH_SIZE, PATCH_SIZE),
                              interpolation=cv2.INTER_NEAREST)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mask = (mask > 127).astype(np.uint8)
        if s["fov"] is not None:
            fov = cv2.imread(s["fov"], cv2.IMREAD_GRAYSCALE)
            if fov is None:
                fov = np.full((PATCH_SIZE, PATCH_SIZE), 255, dtype=np.uint8)
            elif fov.shape[0] != PATCH_SIZE or fov.shape[1] != PATCH_SIZE:
                fov = cv2.resize(fov, (PATCH_SIZE, PATCH_SIZE),
                                 interpolation=cv2.INTER_NEAREST)
            fov = (fov > 127).astype(np.uint8)
        else:
            fov = np.ones((PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)
        if self.transform is not None:
            aug = self.transform(image=img, mask=mask)
            img = aug["image"]
            mask = aug["mask"]
            if img.shape[0] != PATCH_SIZE or img.shape[1] != PATCH_SIZE:
                img = cv2.resize(img, (PATCH_SIZE, PATCH_SIZE),
                                 interpolation=cv2.INTER_LINEAR)
            if mask.shape[0] != PATCH_SIZE or mask.shape[1] != PATCH_SIZE:
                mask = cv2.resize(mask, (PATCH_SIZE, PATCH_SIZE),
                                  interpolation=cv2.INTER_NEAREST)
        img_t = torch.tensor(np.ascontiguousarray(img.transpose(2, 0, 1)),
                             dtype=torch.float32) / 255.0
        mask_t = torch.tensor(np.ascontiguousarray(mask),
                              dtype=torch.float32).unsqueeze(0)
        fov_t = torch.tensor(np.ascontiguousarray(fov),
                             dtype=torch.float32).unsqueeze(0)
        return {
            "image": img_t,
            "mask": mask_t,
            "fov": fov_t,
            "dataset_id": int(s["dataset_id"]),
            "dataset_name": s["dataset"]}