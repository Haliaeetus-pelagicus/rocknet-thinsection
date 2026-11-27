"""Tile dataset: lithology, mineral labels, content vectors, and weak masks."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF

from .annotate_minerals import mask_file, parse_contents

ROOT = Path(__file__).resolve().parents[1]


def build_transforms(image_size: int = 256, train: bool = True):
    """仅图像、无掩膜时的变换（推理用）。"""
    if train:
        return transforms.Compose(
            [
                transforms.Resize((image_size + 32, image_size + 32)),
                transforms.RandomCrop(image_size),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


class JointTransform:
    def __init__(self, image_size: int = 256, train: bool = True):
        self.size = image_size
        self.train = train
        self.normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        self.jitter = transforms.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.12, hue=0.02)
        self.erase = transforms.RandomErasing(p=0.22, scale=(0.02, 0.12), ratio=(0.3, 3.3), value=0)

    def __call__(self, img: Image.Image, mask: Image.Image | None):
        if self.train:
            pad = max(32, self.size // 8)
            img = TF.resize(img, [self.size + pad, self.size + pad])
            if mask is not None:
                mask = TF.resize(mask, [self.size + pad, self.size + pad], interpolation=TF.InterpolationMode.NEAREST)
            i, j, h, w = transforms.RandomCrop.get_params(img, (self.size, self.size))
            img = TF.crop(img, i, j, h, w)
            if mask is not None:
                mask = TF.crop(mask, i, j, h, w)
            if random.random() < 0.5:
                img = TF.hflip(img)
                if mask is not None:
                    mask = TF.hflip(mask)
            if random.random() < 0.5:
                img = TF.vflip(img)
                if mask is not None:
                    mask = TF.vflip(mask)
            k = random.randint(0, 3)
            if k:
                img = TF.rotate(img, 90 * k)
                if mask is not None:
                    mask = TF.rotate(mask, 90 * k)
            if random.random() < 0.35:
                angle = random.uniform(-12, 12)
                img = TF.rotate(img, angle)
                if mask is not None:
                    mask = TF.rotate(mask, angle, interpolation=TF.InterpolationMode.NEAREST)
            img = self.jitter(img)
        else:
            img = TF.resize(img, [self.size, self.size])
            if mask is not None:
                mask = TF.resize(mask, [self.size, self.size], interpolation=TF.InterpolationMode.NEAREST)
        x = self.normalize(TF.to_tensor(img))
        if self.train:
            x = self.erase(x)
        if mask is None:
            m = torch.zeros(self.size, self.size, dtype=torch.long)
            has_mask = False
        else:
            m = torch.from_numpy(np.array(mask, dtype=np.int64))
            has_mask = True
        return x, m, has_mask


class ThinSectionDataset(Dataset):
    def __init__(self, split: str, image_size: int = 256, index_path: Path | None = None):
        self.root = ROOT
        index = pd.read_csv(index_path or (ROOT / "outputs" / "dataset_index.csv"))
        self.df = index[index["split"] == split].reset_index(drop=True)
        if self.df.empty:
            raise ValueError(f"split={split} 没有样本")
        with open(ROOT / "outputs" / "label_maps.json", encoding="utf-8") as f:
            maps = json.load(f)
        self.lithology_classes = maps["lithology_classes"]
        self.group_classes = maps["group_classes"]
        self.mineral_classes = maps["mineral_classes"]
        self.mineral_to_idx = maps["mineral_to_idx"]
        self.n_minerals = len(self.mineral_classes)
        self.tfm = JointTransform(image_size, train=(split == "train"))
        self.infer_tfm = build_transforms(image_size, train=False)

    def __len__(self) -> int:
        return len(self.df)

    def _mineral_vec(self, raw: str) -> torch.Tensor:
        vec = torch.zeros(self.n_minerals, dtype=torch.float32)
        if pd.isna(raw) or not str(raw).strip():
            return vec
        for name in str(raw).split("|"):
            idx = self.mineral_to_idx.get(name)
            if idx is not None:
                vec[idx] = 1.0
        return vec

    def _content_vec(self, raw) -> torch.Tensor:
        vec = torch.zeros(self.n_minerals + 1, dtype=torch.float32)
        contents = parse_contents(raw)
        for name, frac in contents.items():
            idx = self.mineral_to_idx.get(name)
            if idx is not None:
                vec[idx + 1] = float(frac)
        rest = 1.0 - float(vec[1:].sum())
        vec[0] = max(rest, 0.0)
        s = float(vec.sum())
        if s > 0:
            vec = vec / s
        else:
            vec[0] = 1.0
        return vec

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        path = self.root / row["path"]
        img = Image.open(path).convert("RGB")
        mp = mask_file(row["path"])
        mask_img = Image.open(mp).convert("L") if mp.exists() else None
        x, mask, has_mask = self.tfm(img, mask_img)
        return {
            "image": x,
            "mask": mask,
            "has_mask": torch.tensor(has_mask, dtype=torch.bool),
            "lithology": torch.tensor(int(row["lithology_id"]), dtype=torch.long),
            "group": torch.tensor(int(row["group_id"]), dtype=torch.long),
            "minerals": self._mineral_vec(row["minerals"]),
            "contents": self._content_vec(row.get("mineral_contents")),
            "path": row["path"],
        }
