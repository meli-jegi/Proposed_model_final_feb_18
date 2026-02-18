import os
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T


class CMMD_ROI_Dataset(Dataset):

    def __init__(self, root, split="train", img_size=256, task=None):
        self.split = split
        self.root = os.path.join(root, split)

        if not os.path.isdir(self.root):
            raise RuntimeError(f"Split folder not found: {self.root}")

        # ---------------- AUTO DETECT TASK ----------------
        available_folders = sorted([
            d for d in os.listdir(self.root)
            if os.path.isdir(os.path.join(self.root, d))
        ])

        if task is None:
            if set(available_folders) == {"Benign", "Malignant"}:
                task = "benign_malignant"
            elif set(available_folders) == {"Normal", "Abnormal"}:
                task = "normal_abnormal"
            else:
                raise RuntimeError(
                    f"Cannot infer task from folders: {available_folders}"
                )

        self.task = task

        # ---------------- CLASSES ----------------
        if task == "benign_malignant":
            self.classes = ["Benign", "Malignant"]
        elif task == "normal_abnormal":
            self.classes = ["Normal", "Abnormal"]
        else:
            raise ValueError(f"Unknown task: {task}")

        self.label_map = {cls: idx for idx, cls in enumerate(self.classes)}



        self.files = []

        for cls in self.classes:
            cls_dir = os.path.join(self.root, cls)

            if not os.path.isdir(cls_dir):
                raise RuntimeError(
                    f"Expected class folder '{cls}' not found in {self.root}"
                )

            for root_dir, _, files in os.walk(cls_dir):
                for f in files:
                    if f.lower().endswith((".png", ".jpg", ".jpeg", ".tif")):
                        self.files.append(os.path.join(root_dir, f))

        # ==================================================

        if len(self.files) == 0:
            raise RuntimeError(f"No images found in {self.root}")

        print(
            f"[INFO] Loaded {len(self.files)} images | "
            f"task={self.task} | split={self.split} | classes={self.classes}",
            flush=True
        )

        # ---------------- TRANSFORMS ----------------
        self.base_transform = T.Compose([
            T.Grayscale(),
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.5], std=[0.5]),
        ])

        self.train_aug = T.Compose([
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(degrees=5),
            T.ColorJitter(brightness=0.10, contrast=0.10),
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fpath = self.files[idx]
        img = Image.open(fpath).convert("L")

        label_name = os.path.basename(os.path.dirname(fpath))

        # handle nested patient folders
        if label_name not in self.label_map:
            # parent folder might be patient id → go one level up
            label_name = os.path.basename(os.path.dirname(os.path.dirname(fpath)))

        y = self.label_map[label_name]

        if self.split == "train":
            img = self.train_aug(img)

        x = self.base_transform(img)

        return x, torch.tensor(y, dtype=torch.long), fpath
