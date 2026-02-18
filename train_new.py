import sys
sys.stdout.reconfigure(line_buffering=True)

import os
import json
import argparse
import pandas as pd
from datetime import datetime

import torch
import torch.optim as optim
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve
)

from parallel_model import ParallelSpatialFrequencyNet
from dataloader import CMMD_ROI_Dataset
from losses.focal_loss import FocalLoss
from losses.contrastive_loss import nt_xent_loss


# ============================================================
# ARGUMENTS
# ============================================================
def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--task", required=True,
                        choices=["benign_malignant", "normal_abnormal"])
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lambda_ctr", type=float, default=0.1)

    parser.add_argument("--sweep", action="store_true",
                        help="Run fusion-type sweep")

    return parser.parse_args()


# ============================================================
# SWEEP CONFIGS
# ============================================================
def get_sweep_configs():
    return [
        dict(branch_mode="both", freq_mode="both", fusion_type="concat"),
        dict(branch_mode="both", freq_mode="both", fusion_type="avg"),
        dict(branch_mode="both", freq_mode="both", fusion_type="gate"),
        dict(branch_mode="both", freq_mode="both", fusion_type="cross_attn"),
    ]


# ============================================================
# TRAIN ONE CONFIG
# ============================================================
def train_one_config(args, branch_mode, freq_mode, fusion_type):

    # ---------------- DATA ----------------
    if args.task == "benign_malignant":
        data_root = (
            "/media/qp24819/Elements/Vivek/Melissa/Datasets/"
            "Classification Datasets/cbis_and_cmmd/"
            "cbis_cmmd_new_split/crop_png_split_new/"
        )
        class_names = ["Benign", "Malignant"]
    else:
        data_root = (
            "/media/qp24819/Elements/Vivek/Melissa/Datasets/Classification Datasets/cbis_and_cmmd/final_abnormal_normal/FINAL_ABNORMAL_NORMAL_DATA/"
        )
        class_names = ["Normal", "Abnormal"]

    # ---------------- PATHS ----------------
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    EXP_NAME = (
        f"{args.task}_branch-{branch_mode}"
        f"_freq-{freq_mode}_fusion-{fusion_type}"
    )

    SCRATCH = os.path.join(BASE_DIR, "outputs", EXP_NAME)
    CKPT_DIR = os.path.join(SCRATCH, "checkpoints")
    RESULTS_DIR = os.path.join(SCRATCH, "results", "train")

    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ---------------- LOG FILE ----------------
    log_path = os.path.join(SCRATCH, "train.log")
    log_f = open(log_path, "w")

    def log(msg):
        print(msg)
        log_f.write(msg + "\n")
        log_f.flush()

    log("=" * 60)
    log(f"Experiment: {EXP_NAME}")
    log(f"Start time: {datetime.now()}")
    log("=" * 60)

    with open(os.path.join(SCRATCH, "config.json"), "w") as f:
        json.dump({
            "task": args.task,
            "branch_mode": branch_mode,
            "freq_mode": freq_mode,
            "fusion_type": fusion_type,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "lambda_ctr": args.lambda_ctr,
        }, f, indent=4)

    # ---------------- DEVICE ----------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Using device: {device}")

    # ---------------- DATA LOADERS ----------------
    train_loader = DataLoader(
        CMMD_ROI_Dataset(data_root, "train", 256, args.task),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    val_loader = DataLoader(
        CMMD_ROI_Dataset(data_root, "val", 256, args.task),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    # ---------------- MODEL ----------------
    model = ParallelSpatialFrequencyNet(
        num_classes=2,
        branch_mode=branch_mode,
        freq_mode=freq_mode,
        fusion_type=fusion_type
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )
    criterion = FocalLoss(gamma=2.0)

    best_val_acc = 0.0
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": []
    }

    # ============================================================
    # TRAIN LOOP
    # ============================================================
    for epoch in range(args.epochs):

        model.train()
        loss_sum, correct, total = 0.0, 0, 0

        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)

            logits, proj_s, proj_f = model(x)
            loss = criterion(logits, y)

            if branch_mode == "both":
                loss_ctr = nt_xent_loss(proj_s, proj_f)
                loss = loss + args.lambda_ctr * loss_ctr

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            loss_sum += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)

        scheduler.step()

        train_loss = loss_sum / total
        train_acc = correct / total
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)

        # ---------------- VALIDATION ----------------
        model.eval()
        val_loss_sum, val_correct, val_total = 0.0, 0, 0
        preds, labels, probs = [], [], []

        with torch.no_grad():
            for x, y, _ in val_loader:
                x, y = x.to(device), y.to(device)

                logits = model(x)[0]
                val_loss_sum += criterion(logits, y).item() * x.size(0)

                p = torch.softmax(logits, dim=1)[:, 1]
                pred = logits.argmax(1)

                preds.append(pred.cpu())
                labels.append(y.cpu())
                probs.append(p.cpu())

                val_correct += (pred == y).sum().item()
                val_total += y.size(0)

        val_loss = val_loss_sum / val_total
        val_acc = val_correct / val_total
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        labels_np = torch.cat(labels).numpy()
        preds_np = torch.cat(preds).numpy()
        probs_np = torch.cat(probs).numpy()

        recall = recall_score(labels_np, preds_np, average="macro")
        f1 = f1_score(labels_np, preds_np, average="macro")
        auc = roc_auc_score(labels_np, probs_np)

        log(
            f"[Epoch {epoch+1:03d}/{args.epochs}] "
            f"train_loss={train_loss:.4f} | "
            f"train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_acc={val_acc:.4f} | "
            f"recall={recall:.4f} | "
            f"f1={f1:.4f} | "
            f"auc={auc:.4f}"
        )

        # ---------------- SAVE BEST ----------------
        if val_acc > best_val_acc:
            best_val_acc = val_acc

            torch.save(
                {"epoch": epoch,
                 "model_state": model.state_dict(),
                 "best_val_acc": best_val_acc},
                os.path.join(CKPT_DIR, "best_model.pt")
            )

    # ---------------- TRAINING CURVES ----------------
    plt.figure(figsize=(8, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history["train_loss"], label="Train")
    plt.plot(history["val_loss"], label="Val")
    plt.title("Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history["train_acc"], label="Train")
    plt.plot(history["val_acc"], label="Val")
    plt.title("Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "training_curves.png"), dpi=200)
    plt.close()

    log(f"Finished experiment: {EXP_NAME}")
    log_f.close()


# ============================================================
# ENTRY POINT
# ============================================================
if __name__ == "__main__":

    args = parse_args()

    if args.sweep:
        for cfg in get_sweep_configs():
            train_one_config(
                args,
                cfg["branch_mode"],
                cfg["freq_mode"],
                cfg["fusion_type"]
            )
    else:
        train_one_config(
            args,
            branch_mode="spatial",
            freq_mode="both",
            fusion_type="concat"
        )
