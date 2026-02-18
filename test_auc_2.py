import sys
sys.stdout.reconfigure(line_buffering=True)

import os
import json
import argparse
import shutil
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import cv2

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_score,
    precision_recall_curve
)
from sklearn.manifold import TSNE

from parallel_model import ParallelSpatialFrequencyNet
from dataloader import CMMD_ROI_Dataset
from utils.gradcam import GradCAM


# ============================================================
# Helper: Save Grad-CAM on ORIGINAL image (UNCHANGED)
# ============================================================
def save_gradcam_on_original(original_path, cam_2d, save_path):

    orig = cv2.imread(original_path, cv2.IMREAD_GRAYSCALE)
    if orig is None:
        return

    orig_rgb = cv2.cvtColor(orig, cv2.COLOR_GRAY2RGB)

    cam_resized = cv2.resize(cam_2d, (orig_rgb.shape[1], orig_rgb.shape[0]))
    cam_resized = np.clip(cam_resized, 0, 1)

    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    overlay = heatmap * 0.4 + orig_rgb * 0.6
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    cv2.imwrite(save_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))


# ============================================================
# ARGUMENTS (ONLY ONE NEW ARG: --sweep)
# ============================================================
def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--task", required=True,
                        choices=["benign_malignant", "normal_abnormal"])
    parser.add_argument("--branch_mode", required=False,
                        choices=["spatial", "frequency", "both"],
                        default="spatial")
    parser.add_argument("--freq_mode", default="magnitude",
                        choices=["magnitude", "phase", "both"])
    parser.add_argument("--fusion_type", default="concat",
                        choices=["concat", "avg", "gate", "cross_attn"])
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--test_dir", type=str, required=True)

    # ✅ NEW
    parser.add_argument("--sweep", action="store_true",
                        help="Run experiment sweep over branch/fusion settings")

    return parser.parse_args()


# ============================================================
# ✅ NEW — SWEEP CONFIGURATIONS
# ============================================================
def get_sweep_configs():
    """
    Edit this function ONLY to change sweep behavior
    """
    configs = []

    # Spatial only
    configs.append(dict(
        branch_mode="spatial",
        fusion_type="concat",
        freq_mode="magnitude"
    ))

    # Frequency only
    configs.append(dict(
        branch_mode="frequency",
        fusion_type="concat",
        freq_mode="magnitude"
    ))

    # Both branches with all fusion types
    for fusion in ["concat", "avg", "gate", "cross_attn"]:
        configs.append(dict(
            branch_mode="both",
            fusion_type=fusion,
            freq_mode="both"
        ))

    return configs


# ============================================================
# MAIN (UNCHANGED LOGIC)
# ============================================================
def main(args):

    task = args.task
    branch_mode = args.branch_mode
    freq_mode = args.freq_mode
    fusion_type = args.fusion_type
    threshold = args.threshold
    thr_tag = f"thr_{threshold:.2f}"

    print(f"TEST CONFIG → {task}, {branch_mode}, {fusion_type}, thr={threshold}")

    data_root = args.test_dir
    if task == "benign_malignant":
        class_names = ["Benign", "Malignant"]
    elif task == "normal_abnormal":
        class_names = ["Normal", "Abnormal"]
    else:
        raise ValueError(f"Unknown task: {task}")

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    EXP_NAME = f"{task}_branch-{branch_mode}_freq-{freq_mode}_fusion-{fusion_type}"

    SCRATCH = os.path.join(BASE_DIR, "outputs", EXP_NAME)
    CKPT_PATH = os.path.join(SCRATCH, "checkpoints", "best_model.pt")
    RESULTS_DIR = os.path.join(SCRATCH, "results", "test")

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ============================================================
    # SAVE ALL ORIGINAL IMAGES
    # ============================================================
    ORIG_DIR = os.path.join(RESULTS_DIR, "original_images")
    TP_DIR = os.path.join(ORIG_DIR, "tp")
    FP_DIR = os.path.join(ORIG_DIR, "fp")
    TN_DIR = os.path.join(ORIG_DIR, "tn")
    FN_DIR = os.path.join(ORIG_DIR, "fn")
    for d in [TP_DIR, FP_DIR, TN_DIR, FN_DIR]:
        os.makedirs(d, exist_ok=True)

    GRADCAM_DIR = os.path.join(
        RESULTS_DIR, f"gradcam_{branch_mode}_{fusion_type}_{thr_tag}"
    )

    for status in ["correct", "incorrect"]:
        for cls in class_names:
            os.makedirs(os.path.join(GRADCAM_DIR, status, cls), exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_set = CMMD_ROI_Dataset(data_root, split="test", img_size=256, task=task)
    test_loader = DataLoader(test_set, batch_size=16, shuffle=False)

    model = ParallelSpatialFrequencyNet(
        num_classes=2,
        branch_mode=branch_mode,
        freq_mode=freq_mode,
        fusion_type=fusion_type
    ).to(device)

    ckpt = torch.load(CKPT_PATH, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    if args.branch_mode == "spatial":
        target_layer = model.spatial_encoder.features[-1]
    
    elif args.branch_mode == "frequency":
        target_layer = model.freq_encoder.features[-1]
    
    else:  # both
        target_layer = model.spatial_encoder.features[-1]

    gradcam = GradCAM(model, target_layer)

    preds, labels, probs, fnames = [], [], [], []
    embeddings = []

    # ============================================================
    # TEST LOOP
    # ============================================================
    for x, y, fpaths in test_loader:

        x = x.to(device)
        logits = model(x)[0]
        batch_probs = torch.softmax(logits, dim=1)[:, 1]
        batch_preds = (batch_probs >= threshold).long()

        for i, (fp, gt, pr, prob) in enumerate(
            zip(fpaths, y, batch_preds.cpu(), batch_probs.cpu())
        ):

            gt = int(gt)
            pr = int(pr)

            labels.append(gt)
            preds.append(pr)
            probs.append(float(prob))
            fnames.append(os.path.basename(fp))
            embeddings.append(logits[i].detach().cpu().numpy())

            if gt == 1 and pr == 1:
                shutil.copy2(fp, os.path.join(TP_DIR, os.path.basename(fp)))
            elif gt == 0 and pr == 1:
                shutil.copy2(fp, os.path.join(FP_DIR, os.path.basename(fp)))
            elif gt == 0 and pr == 0:
                shutil.copy2(fp, os.path.join(TN_DIR, os.path.basename(fp)))
            elif gt == 1 and pr == 0:
                shutil.copy2(fp, os.path.join(FN_DIR, os.path.basename(fp)))

            with torch.enable_grad():
                cam = gradcam.generate(model(x[i:i+1])[0], class_idx=gt)[0].cpu().numpy()

            status = "correct" if gt == pr else "incorrect"

            save_gradcam_on_original(
                fp, cam,
                os.path.join(GRADCAM_DIR, status, class_names[gt], os.path.basename(fp))
            )

    labels = np.array(labels)
    preds = np.array(preds)
    probs = np.array(probs)
    embeddings = np.vstack(embeddings)

    # ============================================================
    # SAVE CSV
    # ============================================================
    pd.DataFrame({
        "filename": fnames,
        "true_label": labels,
        "pred_label": preds,
        "prob_positive": probs
    }).to_csv(os.path.join(RESULTS_DIR, f"test_probs_{thr_tag}.csv"), index=False)

    # ============================================================
    # METRICS (at args.threshold)
    # ============================================================
    accuracy = float((preds == labels).mean())
    precision_macro = precision_score(labels, preds, average="macro")
    recall_macro = recall_score(labels, preds, average="macro")
    f1_macro = f1_score(labels, preds, average="macro")
    auc = roc_auc_score(labels, probs)

    with open(os.path.join(RESULTS_DIR, f"metrics_{thr_tag}.json"), "w") as f:
        json.dump({
            "threshold": threshold,
            "accuracy": accuracy,
            "precision_macro": precision_macro,
            "recall_macro": recall_macro,
            "f1_macro": f1_macro,
            "auc": auc
        }, f, indent=4)

    # ============================================================
    # CONFUSION MATRIX
    # ============================================================
    cm = confusion_matrix(labels, preds)
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(values_format="d")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f"confusion_matrix_{thr_tag}.png"))
    plt.close()

    # ============================================================
    # ROC
    # ============================================================
    fpr, tpr, _ = roc_curve(labels, probs)
    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f"roc_curve_{thr_tag}.png"), dpi=200)
    plt.close()

    # ============================================================
    # Precision–Recall Curve
    # ============================================================
    precision, recall, _ = precision_recall_curve(labels, probs)
    plt.figure(figsize=(6, 6))
    plt.plot(recall, precision)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f"pr_curve_{thr_tag}.png"), dpi=200)
    plt.close()

    # ============================================================
    # Threshold Sweep -> Save metrics CSV -> Plot from CSV
    # ============================================================
    thresholds = np.linspace(0, 1, 101)
    rows = []

    for t in thresholds:
        p = (probs >= t).astype(int)
        acc = (p == labels).mean()
        prec = precision_score(labels, p, zero_division=0)
        rec = recall_score(labels, p, zero_division=0)
        f1 = f1_score(labels, p, zero_division=0)

        rows.append({
            "threshold": float(t),
            "accuracy": float(acc),
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1)
        })

    metrics_csv = os.path.join(RESULTS_DIR, "metrics_vs_threshold.csv")
    pd.DataFrame(rows).to_csv(metrics_csv, index=False)

    # Plot using CSV
    df_thr = pd.read_csv(metrics_csv)

    plt.figure(figsize=(7, 5))
    plt.plot(df_thr["threshold"], df_thr["accuracy"], label="Accuracy")
    plt.plot(df_thr["threshold"], df_thr["precision"], label="Precision")
    plt.plot(df_thr["threshold"], df_thr["recall"], label="Recall")
    plt.plot(df_thr["threshold"], df_thr["f1"], label="F1")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "metrics_vs_threshold.png"), dpi=200)
    plt.close()

    # ============================================================
    # t-SNE
    # ============================================================
    tsne = TSNE(n_components=2, perplexity=30, random_state=42)
    emb_2d = tsne.fit_transform(embeddings)

    plt.figure(figsize=(6, 6))
    cmap = plt.get_cmap("coolwarm")
    dot_colors = [cmap(0.0), cmap(1.0)]
    plt.scatter(emb_2d[:, 0], emb_2d[:, 1], c=labels, cmap=cmap, s=10)

    legend_handles = [
        Line2D([0], [0], marker="o", linestyle="", markersize=6,
               markerfacecolor=dot_colors[idx], markeredgecolor="none",
               label=class_names[idx])
        for idx in range(len(class_names))
    ]
    plt.legend(handles=legend_handles, title="Class", loc="best")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "tsne_embeddings.png"), dpi=200)
    plt.close()

    print("TEST COMPLETE →", EXP_NAME)


# ============================================================
# ENTRY POINT (Single run OR Sweep)
# ============================================================
if __name__ == "__main__":

    args = parse_args()

    if args.sweep:
        print("======================================")
        print("RUNNING EXPERIMENT SWEEP")
        print("======================================")

        for cfg in get_sweep_configs():
            args.branch_mode = cfg["branch_mode"]
            args.fusion_type = cfg["fusion_type"]
            args.freq_mode = cfg["freq_mode"]
            main(args)
    else:
        main(args)
