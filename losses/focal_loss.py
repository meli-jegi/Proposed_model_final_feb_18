import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Multiclass Focal Loss (softmax-based).

    FL = alpha * (1 - pt)^gamma * CE
    Compatible with logits of shape (B, C) and targets of shape (B,)
    """

    def __init__(self, alpha=0.25, gamma=2.0, reduction="mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        """
        logits: Tensor of shape (B, C)
        targets: Tensor of shape (B,) with class indices
        """

        # standard cross entropy (per-sample)
        ce_loss = F.cross_entropy(logits, targets, reduction="none")

        # pt = probability of the true class
        pt = torch.exp(-ce_loss)

        # focal loss
        loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss