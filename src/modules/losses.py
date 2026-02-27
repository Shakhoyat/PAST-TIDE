"""
Loss Functions for TIDE v23 (PAST-TIDE)
========================================
- FocalLoss:  class-weighted focal loss for the primary statement-tuning CE
- RDropLoss:  symmetric KL-divergence between two dropout-masked outputs

Removed from v22:
  - SupConLoss (replaced by PCL module in modules/pcl.py)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss (Lin et al., 2017) with optional class weights and
    label smoothing.

        FL(p_t) = -α_t (1 − p_t)^γ  log(p_t)

    Reduces the relative loss for well-classified examples,
    focusing training on hard, misclassified samples.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        weight: torch.Tensor = None,
        label_smoothing: float = 0.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.reduction = reduction
        if weight is not None:
            self.register_buffer("weight", weight)
        else:
            self.weight = None

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        logits  : [B, C]  raw model outputs (before softmax).
        targets : [B]     integer class labels.

        Returns
        -------
        loss : scalar Tensor.
        """
        num_classes = logits.size(-1)
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()

        # One-hot with optional label smoothing
        if self.label_smoothing > 0:
            smooth = self.label_smoothing / num_classes
            targets_oh = torch.full_like(
                log_probs, smooth, device=logits.device,
            )
            targets_oh.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing + smooth)
        else:
            targets_oh = F.one_hot(targets, num_classes).float()

        # p_t for the correct class
        p_t = (probs * targets_oh).sum(dim=-1)  # [B]

        # Focal modulating factor
        focal_weight = (1.0 - p_t) ** self.gamma  # [B]

        # Cross-entropy per sample (summed over classes because of label smoothing)
        ce = -(targets_oh * log_probs).sum(dim=-1)  # [B]

        # Class-weighting
        if self.weight is not None:
            class_w = self.weight[targets]  # [B]
            focal_loss = class_w * focal_weight * ce
        else:
            focal_loss = focal_weight * ce

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


class RDropLoss(nn.Module):
    """
    R-Drop Regularization Loss (Liang et al., 2021).

    Forces consistency between two forward passes of the same input
    with different dropout masks by minimizing symmetric KL-divergence:

        L_rdrop = 0.5 * (D_KL(P₁ ‖ P₂) + D_KL(P₂ ‖ P₁))

    This smooths the decision boundary and improves generalization
    by ~1.5 F1 points on average for low-resource classification.
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        logits1: torch.Tensor,
        logits2: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        logits1 : [B, C]  logits from forward pass 1.
        logits2 : [B, C]  logits from forward pass 2 (different dropout).

        Returns
        -------
        loss : scalar Tensor — symmetric KL divergence.
        """
        p1 = F.log_softmax(logits1, dim=-1)
        p2 = F.log_softmax(logits2, dim=-1)

        # F.kl_div expects (log_input, target) where target is probabilities
        kl_12 = F.kl_div(p1, p2.exp(), reduction="batchmean")
        kl_21 = F.kl_div(p2, p1.exp(), reduction="batchmean")

        return 0.5 * (kl_12 + kl_21)
