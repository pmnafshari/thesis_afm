"""
Loss functions for training.

Provides focal loss and class-weighted cross entropy as alternatives
to standard cross entropy, which is useful when classes are imbalanced.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class FocalLoss(nn.Module):
    """
    Focal loss for multi-class classification.

    Focal loss reduces the weight of easy, well-classified examples
    and focuses training on hard, misclassified examples.

    Reference: Lin et al. (2017), "Focal Loss for Dense Object Detection"

    Args:
        gamma: focusing parameter. 0 reduces to standard cross entropy.
               Typical values: 1.0 to 2.5
        weight: optional per-class weights (for class imbalance)
        reduction: 'mean' or 'sum'
    """

    def __init__(
        self,
        gamma: float = 2.0,
        weight: torch.Tensor = None,
        reduction: str = "mean"
    ):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        logits:  (batch, num_classes)
        targets: (batch,) integer class indices
        """
        log_prob = F.log_softmax(logits, dim=1)
        prob = torch.exp(log_prob)

        # Select log probability and probability at the true class
        log_p_t = log_prob.gather(1, targets.unsqueeze(1)).squeeze(1)
        p_t = prob.gather(1, targets.unsqueeze(1)).squeeze(1)

        # Focal weight
        focal_weight = (1.0 - p_t) ** self.gamma

        # Apply optional class weights
        if self.weight is not None:
            w = self.weight.to(logits.device)
            class_weight = w[targets]
            focal_weight = focal_weight * class_weight

        loss = -focal_weight * log_p_t

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss


class WeightedCrossEntropy(nn.Module):
    """
    Cross entropy loss with class frequency weighting.

    Use this when the dataset is imbalanced. The weights can be computed
    from the training labels using compute_class_weights().
    """

    def __init__(self, weight: torch.Tensor = None):
        super().__init__()
        self.weight = weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        weight = self.weight.to(logits.device) if self.weight is not None else None
        return F.cross_entropy(logits, targets, weight=weight)


def compute_class_weights(labels: list, num_classes: int) -> torch.Tensor:
    """
    Compute inverse frequency class weights from a list of integer labels.

    Higher weight is assigned to less frequent classes.
    """
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    # Avoid division by zero
    counts = np.where(counts == 0, 1.0, counts)
    weights = 1.0 / counts
    weights = weights / weights.sum() * num_classes
    return torch.tensor(weights, dtype=torch.float32)


def build_loss(loss_config: dict, labels: list = None, num_classes: int = None) -> nn.Module:
    """
    Factory function to create a loss function from configuration.

    loss_config keys:
        name: "focal", "cross_entropy", or "weighted_cross_entropy"
        focal_gamma: float (only for focal loss)

    labels and num_classes are needed for weighted losses.
    """
    name = loss_config["name"]

    if name == "focal":
        gamma = loss_config.get("focal_gamma", 2.0)
        weight = None
        if labels is not None and num_classes is not None:
            weight = compute_class_weights(labels, num_classes)
        return FocalLoss(gamma=gamma, weight=weight)

    elif name == "weighted_cross_entropy":
        assert labels is not None and num_classes is not None, \
            "Labels and num_classes are required for weighted cross entropy"
        weight = compute_class_weights(labels, num_classes)
        return WeightedCrossEntropy(weight=weight)

    elif name == "cross_entropy":
        return nn.CrossEntropyLoss()

    else:
        raise ValueError(
            f"Unknown loss function: '{name}'. "
            "Choose from: focal, weighted_cross_entropy, cross_entropy"
        )
