"""
Multimodal fusion models.

These models combine the outputs of an AFM encoder and an image encoder
into a single representation for classification.

Three fusion strategies are provided:
  - LateFusion:     each branch produces logits, final prediction is averaged
  - EarlyFusion:    embeddings are concatenated before classification
  - AttentionFusion: a learned attention gate weights the two embeddings
"""

import torch
import torch.nn as nn

from src.models.afm_encoders import build_afm_encoder
from src.models.image_encoders import build_image_encoder


class LateFusion(nn.Module):
    """
    Late fusion: both branches produce independent class probabilities.
    Final prediction is the average of both probability vectors.

    This is the simplest fusion approach and is useful as a baseline.
    """

    def __init__(
        self,
        num_classes: int,
        afm_encoder_type: str = "temporal_cnn",
        image_encoder_name: str = "resnet50",
        embed_dim: int = 256
    ):
        super().__init__()

        self.afm_encoder = build_afm_encoder(afm_encoder_type, embed_dim)
        self.image_encoder = build_image_encoder(image_encoder_name, embed_dim)

        self.afm_classifier = nn.Linear(embed_dim, num_classes)
        self.image_classifier = nn.Linear(embed_dim, num_classes)

    def forward(
        self,
        afm: torch.Tensor,
        image: torch.Tensor
    ) -> dict:
        """
        afm: (batch, 512)
        image: (batch, 3, H, W)
        Returns dict with keys: logits, afm_logits, image_logits
        """
        afm_emb = self.afm_encoder(afm)
        img_emb = self.image_encoder(image)

        afm_logits = self.afm_classifier(afm_emb)
        img_logits = self.image_classifier(img_emb)

        # Average the two sets of logits
        logits = (afm_logits + img_logits) / 2.0

        return {
            "logits": logits,
            "afm_logits": afm_logits,
            "image_logits": img_logits
        }


class EarlyFusion(nn.Module):
    """
    Early fusion: embeddings from both branches are concatenated
    and passed through a shared classifier.
    """

    def __init__(
        self,
        num_classes: int,
        afm_encoder_type: str = "temporal_cnn",
        image_encoder_name: str = "resnet50",
        embed_dim: int = 256,
        dropout: float = 0.4
    ):
        super().__init__()

        self.afm_encoder = build_afm_encoder(afm_encoder_type, embed_dim)
        self.image_encoder = build_image_encoder(image_encoder_name, embed_dim)

        fused_dim = embed_dim * 2

        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(
        self,
        afm: torch.Tensor,
        image: torch.Tensor
    ) -> dict:
        """
        afm: (batch, 512)
        image: (batch, 3, H, W)
        Returns dict with key: logits
        """
        afm_emb = self.afm_encoder(afm)
        img_emb = self.image_encoder(image)

        fused = torch.cat([afm_emb, img_emb], dim=1)
        logits = self.classifier(fused)

        return {"logits": logits}


class AttentionGate(nn.Module):
    """
    Learns a scalar weight for each modality based on the content of both embeddings.

    The gate produces weights (w_afm, w_image) that sum to 1.
    If the AFM signal is more informative for this sample, w_afm will be higher.
    """

    def __init__(self, embed_dim: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(embed_dim * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
            nn.Softmax(dim=1)
        )

    def forward(
        self,
        afm_emb: torch.Tensor,
        img_emb: torch.Tensor
    ) -> tuple:
        """
        Returns (weighted_afm_emb, weighted_img_emb, weights).
        """
        combined = torch.cat([afm_emb, img_emb], dim=1)
        weights = self.gate(combined)   # (batch, 2)

        w_afm = weights[:, 0:1]
        w_img = weights[:, 1:2]

        return afm_emb * w_afm, img_emb * w_img, weights


class AttentionFusion(nn.Module):
    """
    Attention-gated fusion: a learned gate decides how much each modality
    contributes to the final embedding.

    This is the recommended fusion strategy because it can adapt to cases
    where one modality is more informative than the other.
    """

    def __init__(
        self,
        num_classes: int,
        afm_encoder_type: str = "temporal_cnn",
        image_encoder_name: str = "resnet50",
        embed_dim: int = 256,
        dropout: float = 0.4
    ):
        super().__init__()

        self.afm_encoder = build_afm_encoder(afm_encoder_type, embed_dim)
        self.image_encoder = build_image_encoder(image_encoder_name, embed_dim)
        self.attention_gate = AttentionGate(embed_dim)

        self.classifier = nn.Sequential(
            nn.Linear(embed_dim * 2, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(
        self,
        afm: torch.Tensor,
        image: torch.Tensor
    ) -> dict:
        """
        afm: (batch, 512)
        image: (batch, 3, H, W)
        Returns dict with keys: logits, attention_weights
        """
        afm_emb = self.afm_encoder(afm)
        img_emb = self.image_encoder(image)

        gated_afm, gated_img, weights = self.attention_gate(afm_emb, img_emb)

        fused = torch.cat([gated_afm, gated_img], dim=1)
        logits = self.classifier(fused)

        return {
            "logits": logits,
            "attention_weights": weights
        }


def build_fusion_model(
    strategy: str,
    num_classes: int,
    afm_encoder_type: str = "temporal_cnn",
    image_encoder_name: str = "resnet50",
    embed_dim: int = 256
) -> nn.Module:
    """
    Factory function to create a fusion model by strategy name.

    strategy options: late, early, attention
    """
    kwargs = dict(
        num_classes=num_classes,
        afm_encoder_type=afm_encoder_type,
        image_encoder_name=image_encoder_name,
        embed_dim=embed_dim
    )

    if strategy == "late":
        return LateFusion(**kwargs)
    elif strategy == "early":
        return EarlyFusion(**kwargs)
    elif strategy == "attention":
        return AttentionFusion(**kwargs)
    else:
        raise ValueError(
            f"Unknown fusion strategy: '{strategy}'. "
            "Choose from: late, early, attention"
        )
