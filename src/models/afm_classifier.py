"""
Standalone AFM-only classifier.

Wraps an AFM encoder with a linear classification head.
Used for AFM-only experiments (no histology branch).
"""

import torch
import torch.nn as nn
from src.models.afm_encoders import build_afm_encoder


class AFMClassifier(nn.Module):
    """
    AFM encoder + MLP classifier head.

    Args:
        num_classes:      number of output classes
        encoder_type:     "temporal_cnn" or "transformer"
        embed_dim:        embedding size from the encoder
        hidden_dim:       hidden layer size in the classifier
        dropout:          dropout probability
    """

    def __init__(
        self,
        num_classes: int,
        encoder_type: str = "temporal_cnn",
        embed_dim: int = 256,
        hidden_dim: int = 128,
        dropout: float = 0.4
    ):
        super().__init__()
        self.encoder = build_afm_encoder(encoder_type, embed_dim)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, afm: torch.Tensor, **kwargs) -> dict:
        """
        afm: (batch, 512)
        Returns dict with key: logits
        """
        embedding = self.encoder(afm)
        logits = self.classifier(embedding)
        return {"logits": logits, "afm_embedding": embedding}
