"""
AFM force curve encoder models.

These models take a 1D force curve of fixed length (512 points)
and produce a fixed-size feature vector (embedding).

Two architectures are provided:
  - TemporalCNN: multi-scale 1D convolutional network
  - TransformerEncoder: multi-head self-attention on curve segments
"""

import torch
import torch.nn as nn
import math


class TemporalCNN(nn.Module):
    """
    Multi-scale 1D convolutional encoder for AFM force curves.

    The input is a 1D signal of shape (batch, 1, 512).
    Three parallel convolutional branches capture features at
    different time scales (small, medium, large receptive fields).
    The outputs are concatenated and passed through a shared MLP.

    Output: embedding of size `embed_dim`.
    """

    def __init__(self, input_length: int = 512, embed_dim: int = 256):
        super().__init__()

        self.input_length = input_length
        self.embed_dim = embed_dim

        # Branch 1: small receptive field (fine details)
        self.branch_small = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(32)
        )

        # Branch 2: medium receptive field
        self.branch_medium = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(32)
        )

        # Branch 3: large receptive field (global shape)
        self.branch_large = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=15, padding=7),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=15, padding=7),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(32)
        )

        # After concatenation: 3 branches * 64 channels * 32 time steps = 6144
        concat_size = 64 * 32 * 3

        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(concat_size, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, embed_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, 512) or (batch, 1, 512)
        Returns: (batch, embed_dim)
        """
        if x.dim() == 2:
            x = x.unsqueeze(1)   # add channel dim

        b1 = self.branch_small(x)
        b2 = self.branch_medium(x)
        b3 = self.branch_large(x)

        combined = torch.cat([b1, b2, b3], dim=1)   # (batch, 192, 32)
        return self.projection(combined)


class PositionalEncoding(nn.Module):
    """
    Standard sinusoidal positional encoding for transformer input.
    """

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class AFMTransformerEncoder(nn.Module):
    """
    Transformer-based encoder for AFM force curves.

    The curve is split into 32 non-overlapping segments of length 16.
    Each segment is projected to a d_model-dimensional token.
    A multi-head self-attention transformer processes the sequence.

    Output: embedding of size `embed_dim`.
    """

    def __init__(
        self,
        input_length: int = 512,
        segment_size: int = 16,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        embed_dim: int = 256,
        dropout: float = 0.1
    ):
        super().__init__()

        self.segment_size = segment_size
        self.num_segments = input_length // segment_size
        self.d_model = d_model

        # Linear projection from segment to token
        self.input_projection = nn.Linear(segment_size, d_model)

        self.pos_encoding = PositionalEncoding(d_model, self.num_segments + 1, dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Use CLS token aggregation
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))

        self.projection = nn.Sequential(
            nn.Linear(d_model, embed_dim),
            nn.ReLU()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, 512)
        Returns: (batch, embed_dim)
        """
        batch_size = x.shape[0]

        # Reshape to segments: (batch, num_segments, segment_size)
        x = x.reshape(batch_size, self.num_segments, self.segment_size)

        # Project each segment to token space
        tokens = self.input_projection(x)   # (batch, num_segments, d_model)

        # Add CLS token at the start
        cls = self.cls_token.expand(batch_size, -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)   # (batch, num_segments+1, d_model)

        tokens = self.pos_encoding(tokens)
        out = self.transformer(tokens)

        # Use CLS token output as sequence representation
        cls_out = out[:, 0, :]   # (batch, d_model)
        return self.projection(cls_out)


def build_afm_encoder(encoder_type: str, embed_dim: int = 256) -> nn.Module:
    """
    Factory function to create an AFM encoder by name.

    encoder_type options:
        "temporal_cnn"  -> TemporalCNN
        "transformer"   -> AFMTransformerEncoder
    """
    if encoder_type == "temporal_cnn":
        return TemporalCNN(embed_dim=embed_dim)
    elif encoder_type == "transformer":
        return AFMTransformerEncoder(embed_dim=embed_dim)
    else:
        raise ValueError(
            f"Unknown AFM encoder type: '{encoder_type}'. "
            "Choose from: temporal_cnn, transformer"
        )
