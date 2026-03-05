"""
AFMHistoNet: Custom hybrid model for AFM and histology fusion.

This is the original model designed for this thesis project.
It uses a cross-modal attention mechanism to allow each modality
to attend to the features of the other before the final fusion.

Architecture overview:
  1. AFM branch: Temporal CNN produces a sequence of feature vectors
  2. Image branch: CNN backbone produces a spatial feature map
  3. Cross-modal attention: AFM features attend to image features and vice versa
  4. Gated residual fusion: combine the two attended representations
  5. Classifier head: shared MLP produces class logits

The key innovation is that the model learns which parts of the force curve
are most correlated with which spatial regions of the tissue image.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class AFMSequenceEncoder(nn.Module):
    """
    Encodes a force curve into a sequence of feature vectors.

    Unlike TemporalCNN which produces a single embedding, this encoder
    outputs a sequence so that attention can be applied over it.

    Input:  (batch, 512)
    Output: (batch, num_tokens, feature_dim)
    """

    def __init__(self, feature_dim: int = 128, num_tokens: int = 32):
        super().__init__()

        self.num_tokens = num_tokens
        self.feature_dim = feature_dim

        self.conv_stack = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, feature_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(num_tokens)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, 512)
        Returns: (batch, num_tokens, feature_dim)
        """
        if x.dim() == 2:
            x = x.unsqueeze(1)
        out = self.conv_stack(x)    # (batch, feature_dim, num_tokens)
        return out.permute(0, 2, 1)  # (batch, num_tokens, feature_dim)


class ImageSequenceEncoder(nn.Module):
    """
    Encodes a histology patch into a sequence of spatial feature vectors.

    Uses a ResNet backbone truncated before the final pooling layer.
    The spatial feature map is flattened into a sequence.

    Input:  (batch, 3, 224, 224)
    Output: (batch, num_spatial_tokens, feature_dim)
    """

    def __init__(self, backbone_name: str = "resnet50", feature_dim: int = 128):
        super().__init__()

        self.feature_dim = feature_dim

        # Load backbone and remove the global pooling and FC layers
        if backbone_name == "resnet50":
            base = models.resnet50(weights="IMAGENET1K_V1")
            self.backbone_channels = 2048
        elif backbone_name == "resnet34":
            base = models.resnet34(weights="IMAGENET1K_V1")
            self.backbone_channels = 512
        elif backbone_name == "resnet18":
            base = models.resnet18(weights="IMAGENET1K_V1")
            self.backbone_channels = 512
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        # Keep only the feature extractor part (up to the last conv block)
        self.feature_extractor = nn.Sequential(
            base.conv1,
            base.bn1,
            base.relu,
            base.maxpool,
            base.layer1,
            base.layer2,
            base.layer3,
            base.layer4
        )

        # Project from backbone channels to feature_dim
        self.projection = nn.Conv2d(self.backbone_channels, feature_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, 3, 224, 224)
        Returns: (batch, H*W, feature_dim) where H=W=7 for 224x224 input
        """
        feat_map = self.feature_extractor(x)    # (batch, backbone_channels, H, W)
        feat_map = self.projection(feat_map)     # (batch, feature_dim, H, W)

        batch = feat_map.shape[0]
        h, w = feat_map.shape[2], feat_map.shape[3]

        # Flatten spatial dimensions into a sequence
        seq = feat_map.view(batch, self.feature_dim, h * w)
        seq = seq.permute(0, 2, 1)   # (batch, H*W, feature_dim)
        return seq


class CrossModalAttention(nn.Module):
    """
    Cross-modal attention layer.

    One modality acts as the query and the other acts as key and value.
    This allows the model to find correlations between AFM features
    and histology spatial features.

    Both query and key/value sequences are passed through multi-head attention.
    """

    def __init__(self, feature_dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()

        self.attention = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.norm = nn.LayerNorm(feature_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor
    ) -> torch.Tensor:
        """
        query:     (batch, seq_q, feature_dim)
        key_value: (batch, seq_kv, feature_dim)
        Returns:   (batch, seq_q, feature_dim)
        """
        attended, _ = self.attention(query, key_value, key_value)
        # Residual connection and layer norm
        return self.norm(query + self.dropout(attended))


class GatedFusion(nn.Module):
    """
    Gated residual fusion of two pooled embeddings.

    A learned gate vector controls how much information flows from
    each modality into the final fused representation.
    """

    def __init__(self, feature_dim: int):
        super().__init__()

        self.gate = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim),
            nn.Sigmoid()
        )
        self.transform = nn.Linear(feature_dim * 2, feature_dim)

    def forward(
        self,
        emb_a: torch.Tensor,
        emb_b: torch.Tensor
    ) -> torch.Tensor:
        """
        emb_a, emb_b: (batch, feature_dim)
        Returns: (batch, feature_dim)
        """
        combined = torch.cat([emb_a, emb_b], dim=1)
        gate = self.gate(combined)
        transformed = self.transform(combined)
        # Gated residual
        return gate * transformed + (1 - gate) * emb_a


class AFMHistoNet(nn.Module):
    """
    Custom cross-modal attention fusion model for AFM force curves
    and histology patch images.

    This is the proposed hybrid model for this thesis.

    Key design choices:
    - Both modalities are encoded as sequences (not single vectors)
    - Cross-modal attention lets each modality attend to the other
    - A gated fusion layer controls the final combination
    - The model can work in unimodal mode (AFM-only or image-only)
      for the ablation study

    Args:
        num_classes:       number of output classes
        backbone_name:     image backbone (resnet18, resnet34, resnet50)
        feature_dim:       internal feature dimension
        num_heads:         number of attention heads
        classifier_hidden: size of hidden layer in classifier
        dropout:           dropout probability
    """

    def __init__(
        self,
        num_classes: int,
        backbone_name: str = "resnet50",
        feature_dim: int = 128,
        num_heads: int = 4,
        classifier_hidden: int = 256,
        dropout: float = 0.4
    ):
        super().__init__()

        self.feature_dim = feature_dim

        # Modality encoders
        self.afm_encoder = AFMSequenceEncoder(feature_dim=feature_dim, num_tokens=32)
        self.image_encoder = ImageSequenceEncoder(backbone_name=backbone_name, feature_dim=feature_dim)

        # Cross-modal attention in both directions
        self.afm_attends_to_image = CrossModalAttention(feature_dim, num_heads, dropout)
        self.image_attends_to_afm = CrossModalAttention(feature_dim, num_heads, dropout)

        # Pooling to reduce sequences to single vectors
        # (using adaptive average pooling over the sequence dimension)

        # Gated fusion
        self.gated_fusion = GatedFusion(feature_dim)

        # Final classifier
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, classifier_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(classifier_hidden, num_classes)
        )

        # Unimodal classifiers (used in ablation mode)
        self.afm_classifier = nn.Sequential(
            nn.Linear(feature_dim, classifier_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(classifier_hidden, num_classes)
        )
        self.image_classifier = nn.Sequential(
            nn.Linear(feature_dim, classifier_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(classifier_hidden, num_classes)
        )

    def encode_afm(self, afm: torch.Tensor) -> torch.Tensor:
        """Encode AFM curve to a pooled embedding."""
        seq = self.afm_encoder(afm)              # (batch, 32, feature_dim)
        return seq.mean(dim=1)                   # (batch, feature_dim)

    def encode_image(self, image: torch.Tensor) -> torch.Tensor:
        """Encode image patch to a pooled embedding."""
        seq = self.image_encoder(image)          # (batch, 49, feature_dim)
        return seq.mean(dim=1)                   # (batch, feature_dim)

    def forward(
        self,
        afm: torch.Tensor = None,
        image: torch.Tensor = None,
        mode: str = "multimodal"
    ) -> dict:
        """
        Forward pass.

        mode options:
            "multimodal" : use both modalities (default)
            "afm_only"   : use AFM branch only (ablation)
            "image_only" : use image branch only (ablation)

        Returns dict with key: logits
        """
        if mode == "afm_only":
            assert afm is not None, "AFM input required for afm_only mode"
            afm_emb = self.encode_afm(afm)
            logits = self.afm_classifier(afm_emb)
            return {"logits": logits}

        elif mode == "image_only":
            assert image is not None, "Image input required for image_only mode"
            img_emb = self.encode_image(image)
            logits = self.image_classifier(img_emb)
            return {"logits": logits}

        else:
            # Multimodal mode with cross-modal attention
            assert afm is not None and image is not None, \
                "Both AFM and image inputs required for multimodal mode"

            afm_seq = self.afm_encoder(afm)       # (batch, 32, feature_dim)
            img_seq = self.image_encoder(image)   # (batch, 49, feature_dim)

            # Cross-modal attention in both directions
            afm_attended = self.afm_attends_to_image(afm_seq, img_seq)
            img_attended = self.image_attends_to_afm(img_seq, afm_seq)

            # Pool sequences to vectors
            afm_emb = afm_attended.mean(dim=1)    # (batch, feature_dim)
            img_emb = img_attended.mean(dim=1)    # (batch, feature_dim)

            # Gated fusion
            fused = self.gated_fusion(afm_emb, img_emb)

            logits = self.classifier(fused)
            return {
                "logits": logits,
                "afm_embedding": afm_emb,
                "image_embedding": img_emb
            }
