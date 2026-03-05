"""
Image encoder models for histology patches.

Each encoder takes an image of shape (batch, 3, H, W) and returns
a feature vector. All encoders use pretrained ImageNet weights
with the final classification layer replaced by a linear projection.

Supported models:
  ResNet:         resnet18, resnet34, resnet50, resnet101, resnet152
  VGG:            vgg16, vgg19
  EfficientNet:   efficientnet_b0, efficientnet_b3
  Inception:      inception_v3
  DenseNet:       densenet121
  MobileNet:      mobilenet_v3_large
  ViT:            vit_b_16
"""

import torch
import torch.nn as nn
import torchvision.models as models


# Map of model names to their output feature sizes (before classifier)
_FEATURE_DIMS = {
    "resnet18": 512,
    "resnet34": 512,
    "resnet50": 2048,
    "resnet101": 2048,
    "resnet152": 2048,
    "vgg16": 4096,
    "vgg19": 4096,
    "efficientnet_b0": 1280,
    "efficientnet_b3": 1536,
    "inception_v3": 2048,
    "densenet121": 1024,
    "mobilenet_v3_large": 960,
    "vit_b_16": 768,
}


class ImageEncoder(nn.Module):
    """
    Wrapper around a torchvision backbone that outputs a fixed-size embedding.

    The final classification layer is removed and replaced with a linear
    projection to embed_dim.

    Args:
        model_name: name of the backbone (see _FEATURE_DIMS for options)
        embed_dim: output embedding size
        pretrained: whether to use ImageNet pretrained weights
        freeze_backbone: if True, backbone weights are not updated during training
    """

    def __init__(
        self,
        model_name: str,
        embed_dim: int = 256,
        pretrained: bool = True,
        freeze_backbone: bool = False
    ):
        super().__init__()

        if model_name not in _FEATURE_DIMS:
            raise ValueError(
                f"Unknown model: '{model_name}'. "
                f"Choose from: {list(_FEATURE_DIMS.keys())}"
            )

        self.model_name = model_name
        self.embed_dim = embed_dim

        weights = "IMAGENET1K_V1" if pretrained else None
        backbone, feature_dim = _build_backbone(model_name, weights)

        self.backbone = backbone
        self.projection = nn.Sequential(
            nn.Linear(feature_dim, embed_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, 3, H, W)
        Returns: (batch, embed_dim)
        """
        features = self.backbone(x)
        return self.projection(features)


def _build_backbone(model_name: str, weights) -> tuple:
    """
    Build a torchvision backbone with the classifier head removed.
    Returns (backbone_module, output_feature_dim).
    """
    if model_name == "resnet18":
        m = models.resnet18(weights=weights)
        m.fc = nn.Identity()
        return m, 512

    elif model_name == "resnet34":
        m = models.resnet34(weights=weights)
        m.fc = nn.Identity()
        return m, 512

    elif model_name == "resnet50":
        m = models.resnet50(weights=weights)
        m.fc = nn.Identity()
        return m, 2048

    elif model_name == "resnet101":
        m = models.resnet101(weights=weights)
        m.fc = nn.Identity()
        return m, 2048

    elif model_name == "resnet152":
        m = models.resnet152(weights=weights)
        m.fc = nn.Identity()
        return m, 2048

    elif model_name == "vgg16":
        m = models.vgg16(weights=weights)
        # Replace the last linear layer in the classifier
        m.classifier[6] = nn.Identity()
        return m, 4096

    elif model_name == "vgg19":
        m = models.vgg19(weights=weights)
        m.classifier[6] = nn.Identity()
        return m, 4096

    elif model_name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=weights)
        m.classifier[1] = nn.Identity()
        return m, 1280

    elif model_name == "efficientnet_b3":
        m = models.efficientnet_b3(weights=weights)
        m.classifier[1] = nn.Identity()
        return m, 1536

    elif model_name == "inception_v3":
        m = models.inception_v3(weights=weights, aux_logits=False)
        m.fc = nn.Identity()
        return m, 2048

    elif model_name == "densenet121":
        m = models.densenet121(weights=weights)
        m.classifier = nn.Identity()
        return m, 1024

    elif model_name == "mobilenet_v3_large":
        m = models.mobilenet_v3_large(weights=weights)
        m.classifier[3] = nn.Identity()
        return m, 960

    elif model_name == "vit_b_16":
        m = models.vit_b_16(weights=weights)
        m.heads = nn.Identity()
        return m, 768

    else:
        raise ValueError(f"Unknown model name: {model_name}")


def build_image_encoder(
    model_name: str,
    embed_dim: int = 256,
    pretrained: bool = True,
    freeze_backbone: bool = False
) -> ImageEncoder:
    """
    Factory function to create an image encoder by name.
    """
    return ImageEncoder(
        model_name=model_name,
        embed_dim=embed_dim,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone
    )
