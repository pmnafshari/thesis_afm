# Models

This folder contains all model definitions. Each model type is in its own file so they can be imported independently.

## Files

afm_encoders.py defines two encoders for 1D AFM force curves. TemporalCNN uses three parallel convolutional branches at different scales. AFMTransformerEncoder splits the curve into segments and applies multi-head self-attention. Both produce a fixed-size embedding vector.

image_encoders.py defines the ImageEncoder class, which wraps any supported torchvision backbone. The final classification layer is replaced by a linear projection. Supported backbones: ResNet (18, 34, 50, 101, 152), VGG (16, 19), EfficientNet (B0, B3), InceptionV3, DenseNet121, MobileNetV3, and ViT-B/16.

fusion_models.py defines three multimodal fusion strategies. LateFusion averages the independent predictions of each branch. EarlyFusion concatenates the embeddings before classification. AttentionFusion uses a learned gate to weight the contribution of each modality.

hybrid_model.py defines AFMHistoNet, the custom model for this thesis. It encodes both modalities as feature sequences and uses cross-modal attention to let each modality attend to the other. A gated residual layer combines the attended representations. The model also supports AFM-only and image-only modes for use in the ablation study.

## How to Use

Each file has a factory function (for example, build_afm_encoder, build_image_encoder, build_fusion_model) that creates a model by name. Use these functions in the experiment scripts instead of importing classes directly. This keeps the experiment scripts clean and easy to configure.

## Changes and Updates

An AFMClassifier wrapper was added to combine the AFM encoder with a classification head. This allows running AFM only experiments without the fusion layer. The Transformer encoder had a positional encoding bug fixed: the buffer size needed to be num_segments + 1 to account for the CLS token.
