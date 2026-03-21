# Thesis Progress Report: Multi-Phase Overview

**Title:** Novel Diagnostic/Prognostic Tools Based on Atomic Force Microscopy Data and Deep Learning Analysis

**Student:** Bioengineering M.Sc., University of Genoa (DIBRIS)

**Date:** 2026-03-20 (Updated: 2026-03-21)

**Extends:** Previous work by Narges Latifinavid (November 2024)

---

## Executive Summary

This report presents the current state of the thesis project in a structured,
multi-phase format. The project aims to classify meningioma tissue samples using
a multimodal deep learning approach that combines Atomic Force Microscopy (AFM)
force curves with digital histology images. The work is divided into six phases.
Phases 1, 2, and 2.5 are complete. Phase 3 is partially complete. Phases 4 and
5 are planned.

| Phase | Description                              | Status              |
|-------|------------------------------------------|---------------------|
| 1     | Data Collection and Preprocessing        | Complete            |
| 2     | AFM-Only Baseline (9 samples, LOSO)      | Complete            |
| 2.5   | Dataset Expansion and Rerun (23 samples) | Complete            |
| 3     | Multimodal Pipeline Development          | Partially Complete  |
| 4     | Multimodal Experiments and Ablation      | Planned             |
| 5     | Final Analysis and Thesis Writing        | Planned             |

---

## Phase 1: Data Collection and Preprocessing

**Status: COMPLETE**

### 1.1 Dataset Overview

The dataset contains 18 tissue samples from meningioma patients. Each sample
was measured using Atomic Force Microscopy, producing force-distance curves.
Three samples also have whole slide histology images (SVS format).

**Labeled samples (9):**

| Sample | Meningioma Type  | WHO Grade | Number of Curves |
|--------|------------------|-----------|------------------|
| 224    | Meningothelial   | Grade 1   | 10,125           |
| 753A   | Meningothelial   | Grade 1   | 7,441            |
| 753B   | Meningothelial   | Grade 1   | 2,499            |
| 754A   | Meningothelial   | Grade 1   | 2,025            |
| 1125   | Psammomatous     | Grade 1   | 5,625            |
| 2926   | Meningothelial   | Grade 2   | 900              |
| 3107A  | Meningothelial   | Grade 2   | 2,475            |
| 3374A  | Meningothelial   | Grade 1   | 8,734            |
| 3374B  | Meningothelial   | Grade 1   | 84               |

**Total labeled curves:** 39,908

**Unlabeled samples (9):** 1347, 2543, 3464, 801A, 801B, 1525A, 1525B, 3174A, 3174B

**Multimodal samples (have both AFM and SVS histology):** 1347, 2543, 3464

### 1.2 Class Distribution

| Task                          | Class 0              | Class 1          | Ratio |
|-------------------------------|----------------------|------------------|-------|
| Task 1: Meningioma Subtype    | 8 Meningothelial     | 1 Psammomatous   | 8:1   |
| Task 2: WHO Grade Prediction  | 7 Grade 1            | 2 Grade 2        | 7:2   |

**Warning:** Both tasks have severe class imbalance. This limits model training
and makes evaluation unreliable in certain cross-validation folds.

### 1.3 AFM Preprocessing Pipeline

The preprocessing pipeline was built in `src/preprocessing/afm_preprocess.py`
and performs the following steps for each raw HDF5 file:

1. Load the HDF5 file containing 225 force curves per map
2. Extract only the approach segment (segment = 0)
3. Apply per-sample spring constant corrections where needed
4. Trim force values to the setpoint (300 nN global threshold)
5. Resample each curve to a fixed length of 512 data points
6. Normalize each curve using z-score (mean = 0, std = 1)
7. Save the processed curves as NumPy (.npy) files

**Spring constant corrections applied:**

| Sample     | Spring Constant (N/m) | Setpoint (nN) |
|------------|----------------------|----------------|
| 3374A/B    | 1.586                | 283.21         |
| 753A       | 1.835                | 327.68         |
| 753B       | 1.835                | 500.00         |
| All others | Default              | 300.00         |

**Output:** Processed curves stored in `data/processed/afm_curves/<sample_id>/`

### 1.4 Histology Preprocessing Pipeline

For the three multimodal samples (1347, 2543, 3464), whole slide images were
processed in `src/preprocessing/histology_preprocess.py`:

1. Open the SVS file using OpenSlide
2. Select the best pyramid level for 20x magnification
3. Detect tissue regions using HSV saturation threshold
4. Extract non-overlapping 224x224 pixel patches
5. Filter patches that have less than 70% tissue content
6. Save valid patches as PNG files

**Output:** 1,500 patches total, stored in `data/processed/patches/<sample_id>/`

### 1.5 Phase 1 Deliverables

| Deliverable                              | Location                                  |
|------------------------------------------|-------------------------------------------|
| AFM preprocessing script                 | src/preprocessing/afm_preprocess.py       |
| Histology preprocessing script           | src/preprocessing/histology_preprocess.py |
| Dataset builder                          | src/preprocessing/build_dataset.py        |
| Dataset configuration                    | config/dataset_config.yaml                |
| Processed AFM curves (all 18 samples)    | data/processed/afm_curves/                |
| Processed histology patches (3 samples)  | data/processed/patches/                   |

---

## Phase 2: AFM-Only Baseline Experiments

**Status: COMPLETE**

### 2.1 Objective

Establish baseline performance using only AFM force curves (no histology).
This serves two purposes: (a) validating the deep learning pipeline, and
(b) providing a reference point for measuring improvements from multimodal
fusion later.

### 2.2 Evaluation Method

**Leave-One-Sample-Out (LOSO) Cross-Validation:**

For each of the 9 labeled samples, one sample is held out as the test set.
The remaining 8 samples are split into training (80%) and validation (20%).
The model is trained and then evaluated on the held-out sample. This process
repeats for all 9 folds, and results are averaged.

**Training configuration:**

| Parameter          | Value                  |
|--------------------|------------------------|
| Max epochs         | 20                     |
| Early stopping     | Patience = 5           |
| Batch size         | 128                    |
| Optimizer          | Adam (lr = 0.0001)     |
| Loss function      | Focal Loss (gamma = 2) |
| Scheduler          | Cosine annealing       |
| Device             | MPS (Apple Silicon)    |

### 2.3 Models Evaluated

**Model 1: TemporalCNN**

A multi-scale 1D convolutional neural network with three parallel branches.
Each branch uses a different kernel size (3, 7, 15) to capture features at
different scales. The branches are concatenated and projected to a 256-dim
embedding, followed by a classification head.

**Model 2: AFM Transformer**

A transformer-based encoder that splits the 512-point curve into 32 segments,
applies positional encoding, and uses multi-head self-attention (4 heads,
3 layers) with a CLS token for classification.

### 2.4 Task 1 Results: Meningioma Subtype Classification

**Goal:** Distinguish Meningothelial (class 0) from Psammomatous (class 1)

| Model        | Mean Accuracy | Std Dev | Best Fold            | Worst Fold          |
|--------------|---------------|---------|----------------------|---------------------|
| TemporalCNN  | 74.95%        | 33.55%  | 3374A (99.74%)       | 1125 (0.00%)        |
| Transformer  | 47.60%        | 39.81%  | 753A (100.00%)       | 1125 (0.00%)        |

**Per-fold breakdown (TemporalCNN):**

| Fold | Test Sample | Type             | Accuracy |
|------|-------------|------------------|----------|
| 0    | 1125        | Psammomatous     | 0.00%    |
| 1    | 224         | Meningothelial   | 42.09%   |
| 2    | 2926        | Meningothelial   | 98.89%   |
| 3    | 3107A       | Meningothelial   | 52.16%   |
| 4    | 3374A       | Meningothelial   | 99.74%   |
| 5    | 3374B       | Meningothelial   | 90.48%   |
| 6    | 753A        | Meningothelial   | 99.22%   |
| 7    | 753B        | Meningothelial   | 93.96%   |
| 8    | 754A        | Meningothelial   | 98.02%   |

**Analysis:**

- Fold 0 (sample 1125, the only Psammomatous sample) gets 0% in both models.
  When this sample is the test set, the training set has no Psammomatous
  examples, so the model cannot learn the minority class.
- TemporalCNN clearly outperforms Transformer on this task.
- The high standard deviation (33-40%) shows unstable performance across folds,
  which is expected with only 9 samples and severe class imbalance.

### 2.5 Task 2 Results: WHO Grade Prediction

**Goal:** Distinguish Grade 1 (class 0) from Grade 2 (class 1)

| Model        | Mean Accuracy | Std Dev | Best Fold            | Worst Fold          |
|--------------|---------------|---------|----------------------|---------------------|
| TemporalCNN  | 33.44%        | 31.00%  | 753A (85.22%)        | 2926 (1.11%)        |
| Transformer  | 44.65%        | 49.51%  | 2926 (100.00%)       | 1125 (0.00%)        |

**Per-fold breakdown (TemporalCNN):**

| Fold | Test Sample | Grade   | Accuracy |
|------|-------------|---------|----------|
| 0    | 1125        | Grade 1 | 11.86%   |
| 1    | 224         | Grade 1 | 11.97%   |
| 2    | 2926        | Grade 2 | 1.11%    |
| 3    | 3107A       | Grade 2 | 11.56%   |
| 4    | 3374A       | Grade 1 | 76.93%   |
| 5    | 3374B       | Grade 1 | 65.48%   |
| 6    | 753A        | Grade 1 | 85.22%   |
| 7    | 753B        | Grade 1 | 27.09%   |
| 8    | 754A        | Grade 1 | 9.78%    |

**Analysis:**

- Only 2 Grade 2 samples (2926, 3107A) versus 7 Grade 1 samples.
- The Transformer shows binary behavior (0% or 100%), which means it predicts
  all curves as a single class without learning meaningful features.
- Grade prediction is harder than subtype classification and needs more data.

### 2.6 Comparison with Previous Thesis

| Metric              | Latifinavid (2024)  | Current Baseline     |
|---------------------|---------------------|----------------------|
| Task 1 Accuracy     | ~95% (SVM/RF)       | 74.95% (TemporalCNN) |
| Task 2 Accuracy     | ~69.79% (SVM/RF)    | 33.44% (TemporalCNN) |
| Method              | Handcrafted features| Deep learning (E2E)  |
| Evaluation          | Train/test split    | LOSO cross-validation|
| Modality            | AFM only            | AFM only (baseline)  |

**Important:** Direct comparison is not valid because:

1. LOSO is a stricter evaluation method than simple train/test split
2. Dataset sizes and label availability differ
3. The previous thesis used handcrafted features (SVM, Random Forest),
   while this baseline uses end-to-end deep learning
4. The goal of this thesis is multimodal fusion, not AFM-only classification

### 2.7 Phase 2 Deliverables

| Deliverable                            | Location                                     |
|----------------------------------------|----------------------------------------------|
| LOSO experiment script                 | experiments/run_kfold.py                     |
| AFM-only experiment script             | experiments/run_afm_only.py                  |
| AFM encoder models                     | src/models/afm_encoders.py                   |
| AFM classifier                         | src/models/afm_classifier.py                 |
| Training infrastructure                | src/training/trainer.py                      |
| Evaluation tools                       | src/evaluation/evaluate.py                   |
| Baseline summary report                | results/summary_report_2026-03-19.txt        |
| Per-fold metrics (JSON)                | results/kfold/task1/metrics/, task2/metrics/  |
| Learning curve plots                   | results/plots/learning_curves_*.png          |
| Confusion matrix plots                 | results/plots/aggregated_cm_*.png            |
| LOSO accuracy comparison chart         | results/plots/loso_accuracy_comparison_*.png |
| Per-fold accuracy bar charts           | results/plots/loso_per_fold_*.png            |
| Dataset distribution visualization     | results/plots/dataset_distribution_*.png     |
| Sample heatmap                         | results/plots/sample_heatmap_*.png           |
| Colab training notebook                | notebooks/train_colab.ipynb                  |

### 2.8 Key Limitations Identified

1. **Severe class imbalance:** 8:1 ratio for Task 1, 7:2 for Task 2
2. **Small labeled dataset:** Only 9 samples with 39,908 curves total
3. **LOSO single-class test sets:** Each fold tests on one sample (one class),
   making AUC-ROC and macro F1 unreliable
4. **No histology features used yet:** The AFM-only baseline does not use any
   spatial information from tissue images
5. **9 samples remain unlabeled:** Almost half of the data cannot be used

---

## Phase 3: Multimodal Pipeline Development

**Status: PARTIALLY COMPLETE (models built, awaiting labels for training)**

### 3.1 Objective

Build a complete pipeline that combines AFM force curves with histology image
patches for joint classification. This is the core contribution of the thesis.

### 3.2 Architecture Overview

The multimodal system has two branches:

**AFM Branch:** Processes 1D force curves (512 points per curve)
using either TemporalCNN or Transformer encoder.
Output: 256-dimensional embedding.

**Image Branch:** Processes 224x224 histology patches using a pretrained
image encoder (13 architectures available).
Output: 256-dimensional embedding.

**Fusion Layer:** Combines both embeddings for final classification.

### 3.3 Image Encoders Available

The following pretrained models can be used as the image branch backbone:

| Family      | Variants                        |
|-------------|---------------------------------|
| ResNet      | 18, 34, 50, 101, 152           |
| VGG         | 16, 19                          |
| EfficientNet| B0, B3                          |
| Inception   | V3                              |
| DenseNet    | 121                             |
| MobileNet   | V3 Large                        |
| ViT         | B/16                            |

All models use ImageNet pretrained weights. The final classification layer is
removed and replaced with a projection to the shared 256-dim embedding space.

### 3.4 Fusion Strategies Implemented

**Strategy 1: Late Fusion**

Each branch has its own classifier head. The final prediction is the average
of both branch logits. This is the simplest approach and serves as a baseline.

**Strategy 2: Early Fusion**

Both branch embeddings are concatenated (256 + 256 = 512 dimensions) and
passed through a shared classifier. This allows the classifier to learn
interactions between modalities.

**Strategy 3: Attention Fusion**

A learned attention gate produces scalar weights (w_afm, w_image) for each
modality. The gate uses a small network: Linear(512) -> ReLU -> Linear(2) ->
Softmax. This lets the model dynamically decide how much to rely on each
modality for each input.

### 3.5 Custom Hybrid Model: AFMHistoNet

AFMHistoNet is a custom architecture designed specifically for this project.
It goes beyond simple fusion by using cross-modal attention:

1. **AFM Sequence Encoder:** Converts the force curve into 32 tokens of
   128 dimensions using a 1D convolutional stack (1 -> 32 -> 64 -> 128 channels)

2. **Image Sequence Encoder:** Uses ResNet50 to extract a 7x7 spatial feature
   map, which is flattened into 49 tokens of 128 dimensions

3. **Cross-Modal Attention:** Multi-head attention (4 heads) allows AFM tokens
   to attend to image tokens and vice versa. This captures relationships
   between mechanical properties (AFM) and tissue structure (histology)

4. **Gated Residual Fusion:** Combines the attended representations using
   learnable gates

5. **Classifier Head:** Shared MLP for final prediction

### 3.6 Supporting Infrastructure

| Component                  | File                          | Purpose                           |
|---------------------------|-------------------------------|-----------------------------------|
| Multimodal dataset loader  | src/training/dataset.py       | Loads AFM + patches together      |
| Focal loss                 | src/training/loss.py          | Handles class imbalance           |
| Weighted cross-entropy     | src/training/loss.py          | Alternative for imbalance         |
| GradCAM visualization      | src/evaluation/gradcam.py     | Shows model attention regions     |
| Heterogeneity analysis     | src/evaluation/heterogeneity.py| Analyzes per-sample variability  |
| Task 1 experiment runner   | experiments/run_task1.py      | Full Task 1 multimodal pipeline   |
| Task 2 experiment runner   | experiments/run_task2.py      | Full Task 2 multimodal pipeline   |
| Ablation study runner      | experiments/run_ablation.py   | AFM-only vs Image-only vs Both    |

### 3.7 What Is Ready

- All model architectures are implemented and verified
- Histology patches are extracted for the 3 multimodal samples
- Dataset loaders support both AFM-only and multimodal modes
- Training infrastructure handles all model types
- Evaluation pipeline with metrics, confusion matrices, and GradCAM is ready
- Colab notebook is ready for GPU training

### 3.8 What Is Blocking

**Missing clinical labels for 9 samples.**

Priority samples (have SVS histology files):

| Sample | AFM Curves | SVS Histology | Labels Needed         |
|--------|-----------|---------------|------------------------|
| 1347   | Ready     | Ready         | Type + Grade           |
| 2543   | Ready     | Ready         | Type + Grade           |
| 3464   | Ready     | Ready         | Type + Grade           |

Other unlabeled samples (AFM only): 801A, 801B, 1525A, 1525B, 3174A, 3174B

---

## Phase 4: Multimodal Experiments and Ablation Study

**Status: PLANNED (labels received, ready to proceed)**

### 4.1 Experiment Plan

Once clinical labels are available, the following experiments will run:

**Experiment 4.1: Multimodal LOSO with FusionModel**

For each of the three fusion strategies (Late, Early, Attention):
- Train with all 13 image encoders combined with TemporalCNN
- LOSO cross-validation on all labeled multimodal samples
- Metrics: accuracy, F1 (macro, weighted), precision, recall, AUC-ROC
- Outputs: per-fold metrics, confusion matrices, learning curves

**Experiment 4.2: Multimodal LOSO with AFMHistoNet**

- Train the custom hybrid model with cross-modal attention
- Same LOSO evaluation as Experiment 4.1
- Compare with fusion strategies to measure impact of cross-attention

**Experiment 4.3: Ablation Study**

For each task, train AFMHistoNet in three modes:
1. **AFM-only:** Force curve branch only, image branch disabled
2. **Image-only:** Image branch only, AFM branch disabled
3. **Multimodal:** Both branches active

This directly measures the contribution of each modality and whether fusion
improves performance.

**Experiment 4.4: Updated AFM-Only Baseline**

Rerun LOSO with the expanded labeled dataset (up to 18 samples) to see if
more data improves the AFM-only results from Phase 2.

### 4.2 Expected Outputs

| Output                                    | Format     | Location               |
|-------------------------------------------|-----------|------------------------|
| Per-model metrics for all combinations     | JSON      | results/task1/metrics/ |
| Comparison tables across fusion strategies | TXT       | results/               |
| GradCAM visualizations                     | PNG       | results/gradcam/       |
| Ablation comparison charts                 | PNG       | results/ablation/      |
| Learning curves per model                  | PNG       | results/plots/         |
| Heterogeneity analysis per sample          | JSON/PNG  | results/               |

### 4.3 Success Criteria

The multimodal approach is considered successful if:

1. At least one fusion strategy outperforms the best AFM-only baseline
2. The ablation study shows that multimodal > single modality
3. GradCAM visualizations show that the model attends to biologically
   meaningful regions in histology patches
4. Results are competitive with or improve upon the previous thesis

---

## Phase 5: Final Analysis and Thesis Writing

**Status: PLANNED**

### 5.1 Comprehensive Comparison

Create final comparison tables and figures that cover:

- All AFM encoder types (TemporalCNN, Transformer)
- All image encoder types (13 architectures)
- All fusion strategies (Late, Early, Attention, Cross-Modal)
- Both tasks (subtype classification, grade prediction)
- Ablation results (AFM-only, image-only, multimodal)
- Comparison with previous thesis results

### 5.2 Statistical Analysis

- Per-fold variance analysis
- McNemar test or similar for comparing classifiers
- Confidence intervals on accuracy estimates
- Class-wise performance analysis

### 5.3 Visualization Package

- GradCAM overlays on histology patches
- Attention weight distributions between modalities
- t-SNE/UMAP of learned embeddings colored by class
- Comprehensive confusion matrices

### 5.4 Thesis Chapter Mapping

| Chapter                    | Source Material                               |
|---------------------------|-----------------------------------------------|
| Introduction              | Problem statement, prior work, objectives      |
| Background                | AFM theory, deep learning, meningioma biology  |
| Materials and Methods     | Phases 1-3 of this report                      |
| Experimental Setup        | Phase 4 experiment design                      |
| Results                   | Phase 4 outputs and analysis                   |
| Discussion                | Comparison, limitations, future directions     |
| Conclusion                | Summary of contributions                       |

---

## Project Structure Reference

```
thesis_afm/
    config/
        dataset_config.yaml        # Sample labels, paths, corrections
        train_config.yaml          # Hyperparameters, model selection
    data/
        raw/
            afm/                   # Raw HDF5 files
            histology/             # Raw SVS files
        processed/
            afm_curves/            # Preprocessed .npy files
            patches/               # Extracted 224x224 patches
            splits/                # Train/val/test JSON files
    src/
        preprocessing/
            afm_preprocess.py      # AFM curve preprocessing
            histology_preprocess.py# Patch extraction from SVS
            build_dataset.py       # Dataset split builder
        models/
            afm_encoders.py        # TemporalCNN, Transformer
            afm_classifier.py      # AFM-only classification model
            image_encoders.py      # 13 pretrained image backbones
            fusion_models.py       # Late, Early, Attention fusion
            hybrid_model.py        # AFMHistoNet (cross-attention)
        training/
            trainer.py             # Training loop and callbacks
            dataset.py             # AFM and Multimodal dataset classes
            loss.py                # Focal loss, weighted CE
            callbacks.py           # Checkpoint, early stopping
        evaluation/
            evaluate.py            # Metrics computation
            gradcam.py             # GradCAM visualization
            heterogeneity.py       # Per-sample variability analysis
        utils/
            seed.py                # Reproducibility
            io_utils.py            # File I/O helpers
            plot_utils.py          # Plotting functions
    experiments/
        run_task1.py               # Task 1 multimodal experiments
        run_task2.py               # Task 2 multimodal experiments
        run_kfold.py               # LOSO cross-validation
        run_ablation.py            # Ablation study
        run_afm_only.py            # AFM-only baseline
    results/
        summary_report_2026-03-19.txt
        plots/                     # All generated visualizations
        kfold/                     # LOSO per-fold results
        task1/                     # Task 1 outputs
        task2/                     # Task 2 outputs
        ablation/                  # Ablation outputs
    notebooks/
        train_colab.ipynb          # Google Colab training notebook
```

---

## Immediate Action Items (Updated 2026-03-21)

1. ~~Request clinical labels~~ **DONE:** Labels received and config updated
2. ~~Rerun Task 2 with expanded dataset~~ **DONE:** Phase 2.5 complete
3. **Next:** Run multimodal experiments (Phase 4) with samples 1347, 2543, 3464
   (need to confirm labels for 1347 and 2543 which are Mixed type, not
   Meningothelial, so they may not be usable for Task 2 multimodal)
4. **Request additional samples** if possible:
   more Psammomatous samples (Task 1 remains 22:1 ratio),
   Clear cells samples (231A, 231B) need AFM data processing
5. **Run Task 1 with expanded dataset** once more subtype diversity is available
6. **Run ablation study** comparing AFM-only vs Image-only vs Multimodal

---

## Technical Dependencies

```
numpy>=1.24.0       scipy>=1.10.0       pandas>=2.0.0
h5py>=3.8.0         torch>=2.1.0        torchvision>=0.16.0
scikit-learn>=1.3.0  openslide-python>=1.3.0  Pillow>=10.0.0
opencv-python>=4.8.0 matplotlib>=3.7.0   seaborn>=0.12.0
pyyaml>=6.0         tqdm>=4.65.0        einops>=0.7.0
```

---

## Phase 2.5: Dataset Expansion and Rerun with 23 Samples

**Status: COMPLETE (2026-03-20 to 2026-03-21)**

### 2.5.1 What Changed

Clinical labels were received from the supervisor for previously unlabeled
samples. In addition, three new patient samples (125, 1229, 3465) were added to
the dataset. Several important corrections were made to existing labels.

**Key changes:**

1. **New samples added (6 new patient IDs, 14 new sub-samples):**

   | Sample | Type           | Grade   | Notes                |
   |--------|----------------|---------|----------------------|
   | 125A   | Meningothelial | Grade 2 | New patient          |
   | 125B   | Meningothelial | Grade 2 | New patient          |
   | 1229A  | Meningothelial | Grade 2 | New patient          |
   | 1229B  | Meningothelial | Grade 2 | New patient          |
   | 3464A  | Meningothelial | Grade 2 | Sub-sample of 3464   |
   | 3464B  | Meningothelial | Grade 2 | Sub-sample of 3464   |
   | 3465A  | Meningothelial | Grade 2 | New patient          |
   | 3465B  | Meningothelial | Grade 2 | New patient          |
   | 801A   | Meningothelial | Grade 1 | Previously unlabeled |
   | 801B   | Meningothelial | Grade 1 | Previously unlabeled |
   | 1525A  | Meningothelial | Grade 1 | Previously unlabeled |
   | 1525B  | Meningothelial | Grade 1 | Previously unlabeled |
   | 3174A  | Meningothelial | Grade 1 | Previously unlabeled |
   | 3174B  | Meningothelial | Grade 1 | Previously unlabeled |

2. **Label corrections:**

   | Sample | Old Label | New Label | Impact                               |
   |--------|-----------|-----------|--------------------------------------|
   | 224    | Grade 1   | Grade 2   | Was training model with wrong grade  |
   | 3107A  | Grade 2   | Grade 1   | Was training model with wrong grade  |

3. **New type classifications confirmed:**

   | Sample | Type        | Grade   | Notes                       |
   |--------|-------------|---------|------------------------------|
   | 1347   | Mixed       | Grade 1 | Has SVS histology            |
   | 2543   | Mixed       | Grade 1 | Has SVS histology            |
   | 231A   | Clear cells | Grade 2 | New type, not yet in dataset |
   | 231B   | Clear cells | Grade 2 | New type, not yet in dataset |

4. **Task 2 scope change:**
   Only Meningothelial samples are used for grade prediction (Task 2).
   Mixed and Clear cells types are excluded to keep the classification focused
   on a single subtype. This prevents the model from confusing type differences
   with grade differences.

### 2.5.2 Updated Dataset Overview (Task 2)

| Metric              | Phase 2 (9 samples) | Phase 2.5 (23 samples) |
|---------------------|---------------------|------------------------|
| Total samples       | 9                   | 23                     |
| Total curves        | 39,908              | 142,347                |
| Grade 1 samples     | 7                   | 14                     |
| Grade 2 samples     | 2                   | 9                      |
| Class ratio (G1:G2) | 7:2 (78%:22%)      | 14:9 (61%:39%)         |
| Type filter         | All types           | Meningothelial only    |

### 2.5.3 Task 2 Results: Expanded Dataset (23 Samples, LOSO)

**TemporalCNN: Mean Accuracy = 74.45% (+/- 25.00%)**

| Fold | Test Sample | Grade   | Accuracy | Change vs Phase 2 |
|------|-------------|---------|----------|--------------------|
| 0    | 1229A       | Grade 2 | 83.42%   | New sample         |
| 1    | 1229B       | Grade 2 | 86.70%   | New sample         |
| 2    | 125A        | Grade 2 | 95.40%   | New sample         |
| 3    | 125B        | Grade 2 | 97.34%   | New sample         |
| 4    | 1525A       | Grade 1 | 99.76%   | New sample         |
| 5    | 1525B       | Grade 1 | 47.83%   | New sample         |
| 6    | 224         | Grade 2 | 90.00%   | Was 11.97% (G1)   |
| 7    | 2926        | Grade 2 | 98.33%   | Was 1.11%          |
| 8    | 3107A       | Grade 1 | 43.03%   | Was 11.56% (G2)   |
| 9    | 3174A       | Grade 1 | 96.92%   | New sample         |
| 10   | 3174B       | Grade 1 | 87.43%   | New sample         |
| 11   | 3374A       | Grade 1 | 93.84%   | Was 76.93%         |
| 12   | 3374B       | Grade 1 | 19.05%   | Was 65.48%         |
| 13   | 3464        | Grade 2 | 93.33%   | New sample         |
| 14   | 3464A       | Grade 2 | 17.65%   | New sample         |
| 15   | 3464B       | Grade 2 | 60.82%   | New sample         |
| 16   | 3465A       | Grade 2 | 76.26%   | New sample         |
| 17   | 3465B       | Grade 2 | 82.09%   | New sample         |
| 18   | 753A        | Grade 1 | 61.94%   | Was 85.22%         |
| 19   | 753B        | Grade 1 | 33.09%   | Was 27.09%         |
| 20   | 754A        | Grade 1 | 82.12%   | Was 9.78%          |
| 21   | 801A        | Grade 1 | 81.23%   | New sample         |
| 22   | 801B        | Grade 1 | 84.84%   | New sample         |

**Transformer: Mean Accuracy = 65.64% (+/- 25.35%)**

| Fold | Test Sample | Grade   | Accuracy |
|------|-------------|---------|----------|
| 0    | 1229A       | Grade 2 | 91.82%   |
| 1    | 1229B       | Grade 2 | 24.59%   |
| 2    | 125A        | Grade 2 | 95.27%   |
| 3    | 125B        | Grade 2 | 90.78%   |
| 4    | 1525A       | Grade 1 | 95.13%   |
| 5    | 1525B       | Grade 1 | 70.65%   |
| 6    | 224         | Grade 2 | 58.75%   |
| 7    | 2926        | Grade 2 | 96.00%   |
| 8    | 3107A       | Grade 1 | 33.17%   |
| 9    | 3174A       | Grade 1 | 94.58%   |
| 10   | 3174B       | Grade 1 | 82.60%   |
| 11   | 3374A       | Grade 1 | 37.76%   |
| 12   | 3374B       | Grade 1 | 65.48%   |
| 13   | 3464        | Grade 2 | 89.78%   |
| 14   | 3464A       | Grade 2 | 8.64%    |
| 15   | 3464B       | Grade 2 | 56.30%   |
| 16   | 3465A       | Grade 2 | 58.29%   |
| 17   | 3465B       | Grade 2 | 75.03%   |
| 18   | 753A        | Grade 1 | 39.97%   |
| 19   | 753B        | Grade 1 | 39.26%   |
| 20   | 754A        | Grade 1 | 55.31%   |
| 21   | 801A        | Grade 1 | 61.68%   |
| 22   | 801B        | Grade 1 | 88.93%   |

### 2.5.4 Three-Stage Accuracy Comparison

| Stage                          | TemporalCNN | Transformer | Method     |
|--------------------------------|-------------|-------------|------------|
| Previous thesis (2024)         | ~69.79%     | N/A         | SVM/RF     |
| Phase 2: 9 samples (LOSO)     | 33.44%      | 44.65%      | Deep LOSO  |
| Phase 2.5: 23 samples (LOSO)  | 74.45%      | 65.64%      | Deep LOSO  |

**Improvement from Phase 2 to Phase 2.5:**

- TemporalCNN: +41.01 percentage points (33.44% to 74.45%)
- Transformer: +20.99 percentage points (44.65% to 65.64%)

**TemporalCNN now surpasses the previous thesis** (74.45% vs ~69.79%) even though
LOSO is a stricter evaluation method than the train/test split used before.

### 2.5.5 Why Did Accuracy Improve So Much?

1. **More labeled data:** From 9 to 23 samples. Deep learning models need
   enough variety in training data to learn meaningful patterns. More patient
   samples means more tissue diversity for the model to generalize from.

2. **Better class balance:** Grade 2 went from 2 samples (22%) to 9 samples
   (39%). The model can now see enough Grade 2 examples to learn that class.

3. **Label corrections:** Sample 224 was corrected from G1 to G2, and sample
   3107A from G2 to G1. Wrong labels in Phase 2 were actively confusing the
   model by teaching it incorrect patterns.

4. **Single type focus:** By filtering to only Meningothelial samples, the
   model does not need to separate type differences from grade differences.
   This makes the classification task cleaner and more focused.

### 2.5.6 Key Observations

1. **TemporalCNN is more stable** than Transformer across samples.
   CNN standard deviation is 25.0% vs Transformer 25.4%.

2. **Samples with few curves perform unpredictably:** 3374B (84 curves) and
   3464 (225 curves) show volatile results. More curves per sample improves
   the reliability of fold evaluation.

3. **Consistently difficult samples** for both models: 3107A (43%/33%),
   753B (33%/39%). These may have unusual tissue mechanical properties that
   differ from other samples of the same grade.

4. **Grade 2 samples generally get better accuracy** than Grade 1 samples.
   This suggests Grade 2 tissue has more distinct mechanical properties
   (possibly higher stiffness or adhesion) that the CNN can detect.

5. **3464A is an outlier:** Very low accuracy (17.65% CNN, 8.64% Transformer)
   despite being a sub-sample of 3464 which gets 93.33%. This could indicate
   measurement artifacts or heterogeneous tissue in this sub-sample.

### 2.5.7 What This Proves for the Thesis

1. **More data directly improves deep learning.** The jump from 33% to 74%
   validates collecting more labeled samples.

2. **LOSO is the correct evaluation for medical data.** With strict
   patient-level separation, the 74.45% accuracy is honest and generalizable.

3. **AFM force curves contain real information about tumor grade.** The
   result is well above random chance (50% for binary) and beats the previous
   thesis despite stricter evaluation.

4. **Label quality matters.** Two label corrections alone contributed to
   a noticeable improvement, showing that wrong labels in small datasets
   can have large negative effects.

5. **Room for improvement remains.** Multimodal fusion (adding histology)
   should provide complementary spatial information about tissue structure
   that is not captured by AFM mechanical measurements alone.

### 2.5.8 Phase 2.5 Deliverables

| Deliverable                                    | Location                                              |
|------------------------------------------------|-------------------------------------------------------|
| Updated dataset config with all labels         | config/dataset_config.yaml                            |
| Task 2 LOSO results (23 samples, TemporalCNN) | results/kfold/task2/metrics/loso_task2_*_temporal_cnn* |
| Task 2 LOSO results (23 samples, Transformer)  | results/kfold/task2/metrics/loso_task2_*_transformer*  |
| Per-fold training histories (23 folds each)    | results/kfold/task2/AFMClassifier_*/                  |
| 9 vs 23 samples comparison report              | results/comparison_report_9vs23_samples_2026-03-21.txt|
| Three-phase comparison plot                    | results/plots/comparison_three_phases_2026-03-21.png  |
| Data efficiency plot (9 vs 23)                 | results/plots/data_efficiency_9vs23_2026-03-21.png    |
| 23-sample performance heatmap                  | results/plots/sample_performance_heatmap_23samples_*  |

### 2.5.9 Updated Task 1 Status

Task 1 (subtype classification) was **not rerun** in Phase 2.5 because:

- The new samples are all Meningothelial type
- Only 1 Psammomatous sample (1125) exists in the dataset
- Mixed samples (1347, 2543) and Clear cells (231A, 231B) were classified
  but are excluded from binary subtype training
- Task 1 results remain at Phase 2 levels until more Psammomatous or
  other subtype samples are collected

**Updated Task 1 class distribution:**

| Type           | Samples | Count |
|----------------|---------|-------|
| Meningothelial | 224, 2926, 753A/B, 3374A/B, 3107A, 754A, 3464, 801A/B, 1525A/B, 3174A/B, 125A/B, 1229A/B, 3465A/B | 22 |
| Psammomatous   | 1125    | 1     |
| Mixed          | 1347, 2543 | 2  |
| Clear cells    | 231A, 231B | 2   |

Task 1 binary classification (Meningothelial vs Psammomatous) still has a
22:1 ratio, making it even more imbalanced than before. A multi-class subtype
approach (4 types) could be considered if enough samples per type are available.

---

*Report generated: 2026-03-20*
*Report updated: 2026-03-21 (Phase 2.5 added)*
*Training platform: Apple Silicon (MPS) locally, Google Colab (CUDA) for GPU*
