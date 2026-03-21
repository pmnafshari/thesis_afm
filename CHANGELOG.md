# Changelog

All notable changes to this project are documented in this file.
Entries are ordered by date, newest first.


## 2026-03-21

Completed LOSO cross validation with 23 Meningothelial samples.
Task 2 results: TemporalCNN 74.45% mean accuracy, Transformer 65.64%.
This is a major improvement over the 9 sample baseline (33.44% and 44.65%).
Generated comparison report and visualization plots.


## 2026-03-20

Received new clinical labels from supervisor for all samples.
Dataset expanded from 9 to 23 Meningothelial samples (142,347 curves).

Label corrections applied:
  Sample 224 changed from Grade 1 to Grade 2.
  Sample 3107A changed from Grade 2 to Grade 1.

Non Meningothelial samples excluded from active training:
  1125 (Psammomatous), 1347 and 2543 (Mixed fibrous meningothelial),
  231A and 231B (Clearcells). Task 1 code kept for future use.

Preprocessed 14 new samples from raw h5 to npy format.
Regenerated dataset splits for 23 sample LOSO.
Changed batch size from 32 to 128 for faster training.
Changed max epochs from 100 to 20 with patience 5 (small dataset
does not need many epochs).


## 2026-03-19

Generated baseline summary report and visualization plots for the
9 sample LOSO results. Plots include learning curves, confusion
matrices, per fold accuracy bars, dataset distribution, and
sample performance heatmap.

Created Google Colab notebook (notebooks/train_colab.ipynb) to
allow training on GPU. The notebook mounts Google Drive, installs
dependencies, runs LOSO, and copies results back to Drive.


## 2026-03-18

Ran first AFM only experiments with 9 labeled samples using a
fixed train/test split. Results were not meaningful because the
test set contained only one class.

Switched to LOSO (Leave One Sample Out) cross validation.
This is the correct evaluation method for small medical datasets
because it ensures the test sample is completely unseen.

LOSO results with 9 samples:
  Task 1 (Type): TemporalCNN 74.95%, Transformer 47.60%
  Task 2 (Grade): TemporalCNN 33.44%, Transformer 44.65%

Fixed Transformer positional encoding bug. The positional encoding
buffer was created with max length equal to the number of segments
(32) but after adding the CLS token the sequence length is 33.
Changed to num segments + 1.

Fixed shared memory error on macOS. The PyTorch DataLoader with
num workers > 0 caused torch shm manager to fail. Set num workers
to 0 for macOS compatibility.

Extracted 1500 histology patches from 3 SVS files (samples 1347,
2543, 3464). Each slide produced 500 patches at 224x224 pixels
and 20x magnification.


## 2026-03-17

Project initialized. Created the full project structure with
modular scripts for preprocessing, model definition, training,
and evaluation.

Preprocessed all 18 raw samples from h5 format to npy format.
Each force curve is trimmed to 300 nN, resampled to 512 points,
and only the retract segment is kept.

Spring constant corrections applied for samples 3374A, 3374B
(1.586 N/m) and 753A (1.835 N/m, setpoint 327.68 nN).

Implemented two AFM encoder models:
  TemporalCNN (multi scale 1D convolution with kernel sizes 3, 7, 15)
  Transformer (32 segment tokenization with CLS token and self attention)

Implemented multimodal fusion models:
  FusionModel (late, early, and attention fusion strategies)
  AFMHistoNet (custom cross modal attention architecture)

Built training infrastructure with focal loss, cosine annealing
scheduler, early stopping, and checkpoint saving.
