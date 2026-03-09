# Evaluation

This folder contains scripts that measure and visualize model performance after training.

## Files

evaluate.py runs a trained model on the test set and computes all classification metrics. It saves the results as a JSON file and generates a confusion matrix plot. The metrics include accuracy, F1 score (macro and weighted), precision, recall, and AUC-ROC.

gradcam.py implements GradCAM visualization. It highlights the parts of a histology patch image that most influenced the model's prediction. For each test sample it saves a side-by-side image showing the original patch and the GradCAM heatmap overlay.

heterogeneity.py performs sample heterogeneity analysis. It extracts the internal embedding vectors from the trained model for each sample, averages them across curves, and computes a pairwise cosine distance matrix. The matrix is saved as a heatmap image and as a NumPy file.

## How to Use

These scripts are called at the end of each experiment script in the experiments/ folder. They are not meant to be run directly. The trained model checkpoint is loaded by the experiment script before calling the evaluation functions.

## Output File Naming

All output files include the task name, model name, mode, and date. For example:

task1_resnet50_multimodal_2026-03-17.json
confusion_matrix_task1_resnet50_multimodal_2026-03-17.png
gradcam_resnet50_multimodal_sample001_2026-03-17.png
heterogeneity_task1_resnet50_multimodal_2026-03-17.png

## Changes and Updates

The evaluate.py was updated to handle single class test sets. In LOSO cross validation, some folds have test samples from only one class, which caused classification_report to crash. The fix detects which labels are present and passes them explicitly.
