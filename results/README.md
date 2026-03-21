# Results

This folder stores all output files produced by the experiment scripts. It is organized by task.

## Structure

task1/ contains results for Task 1 (meningioma type classification). Subfolders: gradcam/, metrics/, confusion_matrix/, learning_curves/, checkpoints/.

task2/ contains results for Task 2 (outcome prediction). Same subfolder structure as task1/.

ablation/ contains results for the ablation study. Includes per-mode metrics, comparison charts, and training histories.

## File Naming

All output files include a date in YYYY-MM-DD format so that results from different runs can be compared. The model name and mode (afm_only, image_only, multimodal) are also included in each filename.

Example filenames:

- metrics/task1_resnet50_fusion_attention_multimodal_2026-03-17.json
- confusion_matrix/confusion_matrix_task1_resnet50_fusion_attention_multimodal_2026-03-17.png
- learning_curves/learning_curve_task1_resnet50_fusion_attention_2026-03-17.png
- gradcam/gradcam_resnet50_fusion_attention_multimodal_sample001_2026-03-17.png

## Notes

Checkpoint files (.pth) are not tracked by git because they are too large. If you need to share a trained model, copy the checkpoint file manually.

## Key Result Files

kfold/ contains per fold LOSO results for both 9 sample and 23 sample experiments. Results from different dataset sizes are stored separately and not overwritten.

plots/ contains all visualization charts including comparison plots, heatmaps, learning curves, confusion matrices, and data efficiency charts.

summary_report_2026-03-19.txt is the baseline report with 9 samples.

comparison_report_9vs23_samples_2026-03-21.txt compares three stages: previous thesis, 9 sample baseline, and 23 sample expanded results.

## Changes and Updates

Results from the initial 9 sample experiments are preserved in the kfold folder with dates from 2026-03-18. New results with 23 Meningothelial samples are saved with dates from 2026-03-20 and 2026-03-21. Old results are not overwritten so both can be compared.

New plots were added: three phase comparison chart, per sample heatmap for 23 samples, and data efficiency chart showing the improvement from 9 to 23 samples.
