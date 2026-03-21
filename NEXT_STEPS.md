# Next Steps: When Labels Arrive

## What you need from the supervisor

For samples: 1347, 2543, 3464, 801A, 801B, 1525A, 1525B, 3174A, 3174B

1. Meningioma subtype (Meningothelial or Psammomatous)
2. WHO Grade (Grade 1, 2, or 3)

Priority: 1347, 2543, 3464 (these have SVS histology files for multimodal training)

## When you receive the labels

### Step 1: Update the config file

Open `config/dataset_config.yaml` and fill in the labels:

```yaml
task1_labels:
  "1347":  0   # or 1 for Psammomatous
  "2543":  0
  "3464":  0
  # ... same for other samples

task2_labels:
  "1347":  0   # or 1 for Grade 2
  "2543":  0
  "3464":  0
  # ... same for other samples
```

### Step 2: Rebuild splits and rerun AFM-only LOSO

Run: `python experiments/run_kfold.py`

### Step 3: Run multimodal experiments

Samples 1347, 2543, 3464 have both AFM curves and SVS patches ready.
Patches are already extracted in `data/processed/patches/`.

Run: `python experiments/run_task1.py` and `python experiments/run_task2.py`

### Step 4: Run ablation study

Compare: AFM-only vs Image-only vs Multimodal

Run: `python experiments/run_ablation.py`

## Current status

- AFM preprocessing: done (all 18 samples)
- SVS patch extraction: done (1347, 2543, 3464 = 1500 patches)
- AFM-only LOSO baseline: done (results in results/kfold/)
- Multimodal pipeline: verified and ready
- Models available: TemporalCNN, Transformer, FusionModel (3 strategies), AFMHistoNet

## Files generated so far

- `results/summary_report_2026-03-19.txt` - full baseline report
- `results/plots/` - all visualizations (bar charts, learning curves, confusion matrices, heatmaps)
- `results/kfold/` - per-fold metrics and checkpoints
