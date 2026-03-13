# Experiments

This folder contains the entry point scripts for running experiments. Each script trains and evaluates a set of models and saves all results to the results/ folder.

## Scripts

run_task1.py runs all models on Task 1 (binary meningioma type classification). It trains each configured image encoder paired with the AFM encoder using the attention fusion strategy, then trains the custom AFMHistoNet model. For each model it saves metrics, confusion matrix, and learning curves.

run_task2.py runs the same set of models on Task 2 (multi-class outcome prediction). It is the same structure as run_task1.py but uses 3 output classes.

run_ablation.py runs the ablation study. It trains AFMHistoNet three times per task: once with AFM data only, once with histology image data only, and once with both modalities. This measures the contribution of each data type.

## How to Run

Run each script from the project root directory so that Python can find the src/ package:

```
python experiments/run_task1.py
python experiments/run_task2.py
python experiments/run_ablation.py
```

## Prerequisites

You must run the preprocessing scripts before running experiments. See src/preprocessing/README.md for instructions.

## Configuration

All experiment settings (model list, number of epochs, optimizer, etc.) are read from config/train_config.yaml. Labels and data paths come from config/dataset_config.yaml. Change these files to modify the experiment without editing the scripts.

## Changes and Updates

run_kfold.py was added as the main experiment script for LOSO cross validation. It supports skipping completed folds by checking if result JSON files already exist. This allows stopping and resuming training without losing progress. run_remaining.py was a temporary script used to resume experiments after the first run and has been replaced by the skip logic in run_kfold.py.
