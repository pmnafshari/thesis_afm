"""
Experiment: AFM-only classification (Task 1 and Task 2).

Trains and evaluates AFM-only models on all labeled samples.
This is the baseline experiment before multimodal data is available.

Models trained:
  - TemporalCNN classifier
  - Transformer encoder classifier

For each model x task:
  - Training with early stopping
  - Test set evaluation (accuracy, F1, AUC-ROC, confusion matrix)
  - Learning curve plot
  - Sample heterogeneity heatmap

Run from the project root:
    python experiments/run_afm_only.py
"""

import sys
import torch
import yaml
import json
from pathlib import Path
from torch.utils.data import DataLoader
from datetime import date

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.seed import set_global_seed
from src.utils.io_utils import find_latest_split, load_split, save_json
from src.utils.plot_utils import plot_learning_curves, plot_model_comparison
from src.training.dataset import AFMDataset
from src.training.trainer import Trainer, build_optimizer, build_scheduler
from src.training.loss import build_loss
from src.models.afm_classifier import AFMClassifier
from src.evaluation.evaluate import evaluate_model
from src.evaluation.heterogeneity import run_heterogeneity_analysis


TASKS = [
    {
        "name": "task1",
        "num_classes": 2,
        "class_names": ["Meningothelial", "Psammomatous"]
    },
    {
        "name": "task2",
        "num_classes": 2,
        "class_names": ["Grade_1_Benign", "Grade_2_Atypical"]
    }
]

ENCODERS = ["temporal_cnn", "transformer"]


def load_configs():
    with open("config/dataset_config.yaml") as f:
        data_cfg = yaml.safe_load(f)
    with open("config/train_config.yaml") as f:
        train_cfg = yaml.safe_load(f)
    return data_cfg, train_cfg


def build_dataloaders(data_cfg, train_cfg, task_name):
    splits_dir = data_cfg["paths"]["splits"]
    batch_size = train_cfg["training"]["batch_size"]
    num_workers = train_cfg["training"]["num_workers"]

    train_records = load_split(find_latest_split(splits_dir, task_name, "afm", "train"))
    val_records   = load_split(find_latest_split(splits_dir, task_name, "afm", "val"))
    test_records  = load_split(find_latest_split(splits_dir, task_name, "afm", "test"))

    train_loader = DataLoader(AFMDataset(train_records),
                              batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader   = DataLoader(AFMDataset(val_records),
                              batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader  = DataLoader(AFMDataset(test_records),
                              batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader


def train_and_evaluate(model, model_name, train_loader, val_loader,
                       test_loader, train_cfg, task, device, results_dir):
    today = date.today().isoformat()
    task_name = task["name"]
    num_classes = task["num_classes"]
    class_names = task["class_names"]

    print(f"\n{'='*60}")
    print(f"  Task: {task_name}  |  Model: {model_name}")
    print(f"{'='*60}")

    train_labels = [l for batch in train_loader for l in batch["label"].tolist()]

    optimizer = build_optimizer(model, train_cfg["optimizer"])
    scheduler = build_scheduler(optimizer, train_cfg["scheduler"],
                                train_cfg["training"]["num_epochs"])
    loss_fn   = build_loss(train_cfg["loss"], train_labels, num_classes)

    checkpoint_dir = f"{results_dir}/{task_name}/checkpoints"
    history_path   = (f"{results_dir}/{task_name}/learning_curves/"
                      f"history_{task_name}_{model_name}_{today}.json")

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        device=device,
        checkpoint_dir=checkpoint_dir,
        history_path=history_path,
        max_epochs=train_cfg["training"]["num_epochs"],
        patience=train_cfg["training"]["early_stopping_patience"],
        scheduler=scheduler,
        log_interval=train_cfg["output"]["log_interval"]
    )

    result = trainer.fit(train_loader, val_loader)

    lc_path = (f"{results_dir}/{task_name}/learning_curves/"
               f"learning_curve_{task_name}_{model_name}_{today}.png")
    plot_learning_curves(result["history"], save_path=lc_path,
                         title=f"{model_name} | {task_name}")

    trainer.checkpoint.load_best(model, device=device)

    metrics = evaluate_model(
        model=model,
        test_loader=test_loader,
        device=device,
        num_classes=num_classes,
        task_name=task_name,
        model_name=model_name,
        results_dir=results_dir,
        class_names=class_names,
        mode="afm_only"
    )

    # Heterogeneity analysis
    run_heterogeneity_analysis(
        model=model,
        loader=test_loader,
        device=device,
        task_name=task_name,
        model_name=model_name,
        results_dir=results_dir,
        mode="afm_only"
    )

    return metrics


def main():
    data_cfg, train_cfg = load_configs()
    set_global_seed(train_cfg["training"]["seed"])

    device = train_cfg["training"]["device"]
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, using CPU.")
        device = "cpu"

    results_dir = train_cfg["output"]["results_dir"]
    today = date.today().isoformat()

    print(f"AFM-only experiments | Device: {device} | Date: {today}")
    print(f"Tasks:   {[t['name'] for t in TASKS]}")
    print(f"Encoders: {ENCODERS}")

    for task in TASKS:
        task_name = task["name"]
        num_classes = task["num_classes"]
        all_results = {}

        train_loader, val_loader, test_loader = build_dataloaders(
            data_cfg, train_cfg, task_name
        )

        for encoder_type in ENCODERS:
            model_name = f"AFMClassifier_{encoder_type}"

            model = AFMClassifier(
                num_classes=num_classes,
                encoder_type=encoder_type,
                embed_dim=256,
                hidden_dim=128,
                dropout=0.4
            )

            metrics = train_and_evaluate(
                model=model,
                model_name=model_name,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                train_cfg=train_cfg,
                task=task,
                device=device,
                results_dir=results_dir
            )
            all_results[model_name] = metrics

        # Comparison chart
        comparison_path = (f"{results_dir}/{task_name}/metrics/"
                           f"afm_only_comparison_{task_name}_{today}.png")
        plot_model_comparison(
            all_results, metric="f1_macro",
            title=f"AFM-only Model Comparison: {task_name}",
            save_path=comparison_path
        )

        summary_path = (f"{results_dir}/{task_name}/metrics/"
                        f"afm_only_summary_{task_name}_{today}.json")
        save_json(all_results, summary_path)
        print(f"\nSummary saved: {summary_path}")

    print("\nAll AFM-only experiments complete.")


if __name__ == "__main__":
    main()
