"""
Experiment: Ablation Study

This script trains three versions of the AFMHistoNet model:
  1. AFM-only: uses only the force curve branch
  2. Image-only: uses only the histology image branch
  3. Multimodal: uses both branches (cross-modal attention)

The goal is to measure the contribution of each modality to
the final performance on both Task 1 and Task 2.

Results are saved as a comparison table and bar chart.

Run from the project root:
    python experiments/run_ablation.py
"""

import sys
import torch
import yaml
from pathlib import Path
from torch.utils.data import DataLoader
from datetime import date

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.seed import set_global_seed
from src.utils.io_utils import find_latest_split, load_split, save_json
from src.utils.plot_utils import plot_model_comparison
from src.training.dataset import AFMDataset, MultimodalDataset
from src.training.trainer import Trainer, build_optimizer, build_scheduler
from src.training.loss import build_loss
from src.models.hybrid_model import AFMHistoNet
from src.evaluation.evaluate import evaluate_model


TASKS = [
    ("task1", 2, ["Type_A", "Type_B"]),
    ("task2", 3, ["Grade_1_Benign", "Grade_2_Atypical", "Grade_3_Malignant"])
]

ABLATION_MODES = ["afm_only", "image_only", "multimodal"]


def load_configs():
    with open("config/dataset_config.yaml") as f:
        data_cfg = yaml.safe_load(f)
    with open("config/train_config.yaml") as f:
        train_cfg = yaml.safe_load(f)
    return data_cfg, train_cfg


def build_dataloaders_afm(data_cfg, train_cfg, task):
    """Build AFM-only data loaders (all samples, no SVS restriction)."""
    splits_dir = data_cfg["paths"]["splits"]
    batch_size = train_cfg["training"]["batch_size"]
    num_workers = train_cfg["training"]["num_workers"]

    train_records = load_split(find_latest_split(splits_dir, task, "afm", "train"))
    val_records = load_split(find_latest_split(splits_dir, task, "afm", "val"))
    test_records = load_split(find_latest_split(splits_dir, task, "afm", "test"))

    train_loader = DataLoader(AFMDataset(train_records),
                              batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(AFMDataset(val_records),
                            batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(AFMDataset(test_records),
                             batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader


def build_dataloaders_multimodal(data_cfg, train_cfg, task):
    """Build multimodal data loaders (SVS samples only)."""
    splits_dir = data_cfg["paths"]["splits"]
    batch_size = train_cfg["training"]["batch_size"]
    num_workers = train_cfg["training"]["num_workers"]

    train_records = load_split(find_latest_split(splits_dir, task, "multimodal", "train"))
    val_records = load_split(find_latest_split(splits_dir, task, "multimodal", "val"))
    test_records = load_split(find_latest_split(splits_dir, task, "multimodal", "test"))

    train_loader = DataLoader(MultimodalDataset(train_records, augment=True),
                              batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(MultimodalDataset(val_records, deterministic=True),
                            batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(MultimodalDataset(test_records, deterministic=True),
                             batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader


def run_one_ablation(
    mode: str,
    task: str,
    num_classes: int,
    class_names: list,
    data_cfg,
    train_cfg,
    device: str,
    results_dir: str
) -> dict:
    """
    Train and evaluate AFMHistoNet in one ablation mode.

    mode: "afm_only", "image_only", or "multimodal"
    """
    today = date.today().isoformat()
    print(f"\n  Ablation: {mode} | {task}")

    # Choose the correct data loaders
    if mode == "afm_only":
        train_loader, val_loader, test_loader = build_dataloaders_afm(
            data_cfg, train_cfg, task
        )
    else:
        # image_only and multimodal both need the multimodal dataset
        train_loader, val_loader, test_loader = build_dataloaders_multimodal(
            data_cfg, train_cfg, task
        )

    hybrid_cfg = train_cfg["hybrid_model"]
    model = AFMHistoNet(
        num_classes=num_classes,
        backbone_name=hybrid_cfg["image_encoder"],
        feature_dim=hybrid_cfg["cross_attention_dim"] // 2,
        num_heads=hybrid_cfg["cross_attention_heads"],
        classifier_hidden=hybrid_cfg["classifier_hidden"],
        dropout=hybrid_cfg["dropout"]
    )

    train_labels = [batch["label"].tolist() for batch in train_loader]
    train_labels_flat = [l for batch in train_labels for l in batch]

    optimizer = build_optimizer(model, train_cfg["optimizer"])
    scheduler = build_scheduler(
        optimizer, train_cfg["scheduler"], train_cfg["training"]["num_epochs"]
    )
    loss_fn = build_loss(train_cfg["loss"], train_labels_flat, num_classes)

    model_id = f"AFMHistoNet_{mode}"
    checkpoint_dir = f"{results_dir}/ablation/checkpoints"
    history_path = (
        f"{results_dir}/ablation/"
        f"history_{task}_{model_id}_{today}.json"
    )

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

    trainer.fit(train_loader, val_loader)
    trainer.checkpoint.load_best(model, device=device)

    metrics = evaluate_model(
        model=model,
        test_loader=test_loader,
        device=device,
        num_classes=num_classes,
        task_name=f"ablation_{task}",
        model_name=model_id,
        results_dir=results_dir,
        class_names=class_names,
        mode=mode
    )

    return metrics


def main():
    data_cfg, train_cfg = load_configs()
    set_global_seed(train_cfg["training"]["seed"])

    device = train_cfg["training"]["device"]
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU.")
        device = "cpu"

    results_dir = train_cfg["output"]["results_dir"]
    today = date.today().isoformat()

    print("Ablation Study")
    print(f"Device: {device}")
    print(f"Modes: {ABLATION_MODES}")
    print(f"Tasks: {[t[0] for t in TASKS]}")

    all_results = {}

    for task, num_classes, class_names in TASKS:
        task_results = {}

        for mode in ABLATION_MODES:
            key = f"AFMHistoNet_{mode}"
            metrics = run_one_ablation(
                mode=mode,
                task=task,
                num_classes=num_classes,
                class_names=class_names,
                data_cfg=data_cfg,
                train_cfg=train_cfg,
                device=device,
                results_dir=results_dir
            )
            task_results[key] = metrics

        all_results[task] = task_results

        # Save comparison chart per task
        comparison_path = (
            f"{results_dir}/ablation/"
            f"ablation_comparison_{task}_{today}.png"
        )
        plot_model_comparison(
            task_results,
            metric="f1_macro",
            title=f"Ablation Study: {task} (F1 Macro)",
            save_path=comparison_path
        )

    # Save full ablation summary
    summary_path = f"{results_dir}/ablation/ablation_summary_{today}.json"
    save_json(all_results, summary_path)

    print(f"\nAblation study complete.")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
