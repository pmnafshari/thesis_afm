"""
Experiment: Task 1 - Meningioma Type Classification (Binary)

This script trains and evaluates all configured models on Task 1.
For each model it runs:
  1. Training with the multimodal fusion strategy
  2. Evaluation on the test set (metrics, confusion matrix, GradCAM)
  3. Heterogeneity analysis

Run from the project root:
    python experiments/run_task1.py
"""

import sys
import os
import torch
import yaml
from pathlib import Path
from torch.utils.data import DataLoader
from datetime import date

# Add project root to Python path so src/ imports work
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.seed import set_global_seed
from src.utils.io_utils import find_latest_split, load_split, save_json, make_output_filename
from src.utils.plot_utils import plot_learning_curves, plot_model_comparison
from src.training.dataset import MultimodalDataset
from src.training.trainer import Trainer, build_optimizer, build_scheduler
from src.training.loss import build_loss
from src.models.fusion_models import build_fusion_model
from src.models.hybrid_model import AFMHistoNet
from src.evaluation.evaluate import evaluate_model
from src.evaluation.gradcam import run_gradcam_on_test_set
from src.evaluation.heterogeneity import run_heterogeneity_analysis


TASK = "task1"
NUM_CLASSES = 2
CLASS_NAMES = ["Type_A", "Type_B"]


def load_configs():
    """Load both configuration files."""
    with open("config/dataset_config.yaml") as f:
        data_cfg = yaml.safe_load(f)
    with open("config/train_config.yaml") as f:
        train_cfg = yaml.safe_load(f)
    return data_cfg, train_cfg


def build_dataloaders(data_cfg, train_cfg, modality="multimodal"):
    """Create train, val, and test data loaders."""
    splits_dir = data_cfg["paths"]["splits"]

    train_records = load_split(
        find_latest_split(splits_dir, TASK, modality, "train")
    )
    val_records = load_split(
        find_latest_split(splits_dir, TASK, modality, "val")
    )
    test_records = load_split(
        find_latest_split(splits_dir, TASK, modality, "test")
    )

    batch_size = train_cfg["training"]["batch_size"]
    num_workers = train_cfg["training"]["num_workers"]

    train_ds = MultimodalDataset(train_records, augment=True)
    val_ds = MultimodalDataset(val_records, deterministic=True)
    test_ds = MultimodalDataset(test_records, deterministic=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size,
                            shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size,
                             shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader


def train_and_evaluate(
    model,
    model_name: str,
    train_loader,
    val_loader,
    test_loader,
    train_cfg,
    device: str,
    results_dir: str
):
    """Run the full training and evaluation cycle for one model."""
    today = date.today().isoformat()
    print(f"\n{'='*60}")
    print(f"Model: {model_name}")
    print(f"{'='*60}")

    # Collect training labels for loss function
    train_labels = [batch["label"].tolist() for batch in train_loader]
    train_labels_flat = [l for batch in train_labels for l in batch]

    optimizer = build_optimizer(model, train_cfg["optimizer"])
    scheduler = build_scheduler(
        optimizer, train_cfg["scheduler"], train_cfg["training"]["num_epochs"]
    )
    loss_fn = build_loss(train_cfg["loss"], train_labels_flat, NUM_CLASSES)

    checkpoint_dir = f"{results_dir}/{TASK}/checkpoints"
    history_path = (
        f"{results_dir}/{TASK}/learning_curves/"
        f"history_{TASK}_{model_name}_{today}.json"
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

    result = trainer.fit(train_loader, val_loader)

    # Plot learning curves
    lc_path = (
        f"{results_dir}/{TASK}/learning_curves/"
        f"learning_curve_{TASK}_{model_name}_{today}.png"
    )
    plot_learning_curves(
        result["history"],
        save_path=lc_path,
        title=f"Learning Curves: {model_name} ({TASK})"
    )

    # Load the best checkpoint before evaluation
    trainer.checkpoint.load_best(model, device=device)

    # Evaluate on test set
    metrics = evaluate_model(
        model=model,
        test_loader=test_loader,
        device=device,
        num_classes=NUM_CLASSES,
        task_name=TASK,
        model_name=model_name,
        results_dir=results_dir,
        class_names=CLASS_NAMES,
        mode="multimodal"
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

    print(f"Task: {TASK} | Device: {device}")
    print(f"Results will be saved to: {results_dir}/{TASK}/")

    # Build data loaders
    train_loader, val_loader, test_loader = build_dataloaders(
        data_cfg, train_cfg, modality="multimodal"
    )

    image_encoders = train_cfg["image_encoders"]
    fusion_strategy = train_cfg["fusion_strategy"]
    afm_encoder = train_cfg["afm_encoder"]
    embed_dim = 256

    all_results = {}

    # Train all standard fusion models
    for encoder_name in image_encoders:
        model_name = f"{encoder_name}_fusion_{fusion_strategy}"

        model = build_fusion_model(
            strategy=fusion_strategy,
            num_classes=NUM_CLASSES,
            afm_encoder_type=afm_encoder,
            image_encoder_name=encoder_name,
            embed_dim=embed_dim
        )

        metrics = train_and_evaluate(
            model=model,
            model_name=model_name,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            train_cfg=train_cfg,
            device=device,
            results_dir=results_dir
        )
        all_results[model_name] = metrics

    # Train the custom AFMHistoNet model
    hybrid_cfg = train_cfg["hybrid_model"]
    hybrid_model = AFMHistoNet(
        num_classes=NUM_CLASSES,
        backbone_name=hybrid_cfg["image_encoder"],
        feature_dim=hybrid_cfg["cross_attention_dim"] // 2,
        num_heads=hybrid_cfg["cross_attention_heads"],
        classifier_hidden=hybrid_cfg["classifier_hidden"],
        dropout=hybrid_cfg["dropout"]
    )

    hybrid_metrics = train_and_evaluate(
        model=hybrid_model,
        model_name="AFMHistoNet",
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        train_cfg=train_cfg,
        device=device,
        results_dir=results_dir
    )
    all_results["AFMHistoNet"] = hybrid_metrics

    # Save comparison chart
    today = date.today().isoformat()
    comparison_path = f"{results_dir}/{TASK}/metrics/model_comparison_{TASK}_{today}.png"
    plot_model_comparison(
        all_results,
        metric="f1_macro",
        title=f"Model Comparison: {TASK} (F1 Macro)",
        save_path=comparison_path
    )

    # Save all results to a single summary JSON
    summary_path = f"{results_dir}/{TASK}/metrics/summary_{TASK}_{today}.json"
    save_json(all_results, summary_path)

    print(f"\nAll experiments complete.")
    print(f"Summary saved to: {summary_path}")
    print(f"Comparison chart saved to: {comparison_path}")


if __name__ == "__main__":
    main()
