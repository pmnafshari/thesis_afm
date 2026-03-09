"""
Model evaluation.

This script loads a trained model checkpoint, runs it on the test set,
computes all classification metrics, and saves the results to disk.

Metrics computed:
  Accuracy, F1 (macro and weighted), Precision, Recall, AUC-ROC,
  Confusion Matrix

Output files are saved in results/<task>/metrics/ and results/<task>/confusion_matrix/
with the date included in the filename.
"""

import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from datetime import date
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from src.utils.io_utils import save_metrics, save_json
from src.utils.plot_utils import plot_confusion_matrix


def run_inference(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    mode: str = "multimodal"
) -> tuple:
    """
    Run the model on a data loader and collect predictions and true labels.

    Returns:
        all_preds:   (N,) integer predicted class indices
        all_probs:   (N, num_classes) softmax probabilities
        all_labels:  (N,) integer true labels
    """
    model.eval()
    all_preds = []
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            labels = batch["label"].to(device)

            model_kwargs = {}
            if "afm" in batch:
                model_kwargs["afm"] = batch["afm"].to(device)
            if "image" in batch:
                model_kwargs["image"] = batch["image"].to(device)
            model_kwargs["mode"] = mode

            output = model(**model_kwargs)
            logits = output["logits"]

            probs = torch.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)

            all_preds.append(preds.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    all_preds = np.concatenate(all_preds)
    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)

    return all_preds, all_probs, all_labels


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    num_classes: int,
    class_names: list = None
) -> dict:
    """
    Compute all classification metrics from predictions.

    Args:
        y_true:       true integer labels
        y_pred:       predicted integer labels
        y_prob:       predicted softmax probabilities (N, num_classes)
        num_classes:  total number of classes
        class_names:  list of class name strings (optional, for the report)

    Returns dict with all metric values.
    """
    metrics = {}

    metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
    metrics["f1_macro"] = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    metrics["f1_weighted"] = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    metrics["precision_macro"] = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    metrics["recall_macro"] = float(recall_score(y_true, y_pred, average="macro", zero_division=0))

    # AUC-ROC: binary or multi-class OVR
    try:
        if num_classes == 2:
            metrics["auc_roc"] = float(roc_auc_score(y_true, y_prob[:, 1]))
        else:
            metrics["auc_roc"] = float(
                roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
            )
    except ValueError as e:
        print(f"  Warning: AUC-ROC could not be computed: {e}")
        metrics["auc_roc"] = None

    # Confusion matrix as nested list for JSON serialization
    cm = confusion_matrix(y_true, y_pred)
    metrics["confusion_matrix"] = cm.tolist()

    # Full per-class report as a string
    present_labels = sorted(set(y_true) | set(y_pred))
    present_names = [class_names[i] for i in present_labels if i < len(class_names)]
    metrics["classification_report"] = classification_report(
        y_true, y_pred,
        labels=present_labels,
        target_names=present_names,
        zero_division=0
    )

    return metrics


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    device: str,
    num_classes: int,
    task_name: str,
    model_name: str,
    results_dir: str,
    class_names: list = None,
    mode: str = "multimodal"
):
    """
    Full evaluation pipeline for one model.

    Runs inference, computes metrics, saves the metrics JSON,
    and generates the confusion matrix plot.
    """
    today = date.today().isoformat()
    results_path = Path(results_dir)
    metrics_dir = results_path / task_name / "metrics"
    cm_dir = results_path / task_name / "confusion_matrix"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    cm_dir.mkdir(parents=True, exist_ok=True)

    print(f"Evaluating {model_name} on {task_name} ({mode} mode)...")

    # Run inference
    y_pred, y_prob, y_true = run_inference(model, test_loader, device, mode)

    # Compute metrics
    metrics = compute_metrics(y_true, y_pred, y_prob, num_classes, class_names)

    # Print summary
    print(f"  Accuracy:    {metrics['accuracy']:.4f}")
    print(f"  F1 (macro):  {metrics['f1_macro']:.4f}")
    print(f"  AUC-ROC:     {metrics.get('auc_roc', 'N/A')}")
    print(metrics["classification_report"])

    # Save metrics to JSON
    safe_model_name = model_name.replace("/", "_")
    metrics_filename = f"{task_name}_{safe_model_name}_{mode}_{today}.json"
    metrics_path = metrics_dir / metrics_filename

    # Remove the full report from JSON (keep it in the print output)
    metrics_to_save = {k: v for k, v in metrics.items() if k != "classification_report"}
    metrics_to_save["model"] = model_name
    metrics_to_save["task"] = task_name
    metrics_to_save["mode"] = mode
    metrics_to_save["date"] = today
    metrics_to_save["num_test_samples"] = int(len(y_true))

    save_json(metrics_to_save, metrics_path)
    print(f"  Metrics saved to: {metrics_path}")

    # Save confusion matrix plot
    cm_array = np.array(metrics["confusion_matrix"])
    cm_plot_path = cm_dir / f"confusion_matrix_{task_name}_{safe_model_name}_{mode}_{today}.png"
    plot_confusion_matrix(
        cm=cm_array,
        class_names=class_names,
        title=f"Confusion Matrix: {model_name} ({task_name})",
        save_path=str(cm_plot_path)
    )
    print(f"  Confusion matrix saved to: {cm_plot_path}")

    return metrics
