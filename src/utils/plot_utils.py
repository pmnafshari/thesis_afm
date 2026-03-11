"""
Visualization utilities.

Functions for generating publication-quality plots:
  - Learning curves (training and validation loss/accuracy)
  - Confusion matrix heatmap
  - Model comparison bar chart
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


# Use a clean style for all plots
plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False
})


def plot_learning_curves(
    history: list,
    save_path: str,
    title: str = "Learning Curves"
):
    """
    Plot training and validation loss and accuracy over epochs.

    Args:
        history:   list of dicts, each with keys: epoch, train_loss,
                   val_loss, train_accuracy, val_accuracy
        save_path: output file path
        title:     figure title
    """
    epochs = [entry["epoch"] for entry in history]
    train_loss = [entry.get("train_loss", None) for entry in history]
    val_loss = [entry.get("val_loss", None) for entry in history]
    train_acc = [entry.get("train_accuracy", None) for entry in history]
    val_acc = [entry.get("val_accuracy", None) for entry in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Loss subplot
    if any(v is not None for v in train_loss):
        ax1.plot(epochs, train_loss, label="Train Loss", color="#2196F3")
    if any(v is not None for v in val_loss):
        ax1.plot(epochs, val_loss, label="Val Loss", color="#F44336", linestyle="--")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy subplot
    if any(v is not None for v in train_acc):
        ax2.plot(epochs, train_acc, label="Train Accuracy", color="#4CAF50")
    if any(v is not None for v in val_acc):
        ax2.plot(epochs, val_acc, label="Val Accuracy", color="#FF9800", linestyle="--")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=13, y=1.02)
    plt.tight_layout()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list = None,
    title: str = "Confusion Matrix",
    save_path: str = None,
    normalize: bool = True
):
    """
    Plot and optionally save a confusion matrix heatmap.

    Args:
        cm:           (N, N) integer confusion matrix
        class_names:  list of class label strings
        title:        plot title
        save_path:    if provided, save the figure to this path
        normalize:    if True, show percentages instead of raw counts
    """
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1, row_sums)
        cm_plot = cm.astype(float) / row_sums
        fmt = ".2f"
        cbar_label = "Fraction"
    else:
        cm_plot = cm
        fmt = "d"
        cbar_label = "Count"

    if class_names is None:
        class_names = [str(i) for i in range(cm.shape[0])]

    fig, ax = plt.subplots(figsize=(max(6, len(class_names) * 1.5), max(5, len(class_names) * 1.3)))

    sns.heatmap(
        cm_plot,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        cbar_kws={"label": cbar_label}
    )

    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_model_comparison(
    results: dict,
    metric: str = "f1_macro",
    title: str = "Model Comparison",
    save_path: str = None
):
    """
    Bar chart comparing multiple models on a single metric.

    Args:
        results:   dict mapping model_name -> metrics_dict
        metric:    name of the metric to compare
        title:     plot title
        save_path: output file path
    """
    model_names = list(results.keys())
    values = [results[m].get(metric, 0) for m in model_names]

    # Sort by value descending
    sorted_pairs = sorted(zip(values, model_names), reverse=True)
    values, model_names = zip(*sorted_pairs)

    fig, ax = plt.subplots(figsize=(max(8, len(model_names) * 0.8), 5))

    colors = ["#2196F3" if v == max(values) else "#90CAF9" for v in values]
    bars = ax.barh(model_names, values, color=colors, edgecolor="none")

    # Add value labels
    for bar, val in zip(bars, values):
        ax.text(
            val + 0.005, bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}", va="center", fontsize=10
        )

    ax.set_xlabel(metric.replace("_", " ").title())
    ax.set_title(title)
    ax.set_xlim(0, min(1.05, max(values) + 0.1))
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
    plt.close()
