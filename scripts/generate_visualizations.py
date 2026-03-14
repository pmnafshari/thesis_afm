"""
Generate all thesis visualizations from LOSO results.

Outputs:
    - Learning curves (train/val loss and accuracy per fold)
    - Aggregated confusion matrices
    - Sample-level heterogeneity heatmap
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import date

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
KFOLD = RESULTS / "kfold"
PLOTS = RESULTS / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)
TODAY = str(date.today())

SAMPLE_ORDER = ["1125", "224", "2926", "3107A", "3374A", "3374B", "753A", "753B", "754A"]

SAMPLE_INFO = {
    "1125":  {"type": "Psamm", "grade": "G1"},
    "224":   {"type": "Mening", "grade": "G1"},
    "2926":  {"type": "Mening", "grade": "G2"},
    "3107A": {"type": "Mening", "grade": "G2"},
    "3374A": {"type": "Mening", "grade": "G1"},
    "3374B": {"type": "Mening", "grade": "G1"},
    "753A":  {"type": "Mening", "grade": "G1"},
    "753B":  {"type": "Mening", "grade": "G1"},
    "754A":  {"type": "Mening", "grade": "G1"},
}


def load_histories(task, model):
    """Load training history for all folds."""
    d = KFOLD / task / model
    histories = {}
    for i, sid in enumerate(SAMPLE_ORDER):
        files = sorted(d.glob(f"history_fold{i:02d}_{sid}_*.json"))
        if files:
            with open(files[-1]) as f:
                histories[sid] = json.load(f)
    return histories


def load_fold_metrics(task, model):
    """Load per-fold evaluation metrics."""
    d = KFOLD / task / "metrics"
    metrics = {}
    for i, sid in enumerate(SAMPLE_ORDER):
        files = sorted(d.glob(f"{task}_{model}_fold{i:02d}_afm_only_*.json"))
        if files:
            with open(files[-1]) as f:
                metrics[sid] = json.load(f)
    return metrics


# -------------------------------------------------------
# 1. Learning curves grid
# -------------------------------------------------------

def plot_learning_curves_grid(task, model, task_label):
    """3x3 grid of learning curves for all 9 folds."""
    histories = load_histories(task, model)
    if not histories:
        print(f"  No histories found for {task}/{model}")
        return

    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    fig.suptitle(f"Learning Curves: {task_label} - {model.replace('AFMClassifier_', '')}",
                 fontsize=14, y=1.02)

    for idx, sid in enumerate(SAMPLE_ORDER):
        ax = axes[idx // 3][idx % 3]
        if sid not in histories:
            ax.set_visible(False)
            continue

        h = histories[sid]
        epochs = [e["epoch"] for e in h]
        train_loss = [e["train_loss"] for e in h]
        val_loss = [e["val_loss"] for e in h]
        train_acc = [e["train_accuracy"] for e in h]
        val_acc = [e["val_accuracy"] for e in h]

        ax2 = ax.twinx()
        l1, = ax.plot(epochs, train_loss, "b-", alpha=0.7, linewidth=1.2, label="Train Loss")
        l2, = ax.plot(epochs, val_loss, "b--", alpha=0.7, linewidth=1.2, label="Val Loss")
        l3, = ax2.plot(epochs, train_acc, "r-", alpha=0.7, linewidth=1.2, label="Train Acc")
        l4, = ax2.plot(epochs, val_acc, "r--", alpha=0.7, linewidth=1.2, label="Val Acc")

        if task == "task1":
            info = SAMPLE_INFO[sid]["type"]
        else:
            info = SAMPLE_INFO[sid]["grade"]
        ax.set_title(f"Fold {idx}: {sid} ({info})", fontsize=10)
        ax.set_xlabel("Epoch", fontsize=8)
        ax.set_ylabel("Loss", fontsize=8, color="blue")
        ax2.set_ylabel("Acc", fontsize=8, color="red")
        ax2.set_ylim(0, 1.05)

        if idx == 0:
            lines = [l1, l2, l3, l4]
            labels = ["Train Loss", "Val Loss", "Train Acc", "Val Acc"]

    fig.legend(lines, labels, loc="lower center", ncol=4, fontsize=9,
               bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout()
    short = model.replace("AFMClassifier_", "")
    plt.savefig(str(PLOTS / f"learning_curves_{task}_{short}_{TODAY}.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: learning_curves_{task}_{short}_{TODAY}.png")


# -------------------------------------------------------
# 2. Aggregated confusion matrix heatmap
# -------------------------------------------------------

def plot_aggregated_confusion(task, model, task_label, class_names):
    """Aggregate confusion matrices across folds into a sample-vs-prediction heatmap."""
    metrics = load_fold_metrics(task, model)
    if not metrics:
        return

    n_classes = len(class_names)
    total_cm = np.zeros((n_classes, n_classes), dtype=int)

    for sid, m in metrics.items():
        cm = m.get("confusion_matrix")
        if cm and len(cm) == n_classes:
            total_cm += np.array(cm)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(total_cm, cmap="Blues")

    ax.set_xticks(range(n_classes))
    ax.set_yticks(range(n_classes))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")

    short = model.replace("AFMClassifier_", "")
    ax.set_title(f"Aggregated Confusion Matrix\n{task_label} - {short}")

    for i in range(n_classes):
        for j in range(n_classes):
            color = "white" if total_cm[i, j] > total_cm.max() / 2 else "black"
            ax.text(j, i, str(total_cm[i, j]), ha="center", va="center",
                    color=color, fontsize=14)

    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(str(PLOTS / f"aggregated_cm_{task}_{short}_{TODAY}.png"), dpi=150)
    plt.close()
    print(f"  Saved: aggregated_cm_{task}_{short}_{TODAY}.png")


# -------------------------------------------------------
# 3. Sample heterogeneity heatmap
# -------------------------------------------------------

def plot_sample_accuracy_heatmap():
    """Heatmap showing accuracy of each model on each sample."""
    tasks = ["task1", "task2"]
    models = ["AFMClassifier_temporal_cnn", "AFMClassifier_transformer"]
    model_short = ["TemporalCNN", "Transformer"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for t_idx, task in enumerate(tasks):
        ax = axes[t_idx]
        data = np.zeros((len(models), len(SAMPLE_ORDER)))

        for m_idx, model in enumerate(models):
            metrics = load_fold_metrics(task, model)
            for s_idx, sid in enumerate(SAMPLE_ORDER):
                if sid in metrics:
                    data[m_idx, s_idx] = metrics[sid].get("accuracy", 0)

        im = ax.imshow(data, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")

        ax.set_xticks(range(len(SAMPLE_ORDER)))
        if task == "task1":
            xlabels = [f"{s}\n({SAMPLE_INFO[s]['type']})" for s in SAMPLE_ORDER]
        else:
            xlabels = [f"{s}\n({SAMPLE_INFO[s]['grade']})" for s in SAMPLE_ORDER]
        ax.set_xticklabels(xlabels, fontsize=7, rotation=45, ha="right")
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels(model_short, fontsize=9)

        task_label = "Task1: Type" if task == "task1" else "Task2: Grade"
        ax.set_title(task_label)

        for i in range(len(models)):
            for j in range(len(SAMPLE_ORDER)):
                color = "white" if data[i, j] < 0.5 else "black"
                ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center",
                        color=color, fontsize=8)

    fig.colorbar(im, ax=axes, shrink=0.8, label="Accuracy")
    plt.suptitle("Sample-Level Performance Heatmap (LOSO)", fontsize=13)
    plt.tight_layout()
    plt.savefig(str(PLOTS / f"sample_heatmap_{TODAY}.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: sample_heatmap_{TODAY}.png")


# -------------------------------------------------------
# Main
# -------------------------------------------------------

if __name__ == "__main__":
    print("Generating thesis visualizations...\n")

    # Learning curves
    print("Learning curves:")
    for task, label in [("task1", "Task1: Type"), ("task2", "Task2: Grade")]:
        for model in ["AFMClassifier_temporal_cnn", "AFMClassifier_transformer"]:
            plot_learning_curves_grid(task, model, label)

    # Aggregated confusion matrices
    print("\nAggregated confusion matrices:")
    for model in ["AFMClassifier_temporal_cnn", "AFMClassifier_transformer"]:
        plot_aggregated_confusion("task1", model, "Task1: Type",
                                  ["Meningothelial", "Psammomatous"])
        plot_aggregated_confusion("task2", model, "Task2: Grade",
                                  ["Grade 1", "Grade 2"])

    # Sample heatmap
    print("\nSample heatmap:")
    plot_sample_accuracy_heatmap()

    print("\nAll visualizations complete.")
