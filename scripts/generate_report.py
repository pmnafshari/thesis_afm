"""
Generate summary report and visualization plots for LOSO cross-validation results.

Outputs:
    - results/summary_report_YYYY-MM-DD.txt (text report)
    - results/plots/loso_accuracy_comparison.png
    - results/plots/loso_per_fold_task1.png
    - results/plots/loso_per_fold_task2.png
    - results/plots/dataset_distribution.png
"""

import sys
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

# -------------------------------------------------------
# Load results
# -------------------------------------------------------

def load_loso_summary(task, model):
    """Load the aggregate LOSO JSON for a task/model combo."""
    d = KFOLD / task / "metrics"
    files = sorted(d.glob(f"loso_{task}_{model}_*.json"))
    if not files:
        return None
    with open(files[-1]) as f:
        return json.load(f)


def load_per_fold(task, model):
    """Load all per-fold JSONs."""
    d = KFOLD / task / "metrics"
    folds = []
    for i in range(9):
        files = sorted(d.glob(f"{task}_{model}_fold{i:02d}_afm_only_*.json"))
        if files:
            with open(files[-1]) as f:
                folds.append(json.load(f))
    return folds


# -------------------------------------------------------
# Sample metadata
# -------------------------------------------------------

SAMPLE_INFO = {
    "1125":  {"type": "Psammomatous", "grade": "G1", "curves": 5625},
    "224":   {"type": "Meningothelial", "grade": "G1", "curves": 10125},
    "2926":  {"type": "Meningothelial", "grade": "G2", "curves": 900},
    "3107A": {"type": "Meningothelial", "grade": "G2", "curves": 2475},
    "3374A": {"type": "Meningothelial", "grade": "G1", "curves": 8734},
    "3374B": {"type": "Meningothelial", "grade": "G1", "curves": 84},
    "753A":  {"type": "Meningothelial", "grade": "G1", "curves": 7441},
    "753B":  {"type": "Meningothelial", "grade": "G1", "curves": 2499},
    "754A":  {"type": "Meningothelial", "grade": "G1", "curves": 2025},
}

SAMPLE_ORDER = ["1125", "224", "2926", "3107A", "3374A", "3374B", "753A", "753B", "754A"]

# -------------------------------------------------------
# Text report
# -------------------------------------------------------

def generate_text_report():
    lines = []
    lines.append("=" * 70)
    lines.append("AFM-ONLY BASELINE REPORT")
    lines.append(f"Generated: {TODAY}")
    lines.append("Method: Leave-One-Sample-Out (LOSO) Cross-Validation")
    lines.append("Max epochs: 20 | Early stopping patience: 5")
    lines.append("=" * 70)

    # Dataset overview
    lines.append("\n1. DATASET OVERVIEW")
    lines.append("-" * 40)
    lines.append(f"  Total labeled samples: {len(SAMPLE_INFO)}")
    total_curves = sum(s["curves"] for s in SAMPLE_INFO.values())
    lines.append(f"  Total curves: {total_curves}")
    lines.append("")
    lines.append(f"  {'Sample':<10} {'Type':<16} {'Grade':<6} {'Curves':>8}")
    lines.append(f"  {'-'*10} {'-'*16} {'-'*6} {'-'*8}")
    for sid in SAMPLE_ORDER:
        s = SAMPLE_INFO[sid]
        lines.append(f"  {sid:<10} {s['type']:<16} {s['grade']:<6} {s['curves']:>8}")
    lines.append("")

    # Class distribution
    n_mening = sum(1 for s in SAMPLE_INFO.values() if s["type"] == "Meningothelial")
    n_psamm = sum(1 for s in SAMPLE_INFO.values() if s["type"] == "Psammomatous")
    n_g1 = sum(1 for s in SAMPLE_INFO.values() if s["grade"] == "G1")
    n_g2 = sum(1 for s in SAMPLE_INFO.values() if s["grade"] == "G2")

    lines.append("  Class distribution:")
    lines.append(f"    Task1 (Type):  Meningothelial={n_mening}, Psammomatous={n_psamm}")
    lines.append(f"    Task2 (Grade): G1={n_g1}, G2={n_g2}")
    lines.append("")
    lines.append("  WARNING: Severe class imbalance detected.")
    lines.append("    Task1: 8:1 ratio (Meningothelial dominant)")
    lines.append("    Task2: 7:2 ratio (Grade 1 dominant)")
    lines.append("")
    lines.append("  Unlabeled samples (9): 1347, 2543, 3464,")
    lines.append("    801A, 801B, 1525A, 1525B, 3174A, 3174B")
    lines.append("  These samples need clinical labels from supervisor.")

    # Task 1 results
    lines.append("\n\n2. TASK 1: MENINGIOMA SUBTYPE CLASSIFICATION")
    lines.append("   (Meningothelial vs Psammomatous)")
    lines.append("-" * 40)

    for model in ["AFMClassifier_temporal_cnn", "AFMClassifier_transformer"]:
        short = model.replace("AFMClassifier_", "").upper()
        folds = load_per_fold("task1", model)
        if not folds:
            continue

        accs = [f.get("accuracy", 0) for f in folds]
        lines.append(f"\n  Model: {short}")
        lines.append(f"  Mean Accuracy: {np.mean(accs):.4f} +/- {np.std(accs):.4f}")
        lines.append("")
        lines.append(f"    {'Fold':<6} {'Sample':<10} {'Type':<16} {'Accuracy':>10}")
        lines.append(f"    {'-'*6} {'-'*10} {'-'*16} {'-'*10}")
        for i, f in enumerate(folds):
            sid = SAMPLE_ORDER[i]
            s = SAMPLE_INFO[sid]
            acc = f.get("accuracy", 0)
            lines.append(f"    {i:<6} {sid:<10} {s['type']:<16} {acc:>10.4f}")

    lines.append("\n  Analysis:")
    lines.append("    - Fold 00 (1125, Psammomatous) gets 0% accuracy in both models.")
    lines.append("      The model has never seen Psammomatous during training for this fold.")
    lines.append("    - With only 1 Psammomatous sample out of 9, the model cannot learn")
    lines.append("      to distinguish between types.")
    lines.append("    - TemporalCNN outperforms Transformer on this dataset.")
    lines.append("    - High std (33-40%) indicates unstable performance across folds.")

    # Task 2 results
    lines.append("\n\n3. TASK 2: GRADE PREDICTION")
    lines.append("   (Grade 1 vs Grade 2)")
    lines.append("-" * 40)

    for model in ["AFMClassifier_temporal_cnn", "AFMClassifier_transformer"]:
        short = model.replace("AFMClassifier_", "").upper()
        folds = load_per_fold("task2", model)
        if not folds:
            continue

        accs = [f.get("accuracy", 0) for f in folds]
        lines.append(f"\n  Model: {short}")
        lines.append(f"  Mean Accuracy: {np.mean(accs):.4f} +/- {np.std(accs):.4f}")
        lines.append("")
        lines.append(f"    {'Fold':<6} {'Sample':<10} {'Grade':<8} {'Accuracy':>10}")
        lines.append(f"    {'-'*6} {'-'*10} {'-'*8} {'-'*10}")
        for i, f in enumerate(folds):
            sid = SAMPLE_ORDER[i]
            s = SAMPLE_INFO[sid]
            acc = f.get("accuracy", 0)
            lines.append(f"    {i:<6} {sid:<10} {s['grade']:<8} {acc:>10.4f}")

    lines.append("\n  Analysis:")
    lines.append("    - Only 2 Grade 2 samples (2926, 3107A) vs 7 Grade 1 samples.")
    lines.append("    - Transformer shows binary behavior (0% or 100%) suggesting")
    lines.append("      it predicts all curves as one class without learning.")
    lines.append("    - TemporalCNN shows slightly better variation but still poor.")
    lines.append("    - Grade prediction requires significantly more labeled data.")

    # Limitations
    lines.append("\n\n4. KEY LIMITATIONS")
    lines.append("-" * 40)
    lines.append("  a) Severe class imbalance in both tasks.")
    lines.append("  b) Very small dataset (9 labeled samples).")
    lines.append("  c) LOSO test sets contain only one class, so AUC-ROC and")
    lines.append("     macro F1 cannot be computed reliably.")
    lines.append("  d) AFM-only: no histology features used yet.")
    lines.append("  e) 9 samples remain unlabeled and excluded from training.")

    # Recommendations
    lines.append("\n\n5. RECOMMENDATIONS")
    lines.append("-" * 40)
    lines.append("  a) Obtain clinical labels for the 9 unlabeled samples.")
    lines.append("     Priority: 1347, 2543, 3464 (have SVS files for multimodal).")
    lines.append("  b) Obtain more Psammomatous samples for Task 1.")
    lines.append("  c) Obtain more Grade 2/3 samples for Task 2.")
    lines.append("  d) Once labels are available, run multimodal experiments")
    lines.append("     (AFM + histology) using the FusionModel and AFMHistoNet.")
    lines.append("  e) Use data augmentation for minority classes.")
    lines.append("  f) Consider curve-level augmentation (noise, scaling).")

    # Previous thesis comparison
    lines.append("\n\n6. COMPARISON WITH PREVIOUS THESIS (Latifinavid, Nov 2024)")
    lines.append("-" * 40)
    lines.append("  Previous thesis (AFM-only, SVM + Random Forest):")
    lines.append("    Task 1 (Type): ~95% accuracy")
    lines.append("    Task 2 (Outcome): ~69.79% accuracy")
    lines.append("")
    lines.append("  Current baseline (AFM-only, Deep Learning LOSO):")
    lines.append("    Task 1 (Type): 74.95% (TemporalCNN)")
    lines.append("    Task 2 (Grade): 33.44% (TemporalCNN)")
    lines.append("")
    lines.append("  Note: Direct comparison is not valid because:")
    lines.append("    - Different evaluation methods (LOSO vs train/test split)")
    lines.append("    - Different dataset sizes and label availability")
    lines.append("    - Current results use only deep learning, not handcrafted features")
    lines.append("    - The goal of this thesis is multimodal fusion, not AFM-only")

    lines.append("\n" + "=" * 70)
    lines.append("END OF REPORT")
    lines.append("=" * 70)

    return "\n".join(lines)


# -------------------------------------------------------
# Plots
# -------------------------------------------------------

def plot_accuracy_comparison():
    """Bar chart comparing models across tasks."""
    models = ["TemporalCNN", "Transformer"]
    task1_accs = [0.7495, 0.476]
    task2_accs = [0.3344, 0.4465]
    task1_stds = [0.3355, 0.3981]
    task2_stds = [0.31, 0.4951]

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width/2, task1_accs, width, yerr=task1_stds,
                   label="Task1 (Type)", color="#4C72B0", capsize=5, alpha=0.85)
    bars2 = ax.bar(x + width/2, task2_accs, width, yerr=task2_stds,
                   label="Task2 (Grade)", color="#DD8452", capsize=5, alpha=0.85)

    ax.set_ylabel("Accuracy")
    ax.set_title("LOSO Cross-Validation: Model Comparison (AFM-Only)")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    ax.set_ylim(0, 1.15)
    ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.5, label="Random baseline")

    for bar in bars1:
        ax.annotate(f"{bar.get_height():.2f}",
                    xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 5), textcoords="offset points", ha="center", fontsize=10)
    for bar in bars2:
        ax.annotate(f"{bar.get_height():.2f}",
                    xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 5), textcoords="offset points", ha="center", fontsize=10)

    plt.tight_layout()
    plt.savefig(str(PLOTS / f"loso_accuracy_comparison_{TODAY}.png"), dpi=150)
    plt.close()
    print(f"  Saved: plots/loso_accuracy_comparison_{TODAY}.png")


def plot_per_fold(task, task_label):
    """Per-fold accuracy grouped bar chart for both models."""
    models = ["AFMClassifier_temporal_cnn", "AFMClassifier_transformer"]
    labels = ["TemporalCNN", "Transformer"]
    colors = ["#4C72B0", "#DD8452"]

    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(SAMPLE_ORDER))
    width = 0.35

    for j, (model, label, color) in enumerate(zip(models, labels, colors)):
        folds = load_per_fold(task, model)
        if not folds:
            continue
        accs = [f.get("accuracy", 0) for f in folds]
        ax.bar(x + j * width - width/2, accs, width, label=label,
               color=color, alpha=0.85)

    # Annotate sample info
    sample_labels = []
    for sid in SAMPLE_ORDER:
        s = SAMPLE_INFO[sid]
        if task == "task1":
            info = s["type"][:5]
        else:
            info = s["grade"]
        sample_labels.append(f"{sid}\n({info})")

    ax.set_xticks(x)
    ax.set_xticklabels(sample_labels, fontsize=8)
    ax.set_ylabel("Accuracy")
    ax.set_title(f"LOSO Per-Fold Accuracy: {task_label}")
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(str(PLOTS / f"loso_per_fold_{task}_{TODAY}.png"), dpi=150)
    plt.close()
    print(f"  Saved: plots/loso_per_fold_{task}_{TODAY}.png")


def plot_dataset_distribution():
    """Show dataset class imbalance."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    # Curves per sample
    ax = axes[0]
    curves = [SAMPLE_INFO[s]["curves"] for s in SAMPLE_ORDER]
    colors_bar = ["#C44E52" if SAMPLE_INFO[s]["type"] == "Psammomatous" else "#4C72B0"
                  for s in SAMPLE_ORDER]
    ax.barh(SAMPLE_ORDER, curves, color=colors_bar, alpha=0.85)
    ax.set_xlabel("Number of Curves")
    ax.set_title("Curves per Sample")
    ax.invert_yaxis()

    # Task1 class distribution
    ax = axes[1]
    n_m = sum(1 for s in SAMPLE_INFO.values() if s["type"] == "Meningothelial")
    n_p = sum(1 for s in SAMPLE_INFO.values() if s["type"] == "Psammomatous")
    ax.pie([n_m, n_p], labels=["Meningothelial", "Psammomatous"],
           colors=["#4C72B0", "#C44E52"], autopct="%1.0f%%", startangle=90)
    ax.set_title("Task1: Type Distribution")

    # Task2 class distribution
    ax = axes[2]
    n_g1 = sum(1 for s in SAMPLE_INFO.values() if s["grade"] == "G1")
    n_g2 = sum(1 for s in SAMPLE_INFO.values() if s["grade"] == "G2")
    ax.pie([n_g1, n_g2], labels=["Grade 1", "Grade 2"],
           colors=["#55A868", "#DD8452"], autopct="%1.0f%%", startangle=90)
    ax.set_title("Task2: Grade Distribution")

    plt.suptitle("Dataset Overview: Class Imbalance", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(str(PLOTS / f"dataset_distribution_{TODAY}.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: plots/dataset_distribution_{TODAY}.png")


# -------------------------------------------------------
# Main
# -------------------------------------------------------

if __name__ == "__main__":
    print("Generating summary report and plots...\n")

    # Text report
    report = generate_text_report()
    report_path = RESULTS / f"summary_report_{TODAY}.txt"
    report_path.write_text(report)
    print(f"  Saved: {report_path.relative_to(ROOT)}")

    # Plots
    print("\nGenerating plots...")
    plot_accuracy_comparison()
    plot_per_fold("task1", "Task1: Meningioma Type")
    plot_per_fold("task2", "Task2: Grade Prediction")
    plot_dataset_distribution()

    print("\nDone.")
