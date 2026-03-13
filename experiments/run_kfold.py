"""
Leave-One-Sample-Out (LOSO) cross-validation for AFM-only experiments.

For each fold, one sample is held out as the test set.
All other samples are used for training (80%) and validation (20%).

This approach is used because the dataset is small and a fixed train/val/test
split leads to test sets with only one class, making evaluation unreliable.

Outputs per fold and averaged metrics are saved to results/kfold/.
"""

import sys
import json
import yaml
import torch
import numpy as np
from pathlib import Path
from datetime import date
from collections import defaultdict
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.seed import set_global_seed
from src.utils.io_utils import save_json
from src.utils.plot_utils import plot_learning_curves
from src.training.trainer import Trainer, build_optimizer, build_scheduler
from src.training.loss import build_loss
from src.models.afm_classifier import AFMClassifier
from src.evaluation.evaluate import evaluate_model


# -------------------------------------------------------
# Inline dataset that takes records directly (no JSON file)
# -------------------------------------------------------

class AFMRecordDataset(Dataset):
    def __init__(self, records: list):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        r = self.records[index]
        arr = np.load(r["afm_path"])
        afm = (arr[r["curve_idx"]] if arr.ndim == 2 else arr).astype(np.float32)
        return {
            "afm": torch.tensor(afm),
            "label": torch.tensor(int(r["label"]), dtype=torch.long),
            "sample_id": r["sample_id"]
        }


# -------------------------------------------------------
# Build records from processed .npy files
# -------------------------------------------------------

def build_sample_records(processed_dir: str, labels: dict) -> dict:
    """
    Scan processed_dir for each labeled sample and build curve records.

    Returns:
        dict mapping sample_id -> list of records
    """
    sample_records = {}
    base = Path(processed_dir)

    for sample_id, label in labels.items():
        sample_dir = base / sample_id
        if not sample_dir.exists():
            print(f"  Warning: processed folder not found for {sample_id}, skipping.")
            continue

        records = []
        for npy_path in sorted(sample_dir.glob("*.npy")):
            arr = np.load(npy_path)
            if arr.ndim == 1:
                records.append({
                    "sample_id": sample_id,
                    "afm_path": str(npy_path),
                    "curve_idx": 0,
                    "label": label
                })
            else:
                for i in range(arr.shape[0]):
                    records.append({
                        "sample_id": sample_id,
                        "afm_path": str(npy_path),
                        "curve_idx": i,
                        "label": label
                    })

        if records:
            sample_records[sample_id] = records
            print(f"  {sample_id}: {len(records)} curves, label={label}")

    return sample_records


def split_train_val(records: list, val_fraction: float = 0.2, seed: int = 42):
    """
    Split a list of records into train and val sets.
    Shuffle with a fixed seed for reproducibility.
    """
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(records)).tolist()
    n_val = max(1, int(len(records) * val_fraction))
    val_idx = indices[:n_val]
    train_idx = indices[n_val:]
    val = [records[i] for i in val_idx]
    train = [records[i] for i in train_idx]
    return train, val


# -------------------------------------------------------
# Single fold: train + evaluate
# -------------------------------------------------------

def run_fold(fold_id: int, test_sample: str, train_records: list,
             val_records: list, test_records: list, model_cfg: dict,
             train_cfg: dict, task: dict, device: str, results_dir: str,
             today: str):

    task_name = task["name"]
    encoder_type = model_cfg["encoder"]
    model_name = f"AFMClassifier_{encoder_type}"
    num_classes = task["num_classes"]
    class_names = task["class_names"]

    print(f"\n  Fold {fold_id:02d} | test_sample={test_sample} | "
          f"train={len(train_records)} val={len(val_records)} "
          f"test={len(test_records)} curves")

    batch_size = train_cfg["training"]["batch_size"]

    train_loader = DataLoader(AFMRecordDataset(train_records),
                              batch_size=batch_size, shuffle=True,
                              num_workers=0)
    val_loader   = DataLoader(AFMRecordDataset(val_records),
                              batch_size=batch_size, shuffle=False,
                              num_workers=0)
    test_loader  = DataLoader(AFMRecordDataset(test_records),
                              batch_size=batch_size, shuffle=False,
                              num_workers=0)

    model = AFMClassifier(
        num_classes=num_classes,
        encoder_type=encoder_type,
        embed_dim=256,
        hidden_dim=128,
        dropout=0.4
    )

    train_labels = [r["label"] for r in train_records]
    optimizer  = build_optimizer(model, train_cfg["optimizer"])
    scheduler  = build_scheduler(optimizer, train_cfg["scheduler"],
                                 train_cfg["training"]["num_epochs"])
    loss_fn    = build_loss(train_cfg["loss"], train_labels, num_classes)

    fold_results_dir = f"{results_dir}/kfold/{task_name}/{model_name}"
    Path(fold_results_dir).mkdir(parents=True, exist_ok=True)
    checkpoint_dir = f"{fold_results_dir}/checkpoints"
    history_path   = (f"{fold_results_dir}/"
                      f"history_fold{fold_id:02d}_{test_sample}_{today}.json")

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
        task_name=task_name,
        model_name=f"{model_name}_fold{fold_id:02d}",
        results_dir=f"{results_dir}/kfold",
        class_names=class_names,
        mode="afm_only"
    )

    metrics["test_sample"] = test_sample
    metrics["fold"] = fold_id
    return metrics


# -------------------------------------------------------
# LOSO loop
# -------------------------------------------------------

def run_loso(task: dict, encoder_type: str, sample_records: dict,
             train_cfg: dict, device: str, results_dir: str, today: str):

    task_name = task["name"]
    model_name = f"AFMClassifier_{encoder_type}"
    samples = sorted(sample_records.keys())

    print(f"\n{'='*60}")
    print(f"  LOSO | Task: {task_name} | Model: {model_name}")
    print(f"  Samples ({len(samples)}): {samples}")
    print(f"{'='*60}")

    all_metrics = []

    for fold_id, test_sample in enumerate(samples):
        # Skip folds that already have saved results (any date)
        fold_dir = Path(results_dir) / "kfold" / task_name / "metrics"
        existing_files = list(fold_dir.glob(
            f"{task_name}_{model_name}_fold{fold_id:02d}_afm_only_*.json"
        ))
        if existing_files:
            print(f"    Fold {fold_id:02d} ({test_sample}): SKIPPED (results exist)")
            existing = json.loads(existing_files[0].read_text())
            all_metrics.append(existing)
            continue

        # All records from samples other than test_sample
        other_records = []
        for sid, recs in sample_records.items():
            if sid != test_sample:
                other_records.extend(recs)

        train_records, val_records = split_train_val(
            other_records,
            val_fraction=0.15,
            seed=train_cfg["training"]["seed"]
        )
        test_records = sample_records[test_sample]

        metrics = run_fold(
            fold_id=fold_id,
            test_sample=test_sample,
            train_records=train_records,
            val_records=val_records,
            test_records=test_records,
            model_cfg={"encoder": encoder_type},
            train_cfg=train_cfg,
            task=task,
            device=device,
            results_dir=results_dir,
            today=today
        )
        all_metrics.append(metrics)

        print(f"    Fold {fold_id:02d} ({test_sample}): "
              f"acc={metrics.get('accuracy', float('nan')):.4f}  "
              f"f1={metrics.get('f1', float('nan')):.4f}")

    # Aggregate
    agg = aggregate_metrics(all_metrics)
    print(f"\n  {task_name} | {model_name} | LOSO mean±std:")
    for k, v in agg.items():
        print(f"    {k}: {v}")

    # Save results
    out_dir = Path(results_dir) / "kfold" / task_name / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json({"per_fold": all_metrics, "aggregate": agg},
              str(out_dir / f"loso_{task_name}_{model_name}_{today}.json"))

    return agg


def aggregate_metrics(metrics_list: list) -> dict:
    """Compute mean and std across folds for numeric metrics."""
    keys = ["accuracy", "f1", "precision", "recall"]
    agg = {}
    for k in keys:
        vals = [m[k] for m in metrics_list if k in m and m[k] == m[k]]
        if vals:
            agg[f"{k}_mean"] = round(float(np.mean(vals)), 4)
            agg[f"{k}_std"]  = round(float(np.std(vals)), 4)
    return agg


# -------------------------------------------------------
# Main
# -------------------------------------------------------

def main():
    with open("config/dataset_config.yaml") as f:
        data_cfg = yaml.safe_load(f)
    with open("config/train_config.yaml") as f:
        train_cfg = yaml.safe_load(f)

    set_global_seed(train_cfg["training"]["seed"])
    today = date.today().isoformat()

    device = train_cfg["training"]["device"]
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    results_dir = train_cfg["output"]["results_dir"]
    processed_dir = data_cfg["paths"]["processed_afm"]

    print(f"LOSO Cross-Validation | Device: {device} | Date: {today}")

    tasks = [
        # Task1 (type classification) is skipped when running
        # meningothelial-only dataset. Uncomment to re-enable.
        # {
        #     "name": "task1",
        #     "labels_key": "task1_labels",
        #     "num_classes": 2,
        #     "class_names": ["Meningothelial", "Psammomatous"]
        # },
        {
            "name": "task2",
            "labels_key": "task2_labels",
            "num_classes": 2,
            "class_names": ["Grade_1_Benign", "Grade_2_Atypical"]
        }
    ]

    encoders = ["temporal_cnn", "transformer"]

    for task in tasks:
        print(f"\nBuilding records for {task['name']}...")
        labels = data_cfg[task["labels_key"]]
        sample_records = build_sample_records(processed_dir, labels)

        if len(sample_records) < 2:
            print(f"  Not enough samples for {task['name']}, skipping.")
            continue

        for encoder_type in encoders:
            run_loso(
                task=task,
                encoder_type=encoder_type,
                sample_records=sample_records,
                train_cfg=train_cfg,
                device=device,
                results_dir=results_dir,
                today=today
            )

    print("\nAll LOSO experiments complete.")


if __name__ == "__main__":
    main()
