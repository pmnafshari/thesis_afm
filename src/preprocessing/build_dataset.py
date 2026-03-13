"""
Dataset builder.

Each .npy file in data/processed/afm_curves/<sample_id>/ is a 2D array
of shape (num_curves, 512), where each row is one preprocessed force curve.

This script builds split index files where each record points to a specific
curve by (npy_file_path, curve_index_within_file).

Samples with label = -1 or missing from the label map are skipped.

Output: JSON split files in data/processed/splits/
"""

import json
import random
import numpy as np
from pathlib import Path
from datetime import date
import yaml


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)


def collect_afm_records(
    afm_dir: Path,
    labels: dict,
    task_name: str
) -> list:
    """
    Build one record per individual curve.

    Each record has:
        sample_id:  sample identifier string
        afm_path:   path to the .npy file (2D array)
        curve_idx:  row index within the .npy array
        label:      integer class label
        task:       task name string
    """
    records = []

    for sample_dir in sorted(afm_dir.iterdir()):
        if not sample_dir.is_dir():
            continue

        sample_id = sample_dir.name

        if sample_id not in labels:
            print(f"  Skipping {sample_id}: no label for {task_name}")
            continue

        label = labels[sample_id]

        # Skip samples with unknown labels (marked as -1 in config)
        if label == -1:
            print(f"  Skipping {sample_id}: label is unknown (ask supervisor)")
            continue

        npy_files = sorted(sample_dir.glob("*.npy"))

        if len(npy_files) == 0:
            print(f"  Warning: no .npy files found for {sample_id}")
            continue

        for npy_file in npy_files:
            # Load to get number of curves in this map file
            arr = np.load(str(npy_file))
            num_curves = arr.shape[0] if arr.ndim == 2 else 1

            for idx in range(num_curves):
                records.append({
                    "sample_id": sample_id,
                    "afm_path": str(npy_file),
                    "curve_idx": idx,
                    "label": int(label),
                    "task": task_name
                })

    return records


def collect_multimodal_records(
    afm_dir: Path,
    patches_dir: Path,
    labels: dict,
    multimodal_samples: list,
    task_name: str
) -> list:
    """
    Build multimodal records for samples that have both AFM and histology.

    Each record links one curve (by file + index) to the list of
    available patch files for that sample. During training, one patch
    is sampled randomly per batch.
    """
    records = []

    for sample_id in multimodal_samples:
        if sample_id not in labels:
            print(f"  Skipping {sample_id}: no label for {task_name}")
            continue

        label = labels[sample_id]

        if label == -1:
            print(f"  Skipping {sample_id}: label is unknown (ask supervisor)")
            continue

        afm_sample_dir = afm_dir / sample_id
        patch_sample_dir = patches_dir / sample_id

        if not afm_sample_dir.exists():
            print(f"  Warning: AFM dir not found for {sample_id}")
            continue

        if not patch_sample_dir.exists():
            print(f"  Warning: Patches dir not found for {sample_id}")
            continue

        npy_files = sorted(afm_sample_dir.glob("*.npy"))
        patch_files = sorted(patch_sample_dir.glob("*.png"))

        if len(npy_files) == 0 or len(patch_files) == 0:
            print(f"  Warning: Missing data for multimodal sample {sample_id}")
            continue

        patch_paths = [str(p) for p in patch_files]

        for npy_file in npy_files:
            arr = np.load(str(npy_file))
            num_curves = arr.shape[0] if arr.ndim == 2 else 1

            for idx in range(num_curves):
                records.append({
                    "sample_id": sample_id,
                    "afm_path": str(npy_file),
                    "curve_idx": idx,
                    "patch_paths": patch_paths,
                    "label": int(label),
                    "task": task_name
                })

    return records


def split_by_sample(
    records: list,
    val_ratio: float,
    test_ratio: float
) -> tuple:
    """
    Split at the sample level to prevent data leakage.
    All curves from one sample go into the same set.
    """
    sample_ids = list(set(r["sample_id"] for r in records))
    random.shuffle(sample_ids)

    n = len(sample_ids)
    n_test = max(1, int(n * test_ratio))
    n_val = max(1, int(n * val_ratio))

    test_ids = set(sample_ids[:n_test])
    val_ids = set(sample_ids[n_test:n_test + n_val])
    train_ids = set(sample_ids[n_test + n_val:])

    train = [r for r in records if r["sample_id"] in train_ids]
    val   = [r for r in records if r["sample_id"] in val_ids]
    test  = [r for r in records if r["sample_id"] in test_ids]

    return train, val, test


def save_split(records: list, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(records, f, indent=2)


def main():
    config = load_config("config/dataset_config.yaml")
    train_cfg = load_config("config/train_config.yaml")

    set_seed(train_cfg["training"]["seed"])

    afm_dir     = Path(config["paths"]["processed_afm"])
    patches_dir = Path(config["paths"]["processed_patches"])
    splits_dir  = Path(config["paths"]["splits"])

    val_ratio  = train_cfg["training"]["val_split"]
    test_ratio = train_cfg["training"]["test_split"]

    multimodal_samples = config["multimodal_samples"]
    task1_labels = config["task1_labels"]
    task2_labels = config["task2_labels"]

    today = date.today().isoformat()
    print(f"Building dataset splits on {today}")
    print(f"Val: {val_ratio:.0%}  Test: {test_ratio:.0%}  (split by sample)")
    print("-" * 60)

    for task_name, labels in [("task1", task1_labels), ("task2", task2_labels)]:
        print(f"\n{task_name}:")

        # AFM-only (all labeled samples)
        afm_records = collect_afm_records(afm_dir, labels, task_name)
        print(f"  AFM-only records: {len(afm_records):,}")

        train, val, test = split_by_sample(afm_records, val_ratio, test_ratio)
        save_split(train, splits_dir / f"{task_name}_afm_train_{today}.json")
        save_split(val,   splits_dir / f"{task_name}_afm_val_{today}.json")
        save_split(test,  splits_dir / f"{task_name}_afm_test_{today}.json")
        print(f"  Split: {len(train):,} train / {len(val):,} val / {len(test):,} test")

        # Multimodal (SVS samples only)
        mm_records = collect_multimodal_records(
            afm_dir, patches_dir, labels, multimodal_samples, task_name
        )
        print(f"  Multimodal records: {len(mm_records):,}")

        if len(mm_records) > 0:
            train_mm, val_mm, test_mm = split_by_sample(mm_records, val_ratio, test_ratio)
            save_split(train_mm, splits_dir / f"{task_name}_multimodal_train_{today}.json")
            save_split(val_mm,   splits_dir / f"{task_name}_multimodal_val_{today}.json")
            save_split(test_mm,  splits_dir / f"{task_name}_multimodal_test_{today}.json")
            print(f"  Multimodal split: {len(train_mm):,} / {len(val_mm):,} / {len(test_mm):,}")
        else:
            print("  Multimodal: no records (SVS samples may have unknown labels)")

    print(f"\nDone. Split files saved to: {splits_dir}")


if __name__ == "__main__":
    main()
