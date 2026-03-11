"""
File input/output utilities.

Helper functions for loading data files, saving results,
and constructing output paths with meaningful names.
"""

import json
import numpy as np
import torch
from pathlib import Path
from datetime import date


def save_json(data: dict, path) -> None:
    """
    Save a dictionary as a formatted JSON file.
    Creates parent directories if they do not exist.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def load_json(path) -> dict:
    """Load a JSON file and return its contents as a dict."""
    with open(path, "r") as f:
        return json.load(f)


def save_metrics(metrics: dict, save_dir: str, filename: str) -> Path:
    """
    Save a metrics dict to a JSON file in save_dir.
    The date is added to the filename automatically.

    Returns the path of the saved file.
    """
    today = date.today().isoformat()
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Add date to filename if not already present
    if today not in filename:
        stem, suffix = filename.rsplit(".", 1) if "." in filename else (filename, "json")
        filename = f"{stem}_{today}.{suffix}"

    output_path = save_dir / filename
    save_json(metrics, output_path)
    return output_path


def load_split(split_path: str) -> list:
    """
    Load a dataset split JSON file.
    Returns a list of record dicts.
    """
    return load_json(split_path)


def load_afm_curve(npy_path: str) -> np.ndarray:
    """
    Load a preprocessed AFM curve from a .npy file.
    Returns a 1D float32 numpy array.
    """
    curve = np.load(npy_path)
    return curve.astype(np.float32)


def find_latest_split(splits_dir: str, task: str, modality: str, split_type: str) -> Path:
    """
    Find the most recent split file matching the given pattern.

    Args:
        splits_dir: directory containing split JSON files
        task:       "task1" or "task2"
        modality:   "afm" or "multimodal"
        split_type: "train", "val", or "test"

    Returns the Path of the most recently modified matching file.
    Raises FileNotFoundError if no match is found.

    Example:
        find_latest_split("data/processed/splits", "task1", "afm", "train")
    """
    splits_dir = Path(splits_dir)
    pattern = f"{task}_{modality}_{split_type}_*.json"
    matches = sorted(splits_dir.glob(pattern))

    if len(matches) == 0:
        raise FileNotFoundError(
            f"No split file found matching '{pattern}' in {splits_dir}.\n"
            "Run src/preprocessing/build_dataset.py first."
        )

    # Return the most recently modified file
    return sorted(matches, key=lambda p: p.stat().st_mtime)[-1]


def make_output_filename(
    prefix: str,
    task: str,
    model_name: str,
    mode: str,
    extension: str = "json"
) -> str:
    """
    Build a standard output filename with date included.

    Example:
        make_output_filename("metrics", "task1", "resnet50", "multimodal", "json")
        -> "metrics_task1_resnet50_multimodal_2026-03-17.json"
    """
    today = date.today().isoformat()
    safe_model = model_name.replace("/", "_")
    return f"{prefix}_{task}_{safe_model}_{mode}_{today}.{extension}"
