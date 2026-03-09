"""
Sample heterogeneity analysis.

This module extracts embedding vectors from a trained model for all
samples and computes a pairwise distance matrix. The matrix is
visualized as a heatmap and saved as an image file.

This analysis shows how similar or different samples are in the
feature space learned by the model, which reflects tissue heterogeneity.

Output: PNG heatmap saved in results/<task>/metrics/
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from datetime import date
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt
import seaborn as sns


def extract_embeddings(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    mode: str = "multimodal"
) -> tuple:
    """
    Run the model on a data loader and collect the internal embeddings.

    The model must return "afm_embedding" or "image_embedding" or both
    in its output dict. If only logits are available, the penultimate
    layer activations are used instead.

    Returns:
        embeddings:  (N, D) array of embedding vectors
        sample_ids:  list of sample ID strings
        labels:      (N,) array of integer labels
    """
    model.eval()
    all_embeddings = []
    all_sample_ids = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            labels = batch["label"]
            sample_ids = batch.get("sample_id", ["unknown"] * len(labels))

            model_kwargs = {}
            if "afm" in batch:
                model_kwargs["afm"] = batch["afm"].to(device)
            if "image" in batch:
                model_kwargs["image"] = batch["image"].to(device)
            model_kwargs["mode"] = mode

            output = model(**model_kwargs)

            # Prefer the explicit embedding outputs
            if "afm_embedding" in output and "image_embedding" in output:
                # Concatenate both embeddings
                emb = torch.cat([
                    output["afm_embedding"],
                    output["image_embedding"]
                ], dim=1)
            elif "afm_embedding" in output:
                emb = output["afm_embedding"]
            elif "image_embedding" in output:
                emb = output["image_embedding"]
            else:
                # Fall back to logits as a proxy
                emb = output["logits"]

            all_embeddings.append(emb.cpu().numpy())
            all_sample_ids.extend(list(sample_ids))
            all_labels.append(labels.numpy())

    embeddings = np.concatenate(all_embeddings, axis=0)
    labels = np.concatenate(all_labels, axis=0)

    return embeddings, all_sample_ids, labels


def compute_distance_matrix(
    embeddings: np.ndarray,
    metric: str = "cosine"
) -> np.ndarray:
    """
    Compute a pairwise distance matrix between all embedding vectors.

    Args:
        embeddings: (N, D) array
        metric:     distance metric name (cosine, euclidean, etc.)

    Returns (N, N) distance matrix.
    """
    return cdist(embeddings, embeddings, metric=metric)


def aggregate_by_sample(
    embeddings: np.ndarray,
    sample_ids: list
) -> tuple:
    """
    Average embeddings over all curves belonging to the same sample.

    Returns:
        sample_embeddings: (num_unique_samples, D) array
        unique_ids:        list of unique sample ID strings
    """
    unique_ids = list(dict.fromkeys(sample_ids))  # preserve order, remove duplicates
    aggregated = []
    for sid in unique_ids:
        indices = [i for i, s in enumerate(sample_ids) if s == sid]
        mean_emb = embeddings[indices].mean(axis=0)
        aggregated.append(mean_emb)

    return np.array(aggregated), unique_ids


def plot_distance_heatmap(
    distance_matrix: np.ndarray,
    labels: list,
    title: str,
    save_path: str
):
    """
    Save a heatmap of the pairwise distance matrix.

    Args:
        distance_matrix: (N, N) array
        labels:          list of tick labels (sample IDs or class names)
        title:           plot title
        save_path:       output file path
    """
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.5), max(7, len(labels) * 0.45)))

    sns.heatmap(
        distance_matrix,
        xticklabels=labels,
        yticklabels=labels,
        cmap="viridis",
        ax=ax,
        square=True,
        cbar_kws={"label": "Cosine Distance"}
    )

    ax.set_title(title, fontsize=13)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Heatmap saved to: {save_path}")


def run_heterogeneity_analysis(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    task_name: str,
    model_name: str,
    results_dir: str,
    mode: str = "multimodal"
):
    """
    Full heterogeneity analysis pipeline.

    Extracts sample-level embeddings, computes distances, and saves heatmap.
    """
    today = date.today().isoformat()
    save_dir = Path(results_dir) / task_name / "metrics"
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"Running heterogeneity analysis for {model_name} ({task_name})...")

    # Extract curve-level embeddings
    embeddings, sample_ids, labels = extract_embeddings(model, loader, device, mode)

    # Aggregate to sample level
    sample_embeddings, unique_ids = aggregate_by_sample(embeddings, sample_ids)

    # Compute distance matrix
    dist_matrix = compute_distance_matrix(sample_embeddings, metric="cosine")

    # Save heatmap
    safe_model_name = model_name.replace("/", "_")
    save_path = save_dir / f"heterogeneity_{task_name}_{safe_model_name}_{mode}_{today}.png"

    plot_distance_heatmap(
        dist_matrix,
        labels=unique_ids,
        title=f"Sample Heterogeneity ({model_name}, {task_name})",
        save_path=str(save_path)
    )

    # Save distance matrix as numpy file
    np_path = save_dir / f"distance_matrix_{task_name}_{safe_model_name}_{mode}_{today}.npy"
    np.save(np_path, dist_matrix)
    print(f"  Distance matrix saved to: {np_path}")

    return dist_matrix, unique_ids
