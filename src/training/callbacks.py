"""
Training callbacks for checkpointing and logging.

These classes are used by the Trainer to save model weights
and record training history during the training loop.
"""

import os
import json
import torch
from pathlib import Path
from datetime import date


class ModelCheckpoint:
    """
    Saves the model weights when validation performance improves.

    Tracks the best validation metric seen so far. When a new best
    is reached, the model state dict is saved to disk.

    Args:
        save_dir:  directory to save checkpoint files
        metric:    name of the metric to monitor (e.g. "val_loss", "val_f1")
        mode:      "min" for loss metrics, "max" for accuracy/F1 metrics
        filename:  base name for saved files (date and metric are added automatically)
    """

    def __init__(
        self,
        save_dir: str,
        metric: str = "val_loss",
        mode: str = "min",
        filename: str = "best_model"
    ):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.metric = metric
        self.mode = mode
        self.filename = filename
        self.best_value = float("inf") if mode == "min" else float("-inf")
        self.best_epoch = -1

        today = date.today().isoformat()
        self.save_path = self.save_dir / f"{filename}_{today}.pth"

    def step(self, model: torch.nn.Module, metrics: dict, epoch: int) -> bool:
        """
        Check if the current metrics are better than the best seen so far.
        If yes, save the model and return True.

        Args:
            model:   the model to save
            metrics: dict of current metric values
            epoch:   current epoch number

        Returns True if a new best was found, False otherwise.
        """
        value = metrics.get(self.metric)
        if value is None:
            return False

        improved = (
            (self.mode == "min" and value < self.best_value) or
            (self.mode == "max" and value > self.best_value)
        )

        if improved:
            self.best_value = value
            self.best_epoch = epoch
            torch.save(model.state_dict(), self.save_path)
            return True

        return False

    def load_best(self, model: torch.nn.Module, device: str = "cpu"):
        """Load the best saved weights into the model."""
        if self.save_path.exists():
            model.load_state_dict(torch.load(self.save_path, map_location=device))
        else:
            raise FileNotFoundError(
                f"No checkpoint found at {self.save_path}. "
                "Make sure training has completed at least one epoch."
            )


class EarlyStopping:
    """
    Stops training when the monitored metric does not improve for a
    given number of epochs.

    Args:
        patience: number of epochs to wait without improvement
        metric:   name of the metric to monitor
        mode:     "min" or "max"
    """

    def __init__(self, patience: int = 15, metric: str = "val_loss", mode: str = "min"):
        self.patience = patience
        self.metric = metric
        self.mode = mode
        self.best_value = float("inf") if mode == "min" else float("-inf")
        self.counter = 0
        self.should_stop = False

    def step(self, metrics: dict) -> bool:
        """
        Update state with new metrics.
        Returns True if training should stop.
        """
        value = metrics.get(self.metric)
        if value is None:
            return False

        improved = (
            (self.mode == "min" and value < self.best_value) or
            (self.mode == "max" and value > self.best_value)
        )

        if improved:
            self.best_value = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                return True

        return False


class HistoryLogger:
    """
    Records training and validation metrics at each epoch
    and saves them as a JSON file for plotting later.

    Args:
        save_path: file path to save the history JSON
    """

    def __init__(self, save_path: str):
        self.save_path = Path(save_path)
        self.save_path.parent.mkdir(parents=True, exist_ok=True)
        self.history = []

    def log(self, epoch: int, metrics: dict):
        """Append one epoch's metrics to the history."""
        entry = {"epoch": epoch}
        entry.update(metrics)
        self.history.append(entry)

    def save(self):
        """Write the full history to the JSON file."""
        with open(self.save_path, "w") as f:
            json.dump(self.history, f, indent=2)

    def get_values(self, key: str) -> list:
        """Return the values for a specific metric across all epochs."""
        return [entry[key] for entry in self.history if key in entry]
