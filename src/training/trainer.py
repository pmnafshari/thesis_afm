"""
Training loop.

The Trainer class handles the full training and validation cycle
for a single model. It is designed to work with any model that
returns a dict containing "logits" in its forward pass.

The trainer uses:
  - Configurable optimizer and scheduler
  - Early stopping
  - Best model checkpointing
  - History logging for learning curves
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from datetime import date
from tqdm import tqdm

from src.training.callbacks import ModelCheckpoint, EarlyStopping, HistoryLogger


class Trainer:
    """
    Manages the training and validation loop for a model.

    Args:
        model:          the PyTorch model to train
        optimizer:      PyTorch optimizer
        scheduler:      learning rate scheduler (optional)
        loss_fn:        loss function module
        device:         "cuda" or "cpu"
        checkpoint_dir: directory to save model checkpoints
        history_path:   path to save the training history JSON file
        max_epochs:     maximum number of epochs to train
        patience:       early stopping patience
        log_interval:   print training progress every N batches
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        device: str = "cpu",
        checkpoint_dir: str = "results/checkpoints",
        history_path: str = "results/history.json",
        max_epochs: int = 100,
        patience: int = 15,
        scheduler=None,
        log_interval: int = 10
    ):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss_fn = loss_fn
        self.device = device
        self.max_epochs = max_epochs
        self.log_interval = log_interval

        today = date.today().isoformat()

        self.checkpoint = ModelCheckpoint(
            save_dir=checkpoint_dir,
            metric="val_loss",
            mode="min",
            filename=f"best_model_{today}"
        )

        self.early_stopping = EarlyStopping(
            patience=patience,
            metric="val_loss",
            mode="min"
        )

        self.history = HistoryLogger(save_path=history_path)

    def _run_epoch(self, loader: DataLoader, training: bool) -> dict:
        """
        Run one epoch of training or validation.

        For multimodal models, each batch is expected to have keys:
            afm, image, label
        For AFM-only models:
            afm, label

        Returns a dict with average loss and accuracy for the epoch.
        """
        self.model.train(training)
        total_loss = 0.0
        correct = 0
        total = 0

        context = torch.enable_grad() if training else torch.no_grad()

        with context:
            for batch_idx, batch in enumerate(loader):
                labels = batch["label"].to(self.device)

                # Build model input depending on available modalities
                model_kwargs = {}
                if "afm" in batch:
                    model_kwargs["afm"] = batch["afm"].to(self.device)
                if "image" in batch:
                    model_kwargs["image"] = batch["image"].to(self.device)

                # Determine mode based on available inputs
                if "afm" in model_kwargs and "image" in model_kwargs:
                    model_kwargs["mode"] = "multimodal"
                elif "afm" in model_kwargs:
                    model_kwargs["mode"] = "afm_only"
                else:
                    model_kwargs["mode"] = "image_only"

                output = self.model(**model_kwargs)
                logits = output["logits"]

                loss = self.loss_fn(logits, labels)

                if training:
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()

                total_loss += loss.item() * labels.size(0)
                preds = logits.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

                if training and (batch_idx + 1) % self.log_interval == 0:
                    print(
                        f"    Batch {batch_idx + 1}/{len(loader)} "
                        f"loss: {loss.item():.4f}"
                    )

        avg_loss = total_loss / total if total > 0 else 0.0
        accuracy = correct / total if total > 0 else 0.0

        return {"loss": avg_loss, "accuracy": accuracy}

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader
    ) -> dict:
        """
        Train the model for up to max_epochs, with early stopping.

        Returns the training history dict.
        """
        print(f"Training on device: {self.device}")
        print(f"Max epochs: {self.max_epochs}, Early stopping patience: "
              f"{self.early_stopping.patience}")
        print("-" * 50)

        for epoch in range(1, self.max_epochs + 1):
            print(f"Epoch {epoch}/{self.max_epochs}")

            train_metrics = self._run_epoch(train_loader, training=True)
            val_metrics = self._run_epoch(val_loader, training=False)

            # Rename keys for logging
            metrics = {
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"]
            }

            self.history.log(epoch, metrics)

            print(
                f"  train loss: {metrics['train_loss']:.4f} "
                f"acc: {metrics['train_accuracy']:.4f} | "
                f"val loss: {metrics['val_loss']:.4f} "
                f"acc: {metrics['val_accuracy']:.4f}"
            )

            # Checkpoint if validation loss improved
            improved = self.checkpoint.step(self.model, metrics, epoch)
            if improved:
                print(f"  Best model saved (val_loss: {metrics['val_loss']:.4f})")

            # Update learning rate scheduler
            if self.scheduler is not None:
                if hasattr(self.scheduler, "step"):
                    if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                        self.scheduler.step(metrics["val_loss"])
                    else:
                        self.scheduler.step()

            # Early stopping check
            if self.early_stopping.step(metrics):
                print(f"Early stopping at epoch {epoch}. "
                      f"Best was epoch {self.checkpoint.best_epoch}.")
                break

        self.history.save()
        print(f"\nTraining complete. History saved to: {self.history.save_path}")
        return {"history": self.history.history, "best_epoch": self.checkpoint.best_epoch}


def build_optimizer(model: nn.Module, optimizer_config: dict) -> torch.optim.Optimizer:
    """
    Create an optimizer from configuration.

    Supported optimizers: adam, adamw, sgd
    """
    name = optimizer_config["name"]
    lr = optimizer_config["learning_rate"]
    wd = optimizer_config.get("weight_decay", 0.0)
    params = filter(lambda p: p.requires_grad, model.parameters())

    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=wd)
    elif name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    elif name == "sgd":
        return torch.optim.SGD(params, lr=lr, weight_decay=wd, momentum=0.9)
    else:
        raise ValueError(f"Unknown optimizer: '{name}'")


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_config: dict,
    num_epochs: int
):
    """
    Create a learning rate scheduler from configuration.

    Supported schedulers: cosine, step, plateau
    """
    name = scheduler_config["name"]
    warmup = scheduler_config.get("warmup_epochs", 0)

    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=num_epochs - warmup
        )
    elif name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=30, gamma=0.1
        )
    elif name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", patience=5, factor=0.5
        )
    else:
        raise ValueError(f"Unknown scheduler: '{name}'")
