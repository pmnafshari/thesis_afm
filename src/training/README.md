# Training

This folder contains the training loop and supporting utilities.

## Files

trainer.py defines the Trainer class. It handles one full training run, including the epoch loop, gradient updates, validation, learning rate scheduling, and progress reporting. It also provides factory functions for building optimizers and schedulers from the YAML config.

loss.py defines the loss functions. FocalLoss is the recommended choice because it handles class imbalance well. WeightedCrossEntropy is a simpler alternative. Both can compute per-class weights automatically from the training labels.

callbacks.py defines three helper classes. ModelCheckpoint saves the model weights whenever validation loss improves. EarlyStopping stops training when there is no improvement for a given number of epochs. HistoryLogger records all metrics at each epoch and saves them as a JSON file for later plotting.

## How to Use

The Trainer is created in each experiment script (in experiments/) with the correct model, optimizer, and data loaders. It is not meant to be run directly. Settings such as the number of epochs, patience, and optimizer type come from config/train_config.yaml.

## Changes and Updates

Batch size was changed from 32 to 128 to reduce training time with the larger dataset. Max epochs was reduced from 100 to 20 with early stopping patience of 5 because the small dataset converges quickly. num_workers was set to 0 because macOS has a shared memory issue with torch_shm_manager.
