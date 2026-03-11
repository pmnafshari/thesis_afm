# Utils

This folder contains shared helper functions used by multiple scripts across the project.

## Files

io_utils.py provides functions for loading and saving files. It includes helpers to save metrics as JSON, load split index files, find the most recent split file for a given task and modality, and build standard output filenames with dates.

plot_utils.py provides functions for generating figures. It can plot learning curves (loss and accuracy over epochs), confusion matrix heatmaps, and bar charts comparing multiple models on a single metric.

seed.py provides a single function that sets all random seeds for Python, NumPy, and PyTorch at once. Call it at the start of every experiment script to ensure that results are reproducible.

## How to Use

Import individual functions where needed. For example:

```python
from src.utils.seed import set_global_seed
from src.utils.io_utils import find_latest_split, save_metrics
from src.utils.plot_utils import plot_learning_curves
```

## Changes and Updates

No changes were made to the utility modules. They provide seed setting for reproducibility, file I/O helpers, and plotting functions used across the project.
