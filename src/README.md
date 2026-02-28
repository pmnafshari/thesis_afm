# Source Code

This folder contains all the Python source code for the project. It is organized into subfolders by function.

## Subfolders

preprocessing/ contains scripts that convert raw data files into processed arrays and image patches that the models can use.

models/ contains all model definitions. Each model type is in its own file.

training/ contains the training loop, dataset classes, loss functions, and callbacks.

evaluation/ contains scripts for computing metrics, GradCAM visualizations, and heterogeneity analysis.

utils/ contains shared helper functions for file I/O, plotting, and random seed management.

## Package Structure

Each subfolder is a Python package (it has an __init__.py file). To import a function from src/, run your scripts from the project root and use full module paths such as:

```python
from src.models.hybrid_model import AFMHistoNet
from src.utils.seed import set_global_seed
```

The experiment scripts in experiments/ add the project root to sys.path automatically.

## Changes and Updates

The source code is organized into five modules. No changes were made to the module structure. The main updates were bug fixes in the Transformer positional encoding, shared memory fix for macOS, and improvements to the evaluate.py to handle single class test sets in LOSO folds.
