"""
Reproducibility utilities.

Sets all random seeds used by Python, NumPy, and PyTorch
to ensure that experiments produce the same results when
run with the same seed value.
"""

import random
import numpy as np
import torch


def set_global_seed(seed: int):
    """
    Set all random seeds for reproducibility.

    Call this at the start of each experiment script before
    creating models, loading data, or any other random operations.

    Args:
        seed: integer seed value (e.g. 42)
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        # These settings reduce randomness at the cost of some performance.
        # Enable them for final experiments to ensure full reproducibility.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
