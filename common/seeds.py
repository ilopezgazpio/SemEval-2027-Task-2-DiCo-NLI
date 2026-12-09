"""Seed utilities for reproducible experiments."""

import os
import random

import numpy as np


def set_all_seeds(seed: int) -> None:
    """Seed Python and NumPy, plus PyTorch/CUDA when torch is available.

    The optional torch import keeps the CPU baseline free of a hard torch
    dependency while still making the training script deterministic.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
    except ImportError:
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
