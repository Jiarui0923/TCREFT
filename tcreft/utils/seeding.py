"""One place to seed every framework a model might use."""
from __future__ import annotations

import os
import random


def seed_everything(seed: int) -> int:
    """Seed python, numpy, torch, and tensorflow if present. Return the seed."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass

    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass

    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except Exception:
        pass

    return seed
