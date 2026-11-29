"""Small shared helpers."""
from __future__ import annotations

import random

import numpy as np
import torch


def seed_all(seed: int) -> None:
    """Seed Python, NumPy and torch (CPU and CUDA) from one integer."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_rngs(seed: int, device: torch.device | str = "cpu") -> tuple[np.random.Generator, torch.Generator]:
    """Independent NumPy (structure sampling) and torch (signals/noise) generators from one seed."""
    ss = np.random.SeedSequence(seed)
    a, b = ss.spawn(2)
    rng = np.random.default_rng(a)
    tg = torch.Generator(device=device)
    tg.manual_seed(int(b.generate_state(1, dtype=np.uint64)[0] % (2**63)))
    return rng, tg


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
