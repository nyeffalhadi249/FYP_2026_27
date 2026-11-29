"""Per-variable scale statistics (DESIGN §4.5), on the full processed trajectory."""
from __future__ import annotations

import torch

SCALE_STAT_NAMES = ("log_sigma", "mu_over_sigma", "min_rel", "max_rel")


@torch.no_grad()
def scale_stats(Z_full: torch.Tensor) -> torch.Tensor:
    """Four transformed stats per variable (before standardisation).

    Args:
        Z_full: ``[B, L, V]`` full processed trajectory (before subsampling).
    Returns:
        ``[B, V, 4]``: ``clip(log sigma, ±8)``, ``clip(mu / sigma, ±10)``,
        ``(min - mu) / sigma``, ``(max - mu) / sigma``.
    """
    mu = Z_full.mean(1)
    sd = Z_full.std(1).clamp_min(1e-12)
    return torch.stack(
        [
            torch.log(sd).clamp(-8, 8),
            (mu / sd).clamp(-10, 10),
            (Z_full.min(1).values - mu) / sd,
            (Z_full.max(1).values - mu) / sd,
        ],
        dim=-1,
    )
