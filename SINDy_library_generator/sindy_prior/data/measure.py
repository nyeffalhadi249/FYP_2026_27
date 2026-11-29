"""Measurement model and differentiator (DESIGN §2.7).

The single differentiator used for training, validation and benchmark data.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
from scipy.signal import savgol_coeffs


@lru_cache(maxsize=None)
def _sg_kernel(window: int, order: int, deriv: int) -> np.ndarray:
    # use="dot": coefficients to dot with the window, i.e. torch conv1d (cross-correlation)
    return savgol_coeffs(window, order, deriv=deriv, delta=1.0, use="dot")


def savgol(sig: torch.Tensor, window: int = 11, order: int = 3, deriv: int = 0, dt: torch.Tensor | None = None) -> torch.Tensor:
    """Savitzky-Golay filter along time, 'valid' mode (trims ``window // 2`` at each end).

    Args:
        sig: ``[B, L, C]``.
        dt: ``[B]`` sample interval, required for ``deriv > 0``.
    Returns:
        ``[B, L - window + 1, C]``.
    """
    B, L, C = sig.shape
    k = torch.as_tensor(_sg_kernel(window, order, deriv), dtype=sig.dtype, device=sig.device).view(1, 1, -1)
    y = torch.nn.functional.conv1d(sig.permute(0, 2, 1).reshape(B * C, 1, L), k)
    y = y.view(B, C, -1).permute(0, 2, 1)
    if deriv > 0:
        assert dt is not None
        y = y / dt.view(B, 1, 1) ** deriv
    return y


def trim(sig: torch.Tensor, window: int = 11) -> torch.Tensor:
    """Drop the samples the valid-mode filter loses: ``[B, L, C] -> [B, L - window + 1, C]``."""
    h = window // 2
    return sig[:, h : sig.shape[1] - h]


def measure(
    x: torch.Tensor,
    u: torch.Tensor | None,
    dt: torch.Tensor,
    sigma_rel: torch.Tensor,
    gen: torch.Generator | None,
    window: int = 11,
    order: int = 3,
) -> dict[str, torch.Tensor | None]:
    """Noise -> Savitzky-Golay smoothing -> SG derivative -> trim.

    Args:
        x: ``[B, L, n]`` clean states; u: ``[B, L, m]`` clean inputs or None.
        dt: ``[B]`` sample interval; sigma_rel: ``[B]`` relative noise level.
    Returns:
        ``x``: ``[B, L', n]`` smoothed, ``dx``: ``[B, L', n]`` SG derivative of
        noisy x, ``u``: ``[B, L', m]`` smoothed (or None), with ``L' = L - window + 1``.
    """

    def noisy(s):
        std = s.std(dim=1, keepdim=True)
        eps = torch.randn(s.shape, generator=gen, device=s.device, dtype=s.dtype)
        return s + sigma_rel.view(-1, 1, 1) * std * eps

    xn = noisy(x)
    out = {
        "x": savgol(xn, window, order, 0),
        "dx": savgol(xn, window, order, 1, dt),
        "u": None,
    }
    if u is not None:
        out["u"] = savgol(noisy(u), window, order, 0)
    return out
