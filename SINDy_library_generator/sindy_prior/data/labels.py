"""Labels and equivalence classes (DESIGN §2.8)."""
from __future__ import annotations

import math

import numpy as np
import torch

from ..config import DataConfig
from ..features.library import theta as eval_theta
from ..vocab.vocabulary import Vocabulary
from .generator import SystemSpec, spec_coefficients
from .measure import trim


def true_support(specs: list[SystemSpec], vocab: Vocabulary) -> np.ndarray:
    """``[B, n, T]`` bool: the canonicalised true terms of each row.

    Raises ``KeyError`` if any true term is not in the vocabulary.
    """
    return np.stack([spec_coefficients(s, vocab) != 0 for s in specs])


@torch.no_grad()
def equivalence_classes(
    theta_clean: torch.Tensor,
    true_mask: torch.Tensor,
    cos_thr: float = 0.9999,
    min_norm: float = 1e-8,
) -> torch.Tensor:
    """Equivalence classes of the true terms of every row.

    The class of true term t is every t' with uncentred cosine similarity
    ``|<theta_t, theta_t'>| / (||theta_t|| ||theta_t'||) > cos_thr`` (both norms
    > ``min_norm``), plus t itself. Uncentred, so affine relations
    ``theta' = a theta + b`` (b != 0) are *not* equivalent, while a column that is
    constant along the trajectory is equivalent to the constant term. Classes of a
    row that share a member are merged.

    Args:
        theta_clean: ``[B, L, T]`` library on the noise-free trajectory with exact xdot.
        true_mask: ``[B, n, T]`` bool true terms.
    Returns:
        ``class_of: [B, n, T]`` long, class id within the row (0, 1, ...) or -1.
        Training labels are ``class_of >= 0``.
    """
    B, L, T = theta_clean.shape
    n = true_mask.shape[1]
    class_of = torch.full((B, n, T), -1, dtype=torch.long)
    tm = true_mask.cpu()
    for b in range(B):
        cols = torch.nonzero(tm[b].any(0)).squeeze(-1)  # true in any row
        if cols.numel() == 0:
            continue
        Th = theta_clean[b]  # [L, T], not centred
        nrm = Th.norm(dim=0)
        valid = (nrm > min_norm) & torch.isfinite(nrm)
        Thn = Th / nrm.clamp_min(1e-300)
        C = (Thn[:, cols].T @ Thn).abs()  # [k, T]
        eq = (C > cos_thr) & valid[cols].unsqueeze(1) & valid.unsqueeze(0)
        eq = eq.cpu()
        eq[torch.arange(cols.numel()), cols.cpu()] = True
        col_pos = {int(c): p for p, c in enumerate(cols.tolist())}
        for i in range(n):
            groups: list[set[int]] = []
            for t in torch.nonzero(tm[b, i]).squeeze(-1).tolist():
                members = set(torch.nonzero(eq[col_pos[t]]).squeeze(-1).tolist())
                overlapping = [g for g in groups if g & members]
                for g in overlapping:
                    members |= g
                    groups.remove(g)
                groups.append(members)
            for cid, g in enumerate(groups):
                class_of[b, i, list(g)] = cid
    return class_of.to(theta_clean.device)


@torch.no_grad()
def label_classes(
    x: torch.Tensor,
    xdot: torch.Tensor,
    u: torch.Tensor | None,
    Xi: torch.Tensor,
    vocab: Vocabulary,
    cfg: DataConfig,
    chunk: int = 16,
) -> torch.Tensor:
    """Equivalence classes on the trimmed noise-free trajectory (§2.8).

    Args:
        x, xdot: ``[B, L, n]`` clean states and exact derivatives; u: ``[B, L, m]`` or None.
        Xi: ``[B, n, T]`` true regression coefficients.
    Returns:
        ``class_of: [B, n, T]`` (see :func:`equivalence_classes`).
    """
    w = cfg.sg_window
    out = []
    for s in range(0, x.shape[0], chunk):
        sl = slice(s, s + chunk)
        uc = trim(u[sl], w) if u is not None else None
        th = eval_theta(vocab, trim(x[sl], w), trim(xdot[sl], w), uc)
        out.append(equivalence_classes(th, Xi[sl] != 0, cfg.equiv_cos, cfg.equiv_min_norm))
    return torch.cat(out, 0)


def max_class_size(class_of: torch.Tensor) -> torch.Tensor:
    """Size of the largest equivalence class in each example. ``[B, n, T] -> [B]``."""
    B, n, T = class_of.shape
    ids = class_of.clamp_min(0) + (torch.arange(n, device=class_of.device) * T).view(1, n, 1)
    counts = torch.zeros(B, n * T, dtype=torch.long, device=class_of.device)
    counts.scatter_add_(1, ids.flatten(1), (class_of >= 0).long().flatten(1))
    return counts.max(1).values


def class_size_cap(T: int, cfg: DataConfig) -> int:
    """Largest allowed equivalence class:
    ``min(max_class_ceiling, max(ceil(max_class_frac * T), max_class_floor))``.

    v1 values give 4, 4, 5, 6 for n = 1, 2 and 8 for n = 3, 4.
    """
    return min(cfg.max_class_ceiling, max(math.ceil(cfg.max_class_frac * T), cfg.max_class_floor))


def oversized_classes(class_of: torch.Tensor, cfg: DataConfig) -> torch.Tensor:
    """``[B]`` bool: some equivalence class exceeds :func:`class_size_cap`."""
    return max_class_size(class_of) > class_size_cap(class_of.shape[-1], cfg)
