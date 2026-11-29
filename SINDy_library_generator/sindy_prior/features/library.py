"""Library matrix Θ (DESIGN §6.1): every vocabulary term evaluated with SymPy ``lambdify`` -> torch."""
from __future__ import annotations

from functools import lru_cache

import sympy as sp
import torch

from ..vocab.vocabulary import Vocabulary, get_vocab

_TORCH_MODULE = {"sin": torch.sin, "cos": torch.cos}


@lru_cache(maxsize=None)
def _theta_fn(n: int, m: int, D0: int):
    v = get_vocab(n, m, D0)
    return sp.lambdify(list(v.syms.all), v.terms, modules=[_TORCH_MODULE])


def theta(vocab: Vocabulary, x: torch.Tensor, dx: torch.Tensor, u: torch.Tensor | None = None) -> torch.Tensor:
    """Evaluate Θ on raw (smoothed) data.

    Args:
        x, dx: ``[..., n]`` states and derivative estimates; u: ``[..., m]`` or None.
    Returns:
        ``Theta: [..., T]``.
    """
    fn = _theta_fn(vocab.n, vocab.m, vocab.D0)
    args = [x[..., j] for j in range(vocab.n)] + [dx[..., j] for j in range(vocab.n)]
    if vocab.m > 0:
        assert u is not None
        args += [u[..., k] for k in range(vocab.m)]
    ref = x[..., 0]
    # constant terms come back as Python numbers; broadcast them to a column
    cols = [c.expand_as(ref) if isinstance(c, torch.Tensor) else torch.full_like(ref, float(c)) for c in fn(*args)]
    return torch.stack(cols, dim=-1)
