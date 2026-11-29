"""Fixed feature standardisers (DESIGN §4.5, §6.2).

Means and stds are estimated once from generated examples before training,
then frozen and saved with every checkpoint.
"""
from __future__ import annotations

import torch


class Standardizer:
    """Per-feature standardisation over the last dimension with frozen statistics.

    Accumulates sums with :meth:`update` (any leading shape, last dim = features),
    then :meth:`finalize`. ``apply(x)`` returns ``(x - mean) / std``.
    """

    def __init__(self, num_features: int):
        self.num_features = num_features
        self._n = 0
        self._s = torch.zeros(num_features, dtype=torch.float64)
        self._ss = torch.zeros(num_features, dtype=torch.float64)
        self.mean: torch.Tensor | None = None
        self.std: torch.Tensor | None = None

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        """``x: [..., F]``; non-finite rows are ignored."""
        x = x.detach().reshape(-1, self.num_features).to("cpu", torch.float64)
        x = x[torch.isfinite(x).all(-1)]
        self._n += x.shape[0]
        self._s += x.sum(0)
        self._ss += (x * x).sum(0)

    def finalize(self, min_std: float = 1e-6) -> "Standardizer":
        assert self._n > 1, "no data accumulated"
        mean = self._s / self._n
        var = (self._ss / self._n - mean * mean).clamp_min(0.0)
        self.mean = mean.float()
        self.std = var.sqrt().clamp_min(min_std).float()
        return self

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        """``x: [..., F] -> [..., F]``."""
        assert self.mean is not None, "standardizer not fitted"
        return (x - self.mean.to(x)) / self.std.to(x)

    def state_dict(self) -> dict:
        return {"mean": self.mean, "std": self.std, "num_features": self.num_features}

    @classmethod
    def from_state_dict(cls, d: dict) -> "Standardizer":
        s = cls(d["num_features"])
        s.mean, s.std = d["mean"], d["std"]
        return s
