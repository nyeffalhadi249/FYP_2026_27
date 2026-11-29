"""Batched fixed-step RK4 for (I + D~(x)) xdot = N(x, u) (DESIGN §2.6).

Systems are given in *regression form*: ``xdot_i = sum_t Xi[i, t] * term_t(x, xdot, u)``
over the bucket vocabulary. Category-(b) terms ``F_t(x) * xdot_j`` move to the
left-hand side, so

    N_i(x, u)   = sum_{t not in (b)}       Xi[i, t] F_t(x, u)
    D~_ij(x)    = - sum_{t in (b), j(t)=j} Xi[i, t] F_t(x)

and every RK stage solves ``(I + D~) xdot = N`` with a batched linear solve.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ..vocab.vocabulary import Vocabulary


@dataclass
class BatchedSystem:
    """A batch of systems from one bucket.

    Attributes:
        vocab: bucket vocabulary (T terms).
        Xi: ``[B, n, T]`` regression-form coefficients.
    """

    vocab: Vocabulary
    Xi: torch.Tensor

    def __post_init__(self):
        v = self.vocab
        dev, dt = self.Xi.device, self.Xi.dtype
        deriv = torch.as_tensor(v.deriv_index, device=dev)
        self._is_b = deriv >= 0  # [T]
        onehot = torch.zeros(v.T, v.n, device=dev, dtype=dt)
        idx = torch.nonzero(self._is_b).squeeze(-1)
        onehot[idx, deriv[idx]] = 1.0
        self._onehot = onehot  # [T, n]
        self._XiN = self.Xi * (~self._is_b).to(dt)  # [B, n, T]
        self._XiB = self.Xi * self._is_b.to(dt)
        self.is_rational = bool((self._XiB != 0).any())

    @property
    def B(self) -> int:
        return self.Xi.shape[0]

    @property
    def n(self) -> int:
        return self.vocab.n

    def lhs_rhs(self, x: torch.Tensor, u: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``M = I + D~(x)`` and ``N(x, u)``.

        Args:
            x: ``[B, ..., n]``; u: ``[B, ..., m]`` or None.
        Returns:
            M: ``[B, ..., n, n]``, N: ``[B, ..., n]``.
        """
        F = self.vocab.evaluate_factors(x, u)  # [B, ..., T]
        extra = x.dim() - 2
        XiN = self._XiN.view(self.B, *([1] * extra), self.n, -1)
        XiB = self._XiB.view(self.B, *([1] * extra), self.n, -1)
        N = (XiN * F.unsqueeze(-2)).sum(-1)  # [B, ..., n]
        Dt = -((XiB * F.unsqueeze(-2)) @ self._onehot)  # [B, ..., n, n]
        eye = torch.eye(self.n, device=x.device, dtype=x.dtype)
        return eye + Dt, N

    def xdot(self, x: torch.Tensor, u: torch.Tensor | None) -> torch.Tensor:
        """Solve ``(I + D~) xdot = N``. ``x: [B, ..., n] -> [B, ..., n]``."""
        M, N = self.lhs_rhs(x, u)
        if not self.is_rational:
            return N
        sol, _info = torch.linalg.solve_ex(M, N.unsqueeze(-1))
        return sol.squeeze(-1)


def rk4(
    system: BatchedSystem,
    x0: torch.Tensor,
    h: torch.Tensor,
    n_steps: int,
    steps_per_sample: int,
    u_grid: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Integrate a batch with per-system step size.

    Args:
        system: batch of B systems.
        x0: ``[B, n]`` initial conditions.
        h: ``[B]`` integration step per system.
        n_steps: number of RK4 steps (a multiple of ``steps_per_sample``).
        steps_per_sample: steps between recorded samples.
        u_grid: ``[B, 2*n_steps + 1, m]`` input on the half-step grid
            (``t_k = k h / 2``), or None if m == 0.
    Returns:
        dict with ``x: [B, S, n]``, ``xdot: [B, S, n]`` (exact, from the solve),
        ``u: [B, S, m]`` (or None), ``cond: [B, S]`` (condition number of I + D~),
        where ``S = n_steps // steps_per_sample + 1``.
    """
    assert n_steps % steps_per_sample == 0
    hb = h.view(-1, 1)
    x = x0
    xs, xds, us, conds = [], [], [], []

    def ug(k: int):
        return None if u_grid is None else u_grid[:, k]

    def record(x, k):
        u = ug(2 * k)
        M, N = system.lhs_rhs(x, u)
        if system.is_rational:
            xd = torch.linalg.solve_ex(M, N.unsqueeze(-1))[0].squeeze(-1)
            s = torch.linalg.svdvals(torch.nan_to_num(M, nan=0.0, posinf=0.0, neginf=0.0))
            c = s[..., 0] / s[..., -1].clamp_min(1e-300)
            c = torch.where(torch.isfinite(M).all(-1).all(-1), c, torch.full_like(c, float("inf")))
        else:
            xd = N
            c = torch.ones(x.shape[0], device=x.device, dtype=x.dtype)
        xs.append(x)
        xds.append(xd)
        conds.append(c)
        if u is not None:
            us.append(u)

    record(x, 0)
    f = system.xdot
    for k in range(n_steps):
        k1 = f(x, ug(2 * k))
        k2 = f(x + 0.5 * hb * k1, ug(2 * k + 1))
        k3 = f(x + 0.5 * hb * k2, ug(2 * k + 1))
        k4 = f(x + hb * k3, ug(2 * k + 2))
        x = x + (hb / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        # freeze diverged systems (they will be rejected) to avoid inf arithmetic
        bad = ~torch.isfinite(x).all(-1, keepdim=True) | (x.abs() > 1e6).any(-1, keepdim=True)
        x = torch.where(bad, torch.full_like(x, float("nan")), x)
        if (k + 1) % steps_per_sample == 0:
            record(x, k + 1)
    return {
        "x": torch.stack(xs, 1),
        "xdot": torch.stack(xds, 1),
        "u": torch.stack(us, 1) if us else None,
        "cond": torch.stack(conds, 1),
    }
