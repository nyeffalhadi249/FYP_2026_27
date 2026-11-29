"""Numeric screening statistics per (row i, term t) (DESIGN §6.2). Six features."""
from __future__ import annotations

import torch

STAT_NAMES = ("rho", "abs_rho", "fisher_z", "resid_corr", "log_std", "max_collin")


def _unit_columns(A: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Centre along dim -2 and scale each column to unit norm (zero columns stay zero)."""
    A = A - A.mean(-2, keepdim=True)
    nrm = A.norm(dim=-2, keepdim=True)
    return torch.where(nrm > eps, A / nrm.clamp_min(eps), torch.zeros_like(A))


@torch.no_grad()
def screening_stats(theta: torch.Tensor, Y: torch.Tensor, top_k: int = 64, resid_terms: int = 5) -> torch.Tensor:
    """Screening statistics.

    Args:
        theta: ``[B, N, T]`` raw library on the subsampled points.
        Y: ``[B, N, n]`` targets (derivative estimates).
        top_k: K for the max-collinearity feature (``min(top_k, T)``).
        resid_terms: number of top-|rho| terms for the residual OLS (``min(5, T-1)`` if T small).
    Returns:
        ``S: [B, n, T, 6]`` in the order of ``STAT_NAMES`` (unstandardised).
    """
    B, N, T = theta.shape
    n = Y.shape[-1]
    Th = _unit_columns(theta)  # [B, N, T]
    Yh = _unit_columns(Y)  # [B, N, n]

    rho = torch.einsum("bnt,bni->bit", Th, Yh)  # [B, n, T]
    abs_rho = rho.abs()
    fisher = torch.atanh(rho.clamp(-0.999, 0.999)) * (max(N - 3, 1) ** 0.5)

    # residual correlation: OLS of y_i on its top-k5 terms by |rho| (unit-norm columns, small ridge)
    k5 = resid_terms if T >= resid_terms else max(T - 1, 1)
    top5 = abs_rho.topk(k5, dim=-1).indices  # [B, n, k5]
    A = torch.gather(Th.unsqueeze(1).expand(B, n, N, T), 3, top5.unsqueeze(2).expand(B, n, N, k5))  # [B, n, N, k5]
    y = Yh.permute(0, 2, 1).unsqueeze(-1)  # [B, n, N, 1]
    # pseudo-inverse: the top terms can be exactly collinear (rank-deficient Gram matrix)
    G = A.transpose(-1, -2) @ A
    beta = torch.linalg.pinv(G, rtol=1e-6, hermitian=True) @ (A.transpose(-1, -2) @ y)
    r = (y - A @ beta).squeeze(-1)  # [B, n, N]
    r = r - r.mean(-1, keepdim=True)
    rn = r.norm(dim=-1, keepdim=True)
    r = torch.where(rn > 1e-12, r / rn.clamp_min(1e-12), torch.zeros_like(r))
    resid = torch.einsum("bnt,bin->bit", Th, r)

    # raw log-std
    log_std = torch.log(theta.std(dim=1).clamp_min(1e-8))  # [B, T]
    log_std = log_std.unsqueeze(1).expand(B, n, T)

    # max collinearity with the top-K terms of row i (excluding t itself)
    K = min(top_k, T)
    topK = abs_rho.topk(K, dim=-1).indices  # [B, n, K]
    ThK = torch.gather(Th.unsqueeze(1).expand(B, n, N, T), 3, topK.unsqueeze(2).expand(B, n, N, K))  # [B, n, N, K]
    C = torch.einsum("bnt,bink->bitk", Th, ThK).abs()  # [B, n, T, K]
    self_mask = topK.unsqueeze(2) == torch.arange(T, device=theta.device).view(1, 1, T, 1)
    C = C.masked_fill(self_mask, 0.0)
    max_col = C.max(-1).values

    return torch.stack([rho, abs_rho, fisher, resid, log_std, max_col], dim=-1)
