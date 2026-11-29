"""Batch assembly (DESIGN §2.1 steps 1-7) and fixed dataset I/O.

A batch always holds a single bucket (§3.6). Keys of a batch dict:

- ``Z: [B, N, V]`` raw (smoothed) grid ``[x, dx_hat, u]`` at the subsampled points
- ``scale: [B, V, 4]`` scale stats on the full processed trajectory (§4.5, unstandardised)
- ``theta: [B, N, T]`` library on Z (§6.1);  ``Y: [B, N, n]`` targets
- ``stats: [B, n, T, 6]`` screening stats (§6.2, unstandardised)
- ``labels: [B, n, T]`` float equivalence-class labels;  ``class_of: [B, n, T]`` long
- ``true_mask: [B, n, T]`` bool;  ``Xi: [B, n, T]`` true regression coefficients
- ``roles: [V]``, ``ids: [V]`` (0 state / 1 deriv / 2 input; shared state ids)
- ``dt, rate, sigma_rel: [B]``, ``rational: [B]`` bool, ``specs``: list of SystemSpec
"""
from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from ..config import DataConfig
from ..features.library import theta as eval_theta
from ..features.scale_stats import scale_stats
from ..features.screening import screening_stats
from ..utils import make_rngs
from ..vocab.vocabulary import Vocabulary, get_vocab
from .generator import REJECT_REASONS, SystemSpec, sample_initial_conditions, sample_spec, simulate
from .labels import label_classes, oversized_classes
from .measure import measure


def roles_and_ids(n: int, m: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``roles [V]`` (0 state, 1 deriv, 2 input) and ``ids [V]`` (x_j, dx_j share id j)."""
    roles = torch.tensor([0] * n + [1] * n + [2] * m)
    ids = torch.tensor(list(range(n)) + list(range(n)) + list(range(n, n + m)))
    return roles, ids


class RejectionLog:
    """Counts generated / rejected trajectories per bucket and reason."""

    def __init__(self):
        self.tried: Counter = Counter()
        self.rejected: Counter = Counter()
        self.reasons: dict[tuple[int, int], Counter] = {}

    def add(self, bucket: tuple[int, int], reasons: torch.Tensor) -> None:
        r = reasons.cpu()
        self.tried[bucket] += r.shape[0]
        self.rejected[bucket] += int(r.any(-1).sum())
        c = self.reasons.setdefault(bucket, Counter())
        for k, name in enumerate(REJECT_REASONS):
            c[name] += int(r[:, k].sum())

    def rate(self, bucket: tuple[int, int]) -> float:
        return self.rejected[bucket] / max(self.tried[bucket], 1)

    def rows(self) -> list[dict]:
        out = []
        for b in sorted(self.tried):
            row = {"n": b[0], "m": b[1], "tried": self.tried[b], "rejected": self.rejected[b], "rate": self.rate(b)}
            row.update(self.reasons.get(b, {}))
            out.append(row)
        return out


def _cat_results(chunks: list[dict], keep: list[torch.Tensor]) -> dict:
    out = {}
    for k in ("x", "xdot", "u", "cond", "dt", "rate", "Xi", "class_of"):
        parts = [c[k][i] for c, i in zip(chunks, keep) if c[k] is not None]
        out[k] = torch.cat(parts, 0) if parts else None
    return out


def simulate_accepted(
    vocab: Vocabulary,
    cfg: DataConfig,
    B: int,
    rng: np.random.Generator,
    gen: torch.Generator,
    device="cpu",
    dtype=torch.float32,
    log: RejectionLog | None = None,
    spec_fn=None,
) -> tuple[list[SystemSpec], dict]:
    """Sample and integrate systems until ``B`` pass the rejection rules (§2.6).

    After the trajectory checks, equivalence classes are computed for the
    surviving systems (§2.8) and examples with an oversized class are rejected
    too (reason ``large_equiv_class``).

    ``spec_fn(rng) -> SystemSpec`` overrides structure sampling (e.g. held-out compositions).
    Returns the accepted specs and the concatenated simulation results (see
    :func:`simulate`), including ``class_of: [B, n, T]``.
    """
    n_samples = 2 * cfg.N + cfg.sg_window - 1
    specs_acc: list[SystemSpec] = []
    chunks, keep = [], []
    for _ in range(cfg.max_attempts):
        need = B - len(specs_acc)
        if need <= 0:
            break
        nb = max(int(math.ceil(need * cfg.oversample)), 2)
        specs = [spec_fn(rng) if spec_fn else sample_spec(vocab, cfg, rng) for _ in range(nb)]
        x0 = torch.as_tensor(np.stack([sample_initial_conditions(s, cfg, rng) for s in specs]), device=device, dtype=dtype)
        res = simulate(specs, vocab, cfg, x0, n_samples, gen, rng)
        class_of = torch.full(res["Xi"].shape, -1, dtype=torch.long, device=device)
        cand = torch.nonzero(res["accept"]).squeeze(-1)
        if cand.numel():
            u = res["u"][cand] if res["u"] is not None else None
            co = label_classes(res["x"][cand], res["xdot"][cand], u, res["Xi"][cand], vocab, cfg)
            class_of[cand] = co
            res["reasons"][cand[oversized_classes(co, cfg)], REJECT_REASONS.index("large_equiv_class")] = True
            res["accept"] = ~res["reasons"].any(-1)
        res["class_of"] = class_of
        if log is not None:
            log.add((vocab.n, vocab.m), res["reasons"])
        idx = torch.nonzero(res["accept"]).squeeze(-1)[:need]
        specs_acc += [specs[i] for i in idx.tolist()]
        chunks.append(res)
        keep.append(idx)
    if len(specs_acc) < B:
        raise RuntimeError(f"bucket ({vocab.n},{vocab.m}): only {len(specs_acc)}/{B} accepted after {cfg.max_attempts} attempts")
    return specs_acc, _cat_results(chunks, keep)


def process(
    specs: list[SystemSpec],
    sim: dict,
    vocab: Vocabulary,
    cfg: DataConfig,
    gen: torch.Generator,
    sigma_rel: torch.Tensor | None = None,
    n_points: int | None = None,
) -> dict:
    """Measurement, labels, scale stats and subsampling (§2.7, §2.8, §4.5).

    Args:
        sim: integrator output with ``x, xdot: [B, L, n]``, ``u: [B, L, m] | None``,
            ``dt: [B]`` (plus anything else, passed through).
        sigma_rel: ``[B]`` noise levels; default ~ U[0, sigma_rel_max].
        n_points: number of subsampled points (default ``cfg.N``).
    Returns:
        a batch dict without ``theta``/``stats`` (see :func:`add_features`).
    """
    x, xdot, u, dt = sim["x"], sim["xdot"], sim["u"], sim["dt"]
    B, dev, dtype = x.shape[0], x.device, x.dtype
    N = n_points or cfg.N
    if sigma_rel is None:
        sigma_rel = cfg.sigma_rel_max * torch.rand(B, generator=gen, device=dev, dtype=dtype)
    meas = measure(x, u, dt, sigma_rel, gen, cfg.sg_window, cfg.sg_order)

    # labels: equivalence classes on the noise-free trajectory with exact xdot (§2.8),
    # reused from the acceptance loop when available
    true_mask = sim["Xi"] != 0
    class_of = sim.get("class_of")
    if class_of is None:
        class_of = label_classes(x, xdot, u, sim["Xi"], vocab, cfg)

    parts = [meas["x"], meas["dx"]] + ([meas["u"]] if meas["u"] is not None else [])
    Z_full = torch.cat(parts, dim=-1)  # [B, L', V]
    Lp = Z_full.shape[1]
    assert Lp >= N, f"trajectory too short: {Lp} < {N}"
    sub = torch.rand(B, Lp, generator=gen, device=dev).argsort(dim=1)[:, :N]  # uniform w/o replacement
    Z = torch.gather(Z_full, 1, sub.unsqueeze(-1).expand(B, N, Z_full.shape[-1]))
    roles, ids = roles_and_ids(vocab.n, vocab.m)
    return {
        "bucket": (vocab.n, vocab.m),
        "Z": Z,
        "scale": scale_stats(Z_full),
        "labels": (class_of >= 0).to(dtype),
        "class_of": class_of,
        "true_mask": true_mask,
        "Xi": sim["Xi"],
        "roles": roles,
        "ids": ids,
        "dt": dt,
        "rate": sim.get("rate"),
        "sigma_rel": sigma_rel,
        "rational": (sim["Xi"] * torch.as_tensor(vocab.deriv_index >= 0, device=dev)).ne(0).flatten(1).any(1),
        "specs": specs,
    }


def split_grid(Z: torch.Tensor, n: int, m: int):
    """``Z: [..., V] -> x [..., n], dx [..., n], u [..., m] | None``."""
    return Z[..., :n], Z[..., n : 2 * n], (Z[..., 2 * n : 2 * n + m] if m > 0 else None)


@torch.no_grad()
def add_features(batch: dict, cfg: DataConfig, vocab: Vocabulary | None = None) -> dict:
    """Add Θ, targets and screening stats computed from the raw grid ``Z`` (§6)."""
    n, m = batch["bucket"]
    vocab = vocab or get_vocab(n, m, cfg.D0)
    x, dx, u = split_grid(batch["Z"], n, m)
    th = eval_theta(vocab, x, dx, u)
    batch["theta"] = th
    batch["Y"] = dx
    batch["stats"] = screening_stats(th, dx, cfg.top_k, cfg.resid_terms)
    return batch


def generate_batch(
    bucket: tuple[int, int],
    B: int,
    cfg: DataConfig,
    rng: np.random.Generator,
    gen: torch.Generator,
    device="cpu",
    dtype=torch.float32,
    log: RejectionLog | None = None,
    features: bool = True,
) -> dict:
    """Generate one single-bucket batch end to end."""
    vocab = get_vocab(*bucket, cfg.D0)
    specs, sim = simulate_accepted(vocab, cfg, B, rng, gen, device, dtype, log)
    batch = process(specs, sim, vocab, cfg, gen)
    return add_features(batch, cfg, vocab) if features else batch


def sample_bucket(rng: np.random.Generator, cfg: DataConfig) -> tuple[int, int]:
    """Sample a bucket with probability ∝ sqrt(T) (§3.6)."""
    buckets = [tuple(b) for b in cfg.buckets]
    w = np.array([math.sqrt(get_vocab(n, m, cfg.D0).T) for n, m in buckets])
    return buckets[rng.choice(len(buckets), p=w / w.sum())]


# ---------------------------------------------------------------------------
# fixed validation / test sets
# ---------------------------------------------------------------------------

_DERIVED = ("theta", "Y", "stats")


def generate_fixed_set(bucket, n_examples: int, cfg: DataConfig, seed: int, batch_size: int = 64, device="cpu", dtype=torch.float32):
    """Deterministic set of examples for one bucket (features not included)."""
    rng, gen = make_rngs(seed, device)
    out = []
    log = RejectionLog()
    left = n_examples
    while left > 0:
        b = min(batch_size, left)
        out.append(generate_batch(bucket, b, cfg, rng, gen, device, dtype, log, features=False))
        left -= b
    return out, log


def save_set(path: str | Path, batches: list[dict], seed: int, cfg: DataConfig) -> None:
    """Save batches (without the derived Θ/stats, which are recomputed on load) with their seed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    slim = [{k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in b.items() if k not in _DERIVED} for b in batches]
    torch.save({"seed": seed, "data_cfg": cfg.__dict__, "batches": slim}, path)


def load_set(path: str | Path, cfg: DataConfig, device="cpu", features: bool = True) -> tuple[list[dict], int]:
    obj = torch.load(path, map_location=device, weights_only=False)
    batches = obj["batches"]
    if features:
        batches = [add_features(b, cfg) for b in batches]
    return batches, obj["seed"]
