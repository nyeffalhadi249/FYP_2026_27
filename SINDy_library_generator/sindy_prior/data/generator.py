"""Synthetic system generator (DESIGN §2.1-§2.6).

Two parts:

- :func:`sample_spec` draws the *structure* of one system (second-order layout,
  state types, right-hand side, derivative coupling) as SymPy terms with
  coefficients. Pure Python/NumPy.
- :func:`simulate` integrates a batch of specs from one bucket with the
  time-scale-adaptive procedure of §2.6 and applies the rejection rules.

Systems are stored in *regression form* (``xdot_i = sum coef * term``); a
derivative-coupling entry ``D~_ij = d * theta(x)`` is stored as the term
``theta(x) * dx_j`` with coefficient ``-d``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import sympy as sp
import torch

from ..config import DataConfig
from ..vocab.vocabulary import Vocabulary
from .inputs import sample_inputs
from .integrate import BatchedSystem, rk4

ANGLE, LINEAR, VELOCITY = "angle", "linear", "velocity"


@dataclass
class SystemSpec:
    """One system in regression form.

    rows[i]: list of ``(coef, expr)`` with ``xdot_i = sum coef * expr``.
    state_types[i]: "angle" | "linear" | "velocity".
    kinematic[i]: row i is exactly ``xdot_i = x_{vel(i)}``.
    """

    n: int
    m: int
    rows: list[list[tuple[float, sp.Expr]]]
    state_types: list[str]
    kinematic: list[bool]
    second_order: bool = False
    rational: bool = False
    pairs: list[tuple[int, int]] = field(default_factory=list)  # (position, velocity)
    name: str = ""

    def row_expr(self, i: int) -> sp.Expr:
        return sp.Add(*[c * e for c, e in self.rows[i]])

    def __str__(self) -> str:
        lines = [f"SystemSpec(n={self.n}, m={self.m}, types={self.state_types}, rational={self.rational})"]
        for i in range(self.n):
            lines.append(f"  dx{i + 1} = {sp.sstr(self.row_expr(i), full_prec=False)}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# structure sampling
# ---------------------------------------------------------------------------


def _type_masks(vocab: Vocabulary):
    cache = vocab.__dict__.setdefault("_type_masks", None)
    if cache is None:
        T, n = vocab.T, vocab.n
        trig = np.zeros((T, n), bool)
        poly = np.zeros((T, n), bool)
        for t, inf in enumerate(vocab.info):
            trig[t, list(inf.trig_states)] = True
            poly[t, list(inf.poly_states)] = True
        cache = dict(
            trig=trig,
            poly=poly,
            cat=vocab.categories,
            deriv=vocab.deriv_index,
            inp=np.array([i.input for i in vocab.info]),
        )
        vocab.__dict__["_type_masks"] = cache
    return cache


def allowed_terms(vocab: Vocabulary, state_types: list[str]) -> np.ndarray:
    """``[T]`` bool: terms whose trig atoms use only angle states and whose polynomial
    factors use only linear (incl. velocity) states (§2.2)."""
    tm = _type_masks(vocab)
    angle = np.array([s == ANGLE for s in state_types])
    linear = ~angle
    ok_trig = ~(tm["trig"] & ~angle[None]).any(1)
    ok_poly = ~(tm["poly"] & ~linear[None]).any(1)
    return ok_trig & ok_poly


def _weighted_choice(rng: np.random.Generator, mask: np.ndarray, w: np.ndarray, k: int) -> np.ndarray:
    idx = np.nonzero(mask)[0]
    if len(idx) == 0:
        return idx
    k = min(k, len(idx))
    p = w[idx] / w[idx].sum()
    return rng.choice(idx, size=k, replace=False, p=p)


def _coef(rng: np.random.Generator, lo: float, hi: float, log: bool = True) -> float:
    mag = math.exp(rng.uniform(math.log(lo), math.log(hi))) if log else rng.uniform(lo, hi)
    return float(mag * rng.choice([-1.0, 1.0]))


def sample_spec(vocab: Vocabulary, cfg: DataConfig, rng: np.random.Generator) -> SystemSpec:
    """Sample the structure of one system in bucket ``(vocab.n, vocab.m)`` (§2.2-§2.4)."""
    n, m = vocab.n, vocab.m
    x, dx = vocab.syms.x, vocab.syms.dx
    tm = _type_masks(vocab)
    w = np.exp(-cfg.complexity_lambda * vocab.complexity)

    # --- structure (§2.2): random assignment of positions/velocities to indices
    second = n % 2 == 0 and rng.random() < cfg.p_second_order
    types = [LINEAR] * n
    kin = [False] * n
    pairs: list[tuple[int, int]] = []
    if second:
        perm = rng.permutation(n)
        h = n // 2
        pairs = [(int(perm[j]), int(perm[h + j])) for j in range(h)]
        for p, v in pairs:
            kin[p] = True
            types[v] = VELOCITY
    for i in range(n):
        if types[i] != VELOCITY:
            types[i] = ANGLE if rng.random() < cfg.p_angle else LINEAR

    allowed = allowed_terms(vocab, types)
    rows: list[dict[sp.Expr, float]] = [dict() for _ in range(n)]

    def add(i: int, expr: sp.Expr, c: float):
        rows[i][expr] = rows[i].get(expr, 0.0) + c

    for p, v in pairs:
        add(p, x[v], 1.0)

    free_rows = [i for i in range(n) if not kin[i]]
    rhs_mask = allowed & np.isin(tm["cat"], ["a", "c"])
    for i in free_rows:
        # (§2.3) k_i ~ U{1..5} terms from (a) and (c), p ∝ exp(-lambda * complexity)
        k = int(rng.integers(1, cfg.k_max + 1))
        for t in _weighted_choice(rng, rhs_mask, w, k):
            add(i, vocab.terms[t], _coef(rng, *cfg.coef_mag_range))
        # stabiliser: -c x_i or -c x_i^3 (x_i^3 only if representable, i.e. D0 >= 3)
        if types[i] != ANGLE and rng.random() < cfg.p_stabiliser:
            c = math.exp(rng.uniform(math.log(cfg.stab_c_range[0]), math.log(cfg.stab_c_range[1])))
            cubic = rng.random() >= 0.5 and (x[i] ** 3) in vocab
            add(i, x[i] ** 3 if cubic else x[i], -c)

    # input must appear in at least one row
    if m == 1:
        has_u = any(tm["inp"][vocab.lookup(e)[1]] >= 0 for i in free_rows for e in rows[i])
        if not has_u:
            umask = allowed & (tm["cat"] == "c") & ~tm["poly"].any(1)  # tau * u
            t = _weighted_choice(rng, umask, w, 1)[0]
            add(int(rng.choice(free_rows)), vocab.terms[t], _coef(rng, *cfg.coef_mag_range))

    # --- derivative coupling (§2.4)
    rational = rng.random() < cfg.p_rational
    if rational:
        bmask = allowed & (tm["cat"] == "b") & np.isin(tm["deriv"], free_rows)
        for i in free_rows:
            k = int(rng.integers(1, 3))
            for t in _weighted_choice(rng, bmask, w, k):
                d = _coef(rng, *cfg.coupling_mag_range, log=False)
                add(i, vocab.terms[t], -d)  # D~_ij = d * theta  ->  regression coef -d

    out_rows = [[(c, e) for e, c in r.items() if c != 0.0] for r in rows]
    return SystemSpec(n, m, out_rows, types, kin, second, rational, pairs)


def sample_initial_conditions(spec: SystemSpec, cfg: DataConfig, rng: np.random.Generator) -> np.ndarray:
    """Angles ~ U[-pi, pi]; linear states (incl. velocities) ~ U[-2, 2]. Returns ``[n]``."""
    return np.array(
        [rng.uniform(-cfg.angle_ic, cfg.angle_ic) if t == ANGLE else rng.uniform(-cfg.linear_ic, cfg.linear_ic) for t in spec.state_types]
    )


# ---------------------------------------------------------------------------
# spec -> coefficient tensor
# ---------------------------------------------------------------------------


def spec_coefficients(spec: SystemSpec, vocab: Vocabulary) -> np.ndarray:
    """Regression-form coefficients ``Xi: [n, T]`` over the vocabulary.

    Every term is canonicalised with the shared canonicalisation and looked up;
    raises ``KeyError`` if a term is not in the vocabulary.
    """
    Xi = np.zeros((spec.n, vocab.T))
    for i, row in enumerate(spec.rows):
        for c, e in row:
            s, t = vocab.lookup(e)
            Xi[i, t] += c * s
    return Xi


# ---------------------------------------------------------------------------
# simulation (§2.6)
# ---------------------------------------------------------------------------

REJECT_REASONS = ("nonfinite_or_large", "low_state_var", "ill_conditioned", "low_input_var", "large_equiv_class")

InputFn = "Callable[[torch.Tensor], torch.Tensor]"  # t [B, G] -> u [B, G, m]


def characteristic_rate(x: torch.Tensor, xdot: torch.Tensor) -> torch.Tensor:
    """``r = median_t(||xdot|| / ||x - mean_t x||)``. ``x, xdot: [B, S, n] -> [B]``."""
    num = xdot.norm(dim=-1)
    den = (x - x.mean(1, keepdim=True)).norm(dim=-1)
    ratio = num / den.clamp_min(1e-12)
    return ratio.nanmedian(dim=1).values


def rejection_reasons(res: dict, cfg: DataConfig, m: int) -> torch.Tensor:
    """Boolean ``[B, 5]`` matrix of rejection reasons (order: ``REJECT_REASONS``).

    ``res`` holds ``x: [B, S, n]``, ``cond: [B, S]``, ``u: [B, S, m]`` or None.
    The variance checks use the trimmed window that the data and labels are built
    from (not the raw trajectory, whose first samples the trim discards). Systems
    that settle after an informative transient are kept; uninformative ones are
    caught by the equivalence-class cap. The last column (``large_equiv_class``) is
    filled in after labelling, see ``dataset.simulate_accepted``.
    """
    x = res["x"]
    h = cfg.sg_window // 2
    bad_val = ~torch.isfinite(x).all(-1).all(-1) | (x.abs() > cfg.max_abs).any(-1).any(-1)
    xv = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)[:, h : x.shape[1] - h]
    low_var = (xv.var(1) < cfg.min_var).any(-1)
    cond = res["cond"]
    ill = ~(torch.nan_to_num(cond, nan=float("inf")) <= cfg.max_cond).all(-1)
    if m > 0 and res["u"] is not None:
        low_u = (res["u"][:, h : x.shape[1] - h].var(1) < cfg.min_var).any(-1)
    else:
        low_u = torch.zeros_like(bad_val)
    return torch.stack([bad_val, low_var & ~bad_val, ill & ~bad_val, low_u, torch.zeros_like(bad_val)], -1)


def simulate(
    specs: list[SystemSpec],
    vocab: Vocabulary,
    cfg: DataConfig,
    x0: torch.Tensor,
    n_samples: int,
    gen: torch.Generator,
    rng: np.random.Generator,
    input_fn=None,
    dt_frac: torch.Tensor | None = None,
) -> dict:
    """Integrate a batch of systems with time-scale-adaptive sampling (§2.6).

    Args:
        specs: B systems of the same bucket.
        x0: ``[B, n]`` initial conditions (device/dtype define the computation).
        n_samples: number of output samples to record (incl. t = 0).
        input_fn: optional deterministic input ``t [B, G] -> u [B, G, m]``
            (benchmarks); otherwise inputs are sampled (§2.5).
        dt_frac: optional ``[B]`` override of ``dt_s * r`` (default ~ U[0.02, 0.2]).
    Returns:
        dict with ``x, xdot: [B, S, n]``, ``u: [B, S, m] | None``, ``cond: [B, S]``,
        ``dt: [B]`` sample interval, ``rate: [B]``, ``reasons: [B, 5]``,
        ``accept: [B]``, ``Xi: [B, n, T]``.
    """
    dev, dtype = x0.device, x0.dtype
    B, m = len(specs), vocab.m
    Xi = torch.as_tensor(np.stack([spec_coefficients(s, vocab) for s in specs]), device=dev, dtype=dtype)
    system = BatchedSystem(vocab, Xi)

    def make_u(h: torch.Tensor, n_steps: int, r: torch.Tensor):
        if m == 0:
            return None
        t = h.view(-1, 1) / 2 * torch.arange(2 * n_steps + 1, device=dev, dtype=dtype).view(1, -1)
        if input_fn is not None:
            return input_fn(t)
        return sample_inputs(t, r, gen, cfg.input_amp_range)

    # pilot run at a fixed step, with inputs generated for unit time scale
    hp = torch.full((B,), cfg.pilot_dt, device=dev, dtype=dtype)
    pilot = rk4(system, x0, hp, cfg.pilot_steps, 4, make_u(hp, cfg.pilot_steps, torch.ones(B, device=dev, dtype=dtype)))
    r = characteristic_rate(pilot["x"], pilot["xdot"])
    r = torch.nan_to_num(r, nan=1.0).clamp(*cfg.rate_clip)

    if dt_frac is None:
        lo, hi = cfg.dt_frac_range
        dt_frac = torch.as_tensor(rng.uniform(lo, hi, size=B), device=dev, dtype=dtype)
    dt_s = dt_frac / r
    h = dt_s / cfg.substeps
    n_steps = (n_samples - 1) * cfg.substeps
    res = rk4(system, x0, h, n_steps, cfg.substeps, make_u(h, n_steps, r))

    reasons = rejection_reasons(res, cfg, m)
    pilot_bad = ~torch.isfinite(pilot["x"]).all(-1).all(-1)
    reasons[:, 0] |= pilot_bad
    res.update(dt=dt_s, rate=r, reasons=reasons, accept=~reasons.any(-1), Xi=Xi)
    return res
