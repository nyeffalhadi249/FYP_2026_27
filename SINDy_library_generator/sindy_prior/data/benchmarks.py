"""Held-out benchmark systems (DESIGN §0.3), never used in training.

Each system is written as ``M(x) xdot = f(x, u)`` in its natural form and then
normalised to the canonical form of §0.1: ``M0`` is the constant part of ``M``,
``D~ = M0^{-1}(M - M0)`` and ``N = M0^{-1} f``. Row i in regression form is
``xdot_i = N_i - sum_j D~_ij xdot_j``, expanded (trig arguments untouched) and
split into canonical terms with the shared canonicalisation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import sympy as sp
import torch

from ..config import DataConfig
from ..vocab.canonical import split_terms
from ..vocab.grammar import bucket_symbols
from ..vocab.vocabulary import get_vocab
from .generator import ANGLE, LINEAR, VELOCITY, SystemSpec, simulate


@dataclass
class Benchmark:
    name: str
    n: int
    m: int
    M: sp.Matrix  # [n, n] mass/coupling matrix in x
    f: sp.Matrix  # [n, 1] right-hand side in x, u
    state_types: list[str]
    kinematic: list[bool]
    x0: Callable[[np.random.Generator], np.ndarray]
    input_fn: Callable[[torch.Tensor], torch.Tensor] | None = None  # t [B, G] -> u [B, G, 1]
    form: str = "explicit"


def _constant_part(e: sp.Expr) -> sp.Expr:
    return sp.Add(*[t for t in sp.Add.make_args(sp.expand(e, trig=False)) if not t.free_symbols])


def canonical_spec(bm: Benchmark) -> SystemSpec:
    """Normalise a benchmark to the canonical regression form (§0.1)."""
    syms = bucket_symbols(bm.n, bm.m)
    M0 = bm.M.applyfunc(_constant_part)
    assert M0.det() != 0, f"{bm.name}: constant part of M is singular"
    M0i = M0.inv()
    Dt = (M0i * (bm.M - M0)).applyfunc(lambda e: sp.expand(e, trig=False))
    Nv = (M0i * bm.f).applyfunc(lambda e: sp.expand(e, trig=False))
    rows = []
    for i in range(bm.n):
        expr = Nv[i] - sum(Dt[i, j] * syms.dx[j] for j in range(bm.n))
        rows.append(split_terms(expr))
    return SystemSpec(
        bm.n, bm.m, rows, list(bm.state_types), list(bm.kinematic),
        second_order=any(bm.kinematic), rational=bm.form == "rational", name=bm.name,
    )


def _cos_input(omega: float, amp: float = 1.0, offset: float = 0.0):
    return lambda t: (offset + amp * torch.cos(omega * t)).unsqueeze(-1)


def _multisine_input(freqs, amps, phases):
    def fn(t):
        u = sum(a * torch.sin(w * t + p) for w, a, p in zip(freqs, amps, phases))
        return u.unsqueeze(-1)

    return fn


def _uniform_ic(lo, hi, k):
    return lambda r: r.uniform(lo, hi, size=k)


def build_benchmarks() -> dict[str, Benchmark]:
    """All §0.3 systems with standard parameter values."""
    B: dict[str, Benchmark] = {}
    S = bucket_symbols

    # Lorenz (3, 0)
    x, y, z = S(3, 0).x
    s_, r_, b_ = 10.0, 28.0, sp.Rational(8, 3)
    B["lorenz"] = Benchmark(
        "lorenz", 3, 0, sp.eye(3), sp.Matrix([s_ * (y - x), x * (r_ - z) - y, x * y - b_ * z]),
        [LINEAR] * 3, [False] * 3, lambda r: np.array([r.uniform(-8, 8), r.uniform(-8, 8), r.uniform(15, 35)]),
    )

    # Lotka-Volterra (2, 0)
    x, y = S(2, 0).x
    a_, bb, d_, g_ = sp.Rational(2, 3), sp.Rational(4, 3), 1.0, 1.0
    B["lotka_volterra"] = Benchmark(
        "lotka_volterra", 2, 0, sp.eye(2), sp.Matrix([a_ * x - bb * x * y, d_ * x * y - g_ * y]),
        [LINEAR] * 2, [False] * 2, _uniform_ic(0.5, 2.0, 2),
    )

    # Van der Pol (2, 0): x' = y, y' = mu (1 - x^2) y - x
    mu = 1.0
    B["van_der_pol"] = Benchmark(
        "van_der_pol", 2, 0, sp.eye(2), sp.Matrix([y, mu * (1 - x**2) * y - x]),
        [LINEAR, VELOCITY], [True, False], _uniform_ic(-2.0, 2.0, 2),
    )

    # Forced Duffing (2, 1): x' = v, v' = -delta v - alpha x - beta x^3 + gamma u, u = cos(omega t)
    x, v = S(2, 1).x
    (u,) = S(2, 1).u
    dl, al, be, ga, om = 0.3, -1.0, 1.0, 0.5, 1.2
    B["duffing"] = Benchmark(
        "duffing", 2, 1, sp.eye(2), sp.Matrix([v, -dl * v - al * x - be * x**3 + ga * u]),
        [LINEAR, VELOCITY], [True, False], _uniform_ic(-1.5, 1.5, 2), _cos_input(om),
    )

    # Kuramoto, 3 oscillators (3, 0): th_i' = w_i + K/3 sum_j sin(th_j - th_i)
    th = S(3, 0).x
    w, K = (1.0, 1.3, 1.7), 1.0
    f = sp.Matrix([w[i] + K / 3 * sum(sp.sin(th[j] - th[i]) for j in range(3) if j != i) for i in range(3)])
    B["kuramoto"] = Benchmark("kuramoto", 3, 0, sp.eye(3), f, [ANGLE] * 3, [False] * 3, _uniform_ic(-math.pi, math.pi, 3))

    # Michaelis-Menten with inflow (1, 1): (K + s) s' = -V s + K u
    (s,) = S(1, 1).x
    (u,) = S(1, 1).u
    Vm, Km = 1.0, 0.5
    B["michaelis_menten"] = Benchmark(
        "michaelis_menten", 1, 1, sp.Matrix([[Km + s]]), sp.Matrix([-Vm * s + Km * u]),
        [LINEAR], [False], _uniform_ic(0.1, 2.0, 1), _cos_input(0.7, amp=0.3, offset=0.6), form="rational",
    )

    # Pendulum (2, 0): th' = w, w' = -(g/L) sin th
    th, om_ = S(2, 0).x
    B["pendulum"] = Benchmark(
        "pendulum", 2, 0, sp.eye(2), sp.Matrix([om_, -9.81 * sp.sin(th)]),
        [ANGLE, VELOCITY], [True, False], lambda r: np.array([r.uniform(-2.5, 2.5), r.uniform(-1, 1)]),
    )

    # Cart-pole (4, 1), states (x, th, v, w), th from upright, force u on the cart:
    #   (Mc + mp) v' + mp l cos th w' = mp l sin th w^2 + u
    #   mp l cos th v' + mp l^2 w'    = mp g l sin th
    xc, th, vc, wc = S(4, 1).x
    (u,) = S(4, 1).u
    Mc, mp, l, g = 1.0, 0.1, 0.5, 9.81
    Mm = sp.Matrix([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, Mc + mp, mp * l * sp.cos(th)], [0, 0, mp * l * sp.cos(th), mp * l**2]])
    f = sp.Matrix([vc, wc, mp * l * sp.sin(th) * wc**2 + u, mp * g * l * sp.sin(th)])
    B["cart_pole"] = Benchmark(
        "cart_pole", 4, 1, Mm, f, [LINEAR, ANGLE, VELOCITY, VELOCITY], [True, True, False, False],
        lambda r: np.array([r.uniform(-1, 1), r.uniform(-math.pi, math.pi), r.uniform(-1, 1), r.uniform(-1, 1)]),
        _multisine_input((1.3, 3.1, 0.6), (2.0, 1.0, 1.5), (0.0, 0.5, 1.0)), form="rational",
    )

    # Double pendulum (4, 0), states (th1, th2, w1, w2), angles from the downward vertical:
    #   (m1+m2) l1 w1' + m2 l2 cos(th1-th2) w2' = -m2 l2 w2^2 sin(th1-th2) - (m1+m2) g sin th1
    #   m2 l2 w2' + m2 l1 cos(th1-th2) w1'      =  m2 l1 w1^2 sin(th1-th2) - m2 g sin th2
    t1, t2, w1, w2 = S(4, 0).x
    m1, m2, l1, l2 = 1.0, 1.0, 1.0, 1.0
    c12, s12 = sp.cos(t1 - t2), sp.sin(t1 - t2)
    Mm = sp.Matrix([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, (m1 + m2) * l1, m2 * l2 * c12], [0, 0, m2 * l1 * c12, m2 * l2]])
    f = sp.Matrix([w1, w2, -m2 * l2 * w2**2 * s12 - (m1 + m2) * g * sp.sin(t1), m2 * l1 * w1**2 * s12 - m2 * g * sp.sin(t2)])
    B["double_pendulum"] = Benchmark(
        "double_pendulum", 4, 0, Mm, f, [ANGLE, ANGLE, VELOCITY, VELOCITY], [True, True, False, False],
        lambda r: np.array([r.uniform(-2, 2), r.uniform(-2, 2), r.uniform(-1, 1), r.uniform(-1, 1)]), form="rational",
    )
    return B


BENCHMARKS = build_benchmarks()


def simulate_benchmark(
    name: str,
    n_samples: int,
    cfg: DataConfig,
    gen: torch.Generator,
    rng: np.random.Generator,
    n_traj: int = 1,
    dt_frac: float = 0.05,
    device="cpu",
    dtype=torch.float64,
) -> tuple[list[SystemSpec], dict]:
    """Simulate a benchmark with the same integrator and time-scale rule as the generator.

    Returns ``(specs, sim)`` with ``n_samples + sg_window - 1`` raw samples per trajectory,
    ready for :func:`sindy_prior.data.dataset.process` (same measurement function).
    """
    bm = BENCHMARKS[name]
    spec = canonical_spec(bm)
    vocab = get_vocab(bm.n, bm.m, cfg.D0)
    specs = [spec] * n_traj
    x0 = torch.as_tensor(np.stack([bm.x0(rng) for _ in range(n_traj)]), device=device, dtype=dtype)
    frac = torch.full((n_traj,), dt_frac, device=device, dtype=dtype)
    sim = simulate(specs, vocab, cfg, x0, n_samples + cfg.sg_window - 1, gen, rng, input_fn=bm.input_fn, dt_frac=frac)
    return specs, sim
