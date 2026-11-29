"""M0 data tests: generator, labels, equivalence classes, integration, rejection, screening."""
import copy

import numpy as np
import pytest
import sympy as sp
import torch

from sindy_prior.data.benchmarks import BENCHMARKS, simulate_benchmark
from sindy_prior.data.dataset import generate_batch, process, simulate_accepted
from sindy_prior.data.generator import LINEAR, VELOCITY, SystemSpec, sample_spec, simulate
from sindy_prior.data.integrate import BatchedSystem, rk4
from sindy_prior.data.labels import true_support
from sindy_prior.data.measure import savgol
from sindy_prior.features.library import theta
from sindy_prior.features.screening import screening_stats
from sindy_prior.utils import make_rngs
from sindy_prior.vocab.vocabulary import BUCKETS, get_vocab

DT = torch.float64


# --------------------------------------------------------------------------- generator


@pytest.mark.parametrize("bucket", BUCKETS)
def test_generator_terms_in_vocab(bucket, data_cfg64):
    v = get_vocab(*bucket, data_cfg64.D0)
    rng = np.random.default_rng(123)
    specs = [sample_spec(v, data_cfg64, rng) for _ in range(1000)]
    sup = true_support(specs, v)  # raises KeyError if any true term is missing
    assert sup.shape == (1000, v.n, v.T)
    assert (sup.sum(-1) >= 1).all(), "every row has at least one true term"
    if v.m == 1:
        inp = np.array([i.input >= 0 for i in v.info])
        assert (sup[:, :, inp].any(-1).any(-1)).all(), "input appears in every system"


def _ols_rel_residual(th: torch.Tensor, y: torch.Tensor, support: torch.Tensor) -> float:
    A = th[:, support]
    beta = torch.linalg.lstsq(A, y.unsqueeze(-1)).solution
    return float((A @ beta - y.unsqueeze(-1)).norm() / y.norm())


@pytest.mark.parametrize("rational", [False, True])
@pytest.mark.parametrize("bucket", [(1, 1), (2, 0), (3, 1), (4, 0)])
def test_labels_match_dynamics(bucket, rational, data_cfg64):
    cfg = copy.deepcopy(data_cfg64)
    cfg.p_rational = 1.0 if rational else 0.0
    cfg.p_second_order = 0.5
    v = get_vocab(*bucket, cfg.D0)
    rng, gen = make_rngs(7)
    specs, sim = simulate_accepted(v, cfg, 4, rng, gen, dtype=DT)
    th = theta(v, sim["x"], sim["xdot"], sim["u"])  # noise-free data, exact xdot
    for b, s in enumerate(specs):
        assert s.rational == rational
        for i in range(v.n):
            sup = sim["Xi"][b, i] != 0
            res = _ols_rel_residual(th[b], sim["xdot"][b, :, i], sup)
            assert res < 1e-6, (s, i, res)
            # the stored coefficients themselves reproduce xdot
            pred = th[b] @ sim["Xi"][b, i]
            assert float((pred - sim["xdot"][b, :, i]).norm() / sim["xdot"][b, :, i].norm()) < 1e-9


@pytest.mark.parametrize("name", list(BENCHMARKS))
def test_benchmark_simulation(name, data_cfg64):
    """Benchmarks integrate cleanly and their canonical form reproduces xdot."""
    rng, gen = make_rngs(3)
    specs, sim = simulate_benchmark(name, 100, data_cfg64, gen, rng, n_traj=2)
    assert bool(sim["accept"].all()), sim["reasons"]
    v = get_vocab(specs[0].n, specs[0].m, data_cfg64.D0)
    th = theta(v, sim["x"], sim["xdot"], sim["u"])
    for b in range(2):
        for i in range(v.n):
            sup = sim["Xi"][b, i] != 0
            assert _ols_rel_residual(th[b], sim["xdot"][b, :, i], sup) < 1e-6


# --------------------------------------------------------------------------- equivalence classes


def _manual(n, m, rows, types, kin=None, pairs=()):
    v = get_vocab(n, m, 3)
    rows = [[(float(c), sp.sympify(e, locals={str(s): s for s in v.syms.all})) for c, e in r] for r in rows]
    return SystemSpec(n, m, rows, types, kin or [False] * n, bool(pairs), False, list(pairs)), v


def test_equivalence_classes(data_cfg64):
    # second-order: x1 position, x2 velocity; x1' = x2, x2' = -x1 - 0.5 x1 x2 - 0.1 x2 + 0.3 cos(x1)
    spec, v = _manual(
        2, 0,
        [[(1, "x2")], [(-1, "x1"), (-0.5, "x1*x2"), (-0.1, "x2"), (0.3, "cos(x1)")]],
        [LINEAR, VELOCITY], [True, False], [(0, 1)],
    )
    rng, gen = make_rngs(0)
    x0 = torch.tensor([[1.0, 0.5]], dtype=DT)
    sim = simulate([spec], v, data_cfg64, x0, 2 * data_cfg64.N + 10, gen, rng)
    assert bool(sim["accept"].all())
    batch = process([spec], sim, v, data_cfg64, gen)
    cls = batch["class_of"][0]
    idx = v.index
    t_true = idx[sp.Symbol("x1", real=True) * sp.Symbol("x2", real=True)]
    t_eq = v.lookup(sp.Symbol("x1", real=True) * sp.Symbol("dx1", real=True))[1]  # theta(x) * xdot_p
    t_cos = v.lookup(sp.cos(sp.Symbol("x1", real=True)))[1]
    t_cos_eq = v.lookup(sp.cos(sp.Symbol("x1", real=True)) * sp.Symbol("dx1", real=True))[1]  # not a true term's partner
    # theta(x) * dx_p and theta(x) * v land in the same class
    assert cls[1, t_true] >= 0 and cls[1, t_true] == cls[1, t_eq]
    # different true terms are different classes
    t_x1 = idx[sp.Symbol("x1", real=True)]
    assert cls[1, t_x1] >= 0 and cls[1, t_x1] != cls[1, t_true]
    assert cls[1, t_cos] >= 0
    # unrelated terms are not in any class
    for e in ["x1**2", "x2**3", "sin(x1)", "x1*x2**2", "dx2*x1"]:
        t = v.lookup(sp.sympify(e, locals={str(s): s for s in v.syms.all}))[1]
        assert cls[1, t] == -1, e
    # cos(x1) * x2 is not true here, so cos(x1) * dx1 is unlabelled
    assert cls[1, t_cos_eq] == -1
    # kinematic row: only x2 (no partner in the vocabulary)
    assert batch["labels"][0, 0].sum() == 1

    # affine-only relations and constant columns.
    # x1' = x2' = 0.5 - x2 + u  =>  x1 = x2 + 2 exactly (affine, b != 0), and
    # x1 - x2 is constant, so cos(x1 - x2), sin(x1 - x2) are constant columns.
    spec, v = _manual(2, 1, [[(0.5, "1"), (-1, "x2"), (1, "u1")], [(0.5, "1"), (-1, "x2"), (1, "u1")]], [LINEAR, LINEAR])
    sim = simulate([spec], v, data_cfg64, torch.tensor([[2.0, 0.0]], dtype=DT), 2 * data_cfg64.N + 10, gen, rng,
                   input_fn=lambda t: torch.sin(1.3 * t).unsqueeze(-1))
    cls = process([spec], sim, v, data_cfg64, gen)["class_of"][0]
    S = {str(s): s for s in v.syms.all}
    t_of = lambda e: v.lookup(sp.sympify(e, locals=S))[1]  # noqa: E731
    x1, x2 = sim["x"][0, :, 0], sim["x"][0, :, 1]
    torch.testing.assert_close(x1, x2 + 2.0)
    for i in range(2):
        # x1 = x2 + 2 is affine, not proportional: not in x2's class (correlation would merge them)
        assert cls[i, t_of("x2")] >= 0 and cls[i, t_of("x1")] == -1
        # constant columns land in the constant term's class
        c1 = cls[i, t_of("1")]
        assert c1 >= 0 and cls[i, t_of("cos(x1 - x2)")] == c1 and cls[i, t_of("sin(x1 - x2)")] == c1
        assert cls[i, t_of("x2")] != c1


# --------------------------------------------------------------------------- integration


def test_rational_integration():
    # (I + D~) xdot = N with D~ != 0:
    #   x1' = -x1 + x2 + 0.3 x1 x2'      ->  D~_12 = -0.3 x1
    #   x2' = -0.5 x1 - x2^3 + 0.2 x2 x1' + 0.4 u   ->  D~_21 = -0.2 x2
    spec, v = _manual(2, 1, [[(-1, "x1"), (1, "x2"), (0.3, "x1*dx2")], [(-0.5, "x1"), (-1, "x2**3"), (0.2, "x2*dx1"), (0.4, "u1")]], [LINEAR, LINEAR])
    from sindy_prior.data.generator import spec_coefficients

    Xi = torch.as_tensor(spec_coefficients(spec, v), dtype=DT).unsqueeze(0)
    system = BatchedSystem(v, Xi)
    assert system.is_rational
    h, steps = 2e-3, 1000
    t = h / 2 * torch.arange(2 * steps + 1, dtype=DT).view(1, -1)
    u_grid = torch.sin(1.3 * t).unsqueeze(-1)
    res = rk4(system, torch.tensor([[1.0, -0.5]], dtype=DT), torch.tensor([h], dtype=DT), steps, 1, u_grid)
    x, u = res["x"][0], res["u"][0]
    # 4th-order central differences of the integrated trajectory
    xd = (-x[4:] + 8 * x[3:-1] - 8 * x[1:-3] + x[:-4]) / (12 * h)
    xm, um = x[2:-2], u[2:-2]
    M, N = system.lhs_rhs(xm.unsqueeze(0), um.unsqueeze(0))
    lhs = (M[0] @ xd.unsqueeze(-1)).squeeze(-1)
    rel = float((lhs - N[0]).norm() / N[0].norm())
    assert rel < 1e-6, rel
    # D~ is genuinely non-zero along the trajectory
    assert float((M[0] - torch.eye(2, dtype=DT)).abs().max()) > 0.05
    # the recorded exact xdot satisfies the same identity
    torch.testing.assert_close(res["xdot"][0, 2:-2], xd, rtol=1e-6, atol=1e-6)


# --------------------------------------------------------------------------- rejection


def test_rejection(data_cfg64):
    cfg = data_cfg64
    L = 2 * cfg.N + 10
    rng, gen = make_rngs(0)
    # blow-up: x' = x^2 + 1 (finite-time singularity)
    s_blow, v1 = _manual(1, 0, [[(1, "x1**2"), (1, "1")]], [LINEAR])
    # constant: x' = sin(x), x(0) = 0 (equilibrium)
    s_const, _ = _manual(1, 0, [[(1, "sin(x1)")]], [LINEAR])
    # healthy control: rotating angle x' = 1 + 0.5 sin(x)
    s_ok, _ = _manual(1, 0, [[(1, "1"), (0.5, "sin(x1)")]], [LINEAR])
    x0 = torch.tensor([[1.0], [0.0], [1.0]], dtype=DT)
    res = simulate([s_blow, s_const, s_ok], v1, cfg, x0, L, gen, rng)
    r = res["reasons"]
    assert r[0, 0] and r[1, 1] and not r[2].any(), r
    assert res["accept"].tolist() == [False, False, True]

    # variance rule on the trimmed window, on constructed trajectories [B, L, 1]:
    from sindy_prior.data.generator import rejection_reasons

    t = torch.linspace(0, 10, L, dtype=DT)
    x = torch.stack([
        torch.sin(t),                              # healthy
        torch.where(t < 0.2, 1.0, 0.0),            # transient only inside the first 5 (trimmed) samples
        torch.where(t < 5.0, torch.sin(t), 0.0),   # informative transient, then settles: kept
    ]).unsqueeze(-1)
    assert float(x[1].var()) > cfg.min_var  # a whole-trajectory check would accept it
    rr = rejection_reasons({"x": x, "cond": torch.ones(3, L, dtype=DT), "u": None}, cfg, 0)
    assert rr[:, 1].tolist() == [False, True, False], rr

    # ill-conditioned: (1 - 0.9995 x2) x1' = -0.0005 x1, x2' = -0.01 x2 from x2 = 1 -> cond(I + D~) ~ 2000
    s_ill, v2 = _manual(2, 0, [[(-0.0005, "x1"), (0.9995, "x2*dx1")], [(-0.01, "x2")]], [LINEAR, LINEAR])
    res = simulate([s_ill], v2, cfg, torch.tensor([[1.0, 1.0]], dtype=DT), L, gen, rng)
    assert res["reasons"][0, 2] and not res["reasons"][0, 0], res["reasons"]

    # constant input with m = 1 (state keeps rotating, so only the input rule fires)
    s_u, v3 = _manual(1, 1, [[(1, "u1"), (0.5, "sin(x1)")]], [LINEAR])
    res = simulate([s_u], v3, cfg, torch.tensor([[0.0]], dtype=DT), L, gen, rng, input_fn=lambda t: torch.ones_like(t).unsqueeze(-1))
    assert res["reasons"][0].tolist() == [False, False, False, True, False], res["reasons"]


def test_reject_large_equiv_class(data_cfg64):
    """An example whose largest equivalence class exceeds min(8, max(ceil(0.05 T), 4)) is rejected."""
    from sindy_prior.data.labels import class_size_cap, label_classes, max_class_size, oversized_classes

    cfg = data_cfg64
    # unit check of the size helper
    co = torch.full((2, 2, 100), -1, dtype=torch.long)
    co[0, 0, :3] = 0
    co[0, 1, 10:16] = 1  # one class of 6 members
    co[1, 0, :5] = 0
    co[1, 0, 5:9] = 1
    assert max_class_size(co).tolist() == [6, 5]
    assert class_size_cap(100, cfg) == 5 and class_size_cap(15, cfg) == 4
    caps = {b: class_size_cap(get_vocab(*b, 3).T, cfg) for b in BUCKETS}
    assert caps == {(1, 0): 4, (1, 1): 4, (2, 0): 5, (2, 1): 6, (3, 0): 8, (3, 1): 8, (4, 0): 8, (4, 1): 8}
    assert oversized_classes(co, cfg).tolist() == [True, False]

    # x1 creeps (nearly constant, CV ~ 1e-3) so every non-vanishing function of x1
    # is proportional to x1 along the trajectory -> one huge class.
    # x2' = -x2 + u keeps the other state excited.
    spec, v = _manual(2, 1, [[(-0.001, "x1")], [(-1, "x2"), (1, "u1")]], [LINEAR, LINEAR])
    rng, gen = make_rngs(0)
    res = simulate([spec], v, cfg, torch.tensor([[3.0, 0.0]], dtype=DT), 2 * cfg.N + 10, gen, rng,
                   input_fn=lambda t: torch.sin(1.3 * t).unsqueeze(-1))
    co = label_classes(res["x"], res["xdot"], res["u"], res["Xi"], v, cfg)
    assert int(max_class_size(co)[0]) > class_size_cap(v.T, cfg)
    assert bool(oversized_classes(co, cfg)[0])


# --------------------------------------------------------------------------- measurement / screening


def test_savgol_derivative():
    t = torch.linspace(0, 1, 101, dtype=DT)
    dt = t[1] - t[0]
    sig = torch.stack([t**3 - 2 * t, torch.sin(3 * t)], -1).unsqueeze(0)  # [1, L, 2]
    d = savgol(sig, 11, 3, 1, dt.view(1))
    exact = torch.stack([3 * t**2 - 2, 3 * torch.cos(3 * t)], -1)[5:-5]
    torch.testing.assert_close(d[0, :, 0], exact[:, 0], rtol=1e-9, atol=1e-9)  # exact for cubics
    torch.testing.assert_close(d[0, :, 1], exact[:, 1], rtol=1e-4, atol=1e-4)
    sm = savgol(sig, 11, 3, 0)
    torch.testing.assert_close(sm[0, :, 0], sig[0, 5:-5, 0], rtol=1e-9, atol=1e-9)


def test_screening_sanity():
    g = torch.Generator().manual_seed(0)
    N = 2000
    y = torch.randn(1, N, 1, generator=g, dtype=DT)
    th = torch.randn(1, N, 10, generator=g, dtype=DT)
    th[0, :, 3] = y[0, :, 0]  # column equal to the target
    th[0, :, 5] = 1.0  # constant column
    S = screening_stats(th, y, top_k=64, resid_terms=5)
    assert S.shape == (1, 1, 10, 6)
    assert torch.isfinite(S).all()
    rho = S[0, 0, :, 0]
    assert abs(float(rho[3]) - 1.0) < 1e-9
    noise = [t for t in range(10) if t not in (3, 5)]
    assert float(rho[noise].abs().max()) < 4 / N**0.5
    assert float(rho[5]) == 0.0
    # max collinearity of the target column with the others is small
    assert float(S[0, 0, 3, 5]) < 4 / N**0.5


def test_generate_batch_shapes(smoke_cfg):
    rng, gen = make_rngs(0)
    for bucket in [(1, 0), (3, 1)]:
        b = generate_batch(bucket, 2, smoke_cfg.data, rng, gen)
        n, m = bucket
        v = get_vocab(n, m, smoke_cfg.data.D0)
        N = smoke_cfg.data.N
        assert b["Z"].shape == (2, N, 2 * n + m)
        assert b["theta"].shape == (2, N, v.T)
        assert b["stats"].shape == (2, n, v.T, 6)
        assert b["labels"].shape == (2, n, v.T)
        assert b["scale"].shape == (2, 2 * n + m, 4)
        assert torch.isfinite(b["stats"]).all() and torch.isfinite(b["Z"]).all()
        assert (b["labels"] >= b["true_mask"].to(b["labels"])).all()


@pytest.mark.parametrize("bucket", BUCKETS)
def test_generator_terms_in_vocab_low_degree(bucket, smoke_cfg):
    """With D0 = 2 (smoke config) every generated term is still in the vocabulary."""
    v = get_vocab(*bucket, smoke_cfg.data.D0)
    rng = np.random.default_rng(5)
    true_support([sample_spec(v, smoke_cfg.data, rng) for _ in range(200)], v)
