"""M0 vocabulary tests: canonicalisation, sizes, closure, DAG, evaluators."""
import itertools

import numpy as np
import pytest
import sympy as sp
import torch

from sindy_prior.data.benchmarks import BENCHMARKS, canonical_spec
from sindy_prior.features.library import theta
from sindy_prior.vocab.canonical import canonicalise, canonicalise_with_coeff
from sindy_prior.vocab.dag import COMMUTATIVE, LEAF, to_tree
from sindy_prior.vocab.grammar import bucket_symbols
from sindy_prior.vocab.vocabulary import BUCKETS, get_vocab

# DESIGN §3.2 table: T for m = 0 and m = 1
EXPECTED_T = {(1, 0): 15, (1, 1): 21, (2, 0): 86, (2, 1): 107, (3, 0): 293, (3, 1): 345, (4, 0): 751, (4, 1): 856}


def test_canonical_idempotent():
    x1, x2, x3 = bucket_symbols(3, 1).x
    dx1, dx2, _ = bucket_symbols(3, 1).dx
    (u1,) = bucket_symbols(3, 1).u
    hand = [
        -3 * sp.sin(x2 - x1) * x1**2,
        sp.Rational(1, 7) * sp.cos(x3 - x1) * dx2,
        -sp.sin(-x1) * u1,
        2.5 * x1 * x1 * x2,
        -x2 * dx1 * sp.cos(x1 - x2),
        sp.Integer(-4),
        x3 ** 3,
    ]
    terms = hand + [t for b in BUCKETS for t in get_vocab(*b, 3).terms]
    for e in terms:
        c1 = canonicalise(e)
        assert canonicalise(c1) == c1, e
        coeff, r = canonicalise_with_coeff(e)
        assert sp.simplify(coeff * r - e) == 0, e
    # vocabulary terms are already canonical
    for b in BUCKETS:
        v = get_vocab(*b, 3)
        assert all(canonicalise(t) == t for t in v.terms)
    # sign / orientation of differences is dropped
    assert canonicalise(sp.sin(x2 - x1)) == canonicalise(sp.sin(x1 - x2))
    assert canonicalise(sp.cos(x2 - x1)) == canonicalise(sp.cos(x1 - x2))


@pytest.mark.parametrize("bucket", BUCKETS)
def test_vocab_sizes(bucket):
    v = get_vocab(*bucket, 3)
    exp = EXPECTED_T[bucket]
    assert abs(v.T - exp) <= 0.1 * exp, (bucket, v.T, exp)
    assert len(set(v.terms)) == v.T


@pytest.mark.parametrize("bucket", BUCKETS)
def test_vocab_closed_under_relabelling(bucket):
    n, m = bucket
    v = get_vocab(n, m, 3)
    syms = v.syms
    terms = set(v.terms)
    for perm in itertools.permutations(range(n)):
        sub = {syms.x[j]: syms.x[perm[j]] for j in range(n)}
        sub.update({syms.dx[j]: syms.dx[perm[j]] for j in range(n)})
        mapped = {canonicalise(t.xreplace(sub)) for t in v.terms}
        assert mapped == terms, (bucket, perm, mapped ^ terms)


def test_benchmarks_in_vocab():
    for name, bm in BENCHMARKS.items():
        spec = canonical_spec(bm)
        v = get_vocab(bm.n, bm.m, 3)
        for i, row in enumerate(spec.rows):
            assert row, f"{name}: empty row {i}"
            for _, term in row:
                assert term in v, f"{name}: row {i} term {term} not in vocabulary"


def _subtree_keys(t, acc):
    """Hash-cons key of a tree, collecting all unique subtrees into ``acc``."""
    op = t[0]
    if op == LEAF:
        key = (LEAF, t[1])
    elif op == "one":
        key = ("one",)
    else:
        ch = [_subtree_keys(c, acc) for c in t[1:]]
        if op in COMMUTATIVE:
            ch = sorted(ch, key=repr)
        key = (op, tuple(ch))
    acc.add(key)
    return key


@pytest.mark.parametrize("bucket", BUCKETS)
def test_dag_matches_trees(bucket):
    v = get_vocab(*bucket, 3)
    dag = v.dag()
    # one node per unique subexpression
    acc = set()
    for t in v.terms:
        _subtree_keys(to_tree(t), acc)
    assert dag.num_nodes == len(acc)
    keys = set()
    for nid in range(dag.num_nodes):
        op = dag.ops[int(dag.node_op[nid])]
        key = (op, int(dag.node_var[nid])) if op == LEAF else (op, tuple(sorted(dag.children[nid])) if op in COMMUTATIVE else dag.children[nid])
        assert key not in keys, f"duplicate node {key}"
        keys.add(key)
    # each root reconstructs its term
    for t, root in enumerate(dag.roots.tolist()):
        assert dag.node_to_sympy(root) == v.terms[t]
    # level structure: every internal node appears exactly once, children are lower
    seen = []
    for h, lv in enumerate(dag.levels, start=1):
        for nid in lv.u_nodes.tolist() + lv.c_nodes.tolist():
            assert int(dag.node_height[nid]) == h
            assert all(int(dag.node_height[c]) < h for c in dag.children[nid])
            seen.append(nid)
        assert lv.c_seg.numel() == int(lv.c_arity.sum())
    internal = [i for i in range(dag.num_nodes) if dag.children[i]]
    assert sorted(seen) == sorted(internal)
    assert set(dag.leaf_vars.tolist()) <= set(range(v.V))


@pytest.mark.parametrize("bucket", BUCKETS)
def test_structured_evaluator_matches_lambdify(bucket):
    n, m = bucket
    v = get_vocab(n, m, 3)
    g = torch.Generator().manual_seed(0)
    x = 2 * torch.randn(5, 7, n, generator=g, dtype=torch.float64)
    dx = torch.randn(5, 7, n, generator=g, dtype=torch.float64)
    u = torch.randn(5, 7, m, generator=g, dtype=torch.float64) if m else None
    a = v.evaluate(x, dx, u)
    b = theta(v, x, dx, u)
    assert a.shape == b.shape == (5, 7, v.T)
    torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
