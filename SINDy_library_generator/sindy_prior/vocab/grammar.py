"""Vocabulary grammar: symbols, atoms and term templates (DESIGN §3.1-§3.2).

Every term is generated from the templates over *all* index assignments, which
makes the vocabulary closed under state relabelling (§3.4).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from functools import lru_cache

import sympy as sp


@dataclass(frozen=True)
class BucketSymbols:
    """SymPy symbols for one bucket (n states, m inputs).

    Variable order (used everywhere, incl. the V axis of the data grid):
    ``[x_1..x_n, dx_1..dx_n, u_1..u_m]``, so ``V = 2n + m``.
    """

    n: int
    m: int
    x: tuple[sp.Symbol, ...]
    dx: tuple[sp.Symbol, ...]
    u: tuple[sp.Symbol, ...]

    @property
    def all(self) -> tuple[sp.Symbol, ...]:
        return self.x + self.dx + self.u

    @property
    def V(self) -> int:
        return 2 * self.n + self.m

    def var_index(self, s: sp.Symbol) -> int:
        """Index of symbol ``s`` on the variable axis."""
        return self.all.index(s)


@lru_cache(maxsize=None)
def bucket_symbols(n: int, m: int) -> BucketSymbols:
    x = tuple(sp.Symbol(f"x{j + 1}", real=True) for j in range(n))
    dx = tuple(sp.Symbol(f"dx{j + 1}", real=True) for j in range(n))
    u = tuple(sp.Symbol(f"u{k + 1}", real=True) for k in range(m))
    return BucketSymbols(n, m, x, dx, u)


def trig_atoms(syms: BucketSymbols) -> list[sp.Expr]:
    """Trig atoms T = {1} ∪ {sin x_j, cos x_j} ∪ {sin(x_a - x_b), cos(x_a - x_b): a < b}.

    |T| = n^2 + n + 1.
    """
    x = syms.x
    atoms: list[sp.Expr] = [sp.Integer(1)]
    for j in range(syms.n):
        atoms += [sp.sin(x[j]), sp.cos(x[j])]
    for a, b in itertools.combinations(range(syms.n), 2):
        atoms += [sp.sin(x[a] - x[b]), sp.cos(x[a] - x[b])]
    return atoms


def poly_atoms(syms: BucketSymbols, D: int) -> list[sp.Expr]:
    """Monomials in {x_j} of total degree <= D, including 1."""
    out: list[sp.Expr] = []
    for deg in range(D + 1):
        for combo in itertools.combinations_with_replacement(syms.x, deg):
            out.append(sp.Mul(*combo))
    return out


def raw_terms(n: int, m: int, D0: int) -> list[tuple[str, sp.Expr]]:
    """All template terms of a bucket, before canonicalisation/dedup (§3.2).

    Returns a list of ``(category, expr)`` with category in {"a", "b", "c"}.
    """
    syms = bucket_symbols(n, m)
    T = trig_atoms(syms)
    P1 = poly_atoms(syms, 1)
    out: list[tuple[str, sp.Expr]] = []
    # (a) state terms tau * p, deg(p) <= D0 if tau == 1 else D0 - 1
    for tau in T:
        D = D0 if tau == 1 else D0 - 1
        for p in poly_atoms(syms, D):
            out.append(("a", tau * p))
    # (b) derivative-coupling terms tau * p * dx_j, p in P1, (tau, p) != (1, 1)
    for j in range(n):
        for tau in T:
            for p in P1:
                if tau == 1 and p == 1:
                    continue
                out.append(("b", tau * p * syms.dx[j]))
    # (c) input terms tau * p * u_k, p in P1
    for k in range(m):
        for tau in T:
            for p in P1:
                out.append(("c", tau * p * syms.u[k]))
    return out
