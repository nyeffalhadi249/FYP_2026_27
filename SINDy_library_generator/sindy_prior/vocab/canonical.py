"""Canonicalisation of library terms (DESIGN §3.3).

The single canonicalisation function shared by the vocabulary, the generator,
the labels and the benchmarks.
"""
from __future__ import annotations

from functools import lru_cache

import sympy as sp


def _orient_trig(expr: sp.Expr) -> sp.Expr:
    """Rewrite sin/cos arguments to the canonical orientation.

    sin(-a) -> -sin(a), cos(-a) -> cos(a), where the sign is extracted whenever
    SymPy's ``could_extract_minus_sign`` says so (this puts differences in the
    form ``x_a - x_b`` with a < b). Trig arguments are never expanded.
    """

    def fix(f: sp.Expr) -> sp.Expr:
        arg = f.args[0]
        if arg.could_extract_minus_sign():
            return -f.func(-arg) if f.func is sp.sin else f.func(-arg)
        return f

    return expr.replace(lambda e: isinstance(e, (sp.sin, sp.cos)), fix)


@lru_cache(maxsize=200_000)
def canonicalise_with_coeff(expr: sp.Expr) -> tuple[sp.Expr, sp.Expr]:
    """Split a single term into ``(coeff, canonical_term)`` with ``expr == coeff * canonical_term``.

    Steps: canonical trig orientation, ``powsimp``, then strip the numeric
    coefficient (and sign). Idempotent: ``canonicalise(canonicalise(e)) == canonicalise(e)``.

    Raises ``ValueError`` if ``expr`` is a sum (not a single term).
    """
    e = sp.sympify(expr)
    e = _orient_trig(e)
    e = sp.powsimp(e)
    if isinstance(e, sp.Add):
        raise ValueError(f"canonicalise expects a single term, got a sum: {e}")
    coeff, rest = e.as_coeff_Mul()
    if coeff == 0:
        raise ValueError("zero term has no canonical form")
    return coeff, rest


def canonicalise(expr: sp.Expr) -> sp.Expr:
    """Canonical form of a single term (coefficient and sign dropped)."""
    return canonicalise_with_coeff(expr)[1]


def split_terms(expr: sp.Expr) -> list[tuple[float, sp.Expr]]:
    """Expand a sum of terms (without touching trig arguments) and canonicalise each.

    Returns ``[(coeff, canonical_term)]`` with like terms merged.
    """
    e = sp.expand(sp.sympify(expr), trig=False)
    acc: dict[sp.Expr, sp.Expr] = {}
    for t in sp.Add.make_args(e):
        if t == 0:
            continue
        c, r = canonicalise_with_coeff(t)
        acc[r] = acc.get(r, 0) + c
    return [(float(c), r) for r, c in acc.items() if c != 0]
