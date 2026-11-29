"""Per-bucket vocabulary (DESIGN §3).

Holds the canonical terms, their categories, a structured description of each
term (trig atom, monomial, derivative factor, input factor) and a fast batched
torch evaluator built from that description. The evaluator is used inside the
integrator; Θ for the model is built with ``lambdify`` (features/library.py)
and the two are checked against each other in the tests.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import sympy as sp
import torch

from .canonical import canonicalise, canonicalise_with_coeff
from .dag import BucketDAG, build_dag, to_tree, tree_size
from .grammar import BucketSymbols, bucket_symbols, raw_terms


@dataclass
class TermInfo:
    """Structured description of a canonical term ``trig * monomial * [dx_j] * [u_k]``."""

    category: str
    trig: tuple[str, tuple[int, ...]] | None  # (func, integer coefficient vector of the argument)
    exponents: tuple[int, ...]  # monomial exponents over x_1..x_n
    deriv: int  # j for a dx_j factor, else -1
    input: int  # k for a u_k factor, else -1
    complexity: int

    @property
    def trig_states(self) -> tuple[int, ...]:
        return () if self.trig is None else tuple(j for j, a in enumerate(self.trig[1]) if a != 0)

    @property
    def poly_states(self) -> tuple[int, ...]:
        return tuple(j for j, e in enumerate(self.exponents) if e > 0)


def _parse_term(term: sp.Expr, category: str, syms: BucketSymbols) -> TermInfo:
    n = syms.n
    exps = [0] * n
    trig = None
    deriv = -1
    inp = -1
    for f in sp.Mul.make_args(term):
        if f == 1:
            continue
        base, k = (f.args if isinstance(f, sp.Pow) else (f, sp.Integer(1)))
        k = int(k)
        if base in syms.x:
            exps[syms.x.index(base)] += k
        elif base in syms.dx:
            assert k == 1 and deriv == -1, term
            deriv = syms.dx.index(base)
        elif base in syms.u:
            assert k == 1 and inp == -1, term
            inp = syms.u.index(base)
        elif isinstance(base, (sp.sin, sp.cos)):
            assert k == 1 and trig is None, term
            arg = base.args[0]
            coeffs = []
            for s in syms.x:
                c = arg.coeff(s)
                assert c.is_Integer, term
                coeffs.append(int(c))
            assert sp.simplify(arg - sum(c * s for c, s in zip(coeffs, syms.x))) == 0, term
            trig = ("sin" if isinstance(base, sp.sin) else "cos", tuple(coeffs))
        else:
            raise ValueError(f"unexpected factor {f} in term {term}")
    return TermInfo(category, trig, tuple(exps), deriv, inp, tree_size(to_tree(term)))


@dataclass
class Vocabulary:
    """Vocabulary of one bucket ``(n, m)`` with max degree ``D0``.

    ``terms[t]`` is the canonical SymPy expression of term ``t``; ``T = len(terms)``.
    """

    n: int
    m: int
    D0: int
    syms: BucketSymbols
    terms: list[sp.Expr]
    info: list[TermInfo]
    index: dict[sp.Expr, int] = field(repr=False)

    # ------------------------------------------------------------------ basics
    @property
    def T(self) -> int:
        return len(self.terms)

    @property
    def V(self) -> int:
        return 2 * self.n + self.m

    @property
    def categories(self) -> np.ndarray:
        return np.array([i.category for i in self.info])

    def lookup(self, expr: sp.Expr) -> tuple[float, int]:
        """Canonicalise a single term and return ``(coeff, index)`` with ``expr == coeff * terms[index]``.

        Raises ``KeyError`` if the term is not in the vocabulary.
        """
        c, r = canonicalise_with_coeff(sp.sympify(expr))
        if r not in self.index:
            raise KeyError(f"term {r} (from {expr}) not in vocabulary ({self.n},{self.m}, D0={self.D0})")
        return float(c), self.index[r]

    def __contains__(self, expr: sp.Expr) -> bool:
        return canonicalise(sp.sympify(expr)) in self.index

    # --------------------------------------------------------------- arrays
    @property
    def deriv_index(self) -> np.ndarray:
        """``[T]`` int: j for category-(b) terms, -1 otherwise."""
        return np.array([i.deriv for i in self.info])

    @property
    def complexity(self) -> np.ndarray:
        return np.array([i.complexity for i in self.info], dtype=float)

    def dag(self) -> BucketDAG:
        return _dag_cached(self.n, self.m, self.D0)

    # ------------------------------------------------------------- evaluator
    def _eval_tables(self, device, dtype):
        key = (str(device), dtype)
        cache = self.__dict__.setdefault("_tables", {})
        if key not in cache:
            args: list[tuple[int, ...]] = []
            for i in self.info:
                if i.trig is not None and i.trig[1] not in args:
                    args.append(i.trig[1])
            na = len(args)
            A = torch.tensor(args, dtype=dtype, device=device).reshape(na, self.n)  # [na, n]
            trig_sel = []
            for i in self.info:
                if i.trig is None:
                    trig_sel.append(0)
                else:
                    a = args.index(i.trig[1])
                    trig_sel.append(1 + a if i.trig[0] == "sin" else 1 + na + a)
            monos = sorted({i.exponents for i in self.info})
            E = torch.tensor(monos, dtype=dtype, device=device).reshape(len(monos), self.n)  # [P, n]
            mono_sel = [monos.index(i.exponents) for i in self.info]
            L = torch.long
            cache[key] = dict(
                A=A,
                trig_sel=torch.tensor(trig_sel, dtype=L, device=device),
                E=E,
                mono_sel=torch.tensor(mono_sel, dtype=L, device=device),
                deriv=torch.tensor([i.deriv for i in self.info], dtype=L, device=device),
                input=torch.tensor([i.input for i in self.info], dtype=L, device=device),
            )
        return cache[key]

    def evaluate_factors(self, x: torch.Tensor, u: torch.Tensor | None = None) -> torch.Tensor:
        """Evaluate every term with its ``dx_j`` factor (if any) removed.

        Args:
            x: ``[..., n]`` states.  u: ``[..., m]`` inputs (``None`` iff m == 0).
        Returns:
            ``F: [..., T]`` with ``term_t = F_t * dx_{deriv(t)}`` for category (b), ``F_t`` otherwise.
        """
        tb = self._eval_tables(x.device, x.dtype)
        ones = torch.ones_like(x[..., :1])
        if tb["A"].shape[0] > 0:
            ph = x @ tb["A"].T  # [..., na]
            trig_all = torch.cat([ones, torch.sin(ph), torch.cos(ph)], dim=-1)
        else:
            trig_all = ones
        trig = trig_all[..., tb["trig_sel"]]  # [..., T]
        mono = (x.unsqueeze(-2) ** tb["E"]).prod(-1)  # [..., P]
        F = trig * mono[..., tb["mono_sel"]]
        if self.m > 0:
            assert u is not None
            uf = torch.cat([ones, u], dim=-1)[..., tb["input"] + 1]  # input -1 -> column of ones
            F = F * uf
        return F

    def evaluate(self, x: torch.Tensor, dx: torch.Tensor, u: torch.Tensor | None = None) -> torch.Tensor:
        """Evaluate every term. ``x, dx: [..., n]``, ``u: [..., m]`` -> ``[..., T]``."""
        tb = self._eval_tables(x.device, x.dtype)
        F = self.evaluate_factors(x, u)
        dxf = torch.cat([torch.ones_like(dx[..., :1]), dx], dim=-1)[..., tb["deriv"] + 1]
        return F * dxf


def _build(n: int, m: int, D0: int) -> Vocabulary:
    syms = bucket_symbols(n, m)
    terms: list[sp.Expr] = []
    cats: list[str] = []
    index: dict[sp.Expr, int] = {}
    for cat, e in raw_terms(n, m, D0):
        c = canonicalise(e)
        if c in index:
            continue
        index[c] = len(terms)
        terms.append(c)
        cats.append(cat)
    info = [_parse_term(t, c, syms) for t, c in zip(terms, cats)]
    return Vocabulary(n, m, D0, syms, terms, info, index)


@lru_cache(maxsize=None)
def get_vocab(n: int, m: int, D0: int = 3) -> Vocabulary:
    """Cached vocabulary for bucket ``(n, m)``."""
    return _build(n, m, D0)


@lru_cache(maxsize=None)
def _dag_cached(n: int, m: int, D0: int) -> BucketDAG:
    v = get_vocab(n, m, D0)
    return build_dag(v.terms, v.syms, D0)


BUCKETS: tuple[tuple[int, int], ...] = tuple((n, m) for n in (1, 2, 3, 4) for m in (0, 1))
