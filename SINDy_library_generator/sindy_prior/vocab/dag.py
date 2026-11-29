"""Expression trees and the hash-consed bucket DAG (DESIGN §3.5, §7.3).

Tree conventions (§3.5): ``add``/``mul`` are commutative and n-ary; ``neg``,
``sin``, ``cos``, ``pow_k`` are unary. ``Mul(-1, a) -> neg(a)``, integer powers
-> ``pow_k``. Leaves are symbols (variables).

The constant term ``1`` has no symbol. It is represented by a nullary operator
node ``one`` (see NOTES.md), not by a numeric leaf.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import sympy as sp
import torch

from .grammar import BucketSymbols

LEAF = "leaf"
COMMUTATIVE = ("add", "mul")
UNARY_BASE = ("neg", "sin", "cos")


def op_names(D0: int) -> list[str]:
    """Operator vocabulary for a given max polynomial degree D0.

    Index 0 is reserved for leaves. ``pow_k`` for k = 2..D0.
    """
    return [LEAF, "one", *COMMUTATIVE, *UNARY_BASE, *[f"pow{k}" for k in range(2, max(D0, 2) + 1)]]


# A tree is a nested tuple: (LEAF, symbol) | ("one",) | (op, child, ...)
Tree = tuple


def to_tree(expr: sp.Expr) -> Tree:
    """Convert a canonical SymPy term to a tree following §3.5."""
    if expr == 1:
        return ("one",)
    if isinstance(expr, sp.Symbol):
        return (LEAF, expr)
    if isinstance(expr, sp.Add):
        return ("add", *[to_tree(a) for a in expr.args])
    if isinstance(expr, sp.Mul):
        coeff, rest = expr.as_coeff_Mul()
        if coeff == -1:
            return ("neg", to_tree(rest))
        if coeff != 1:
            raise ValueError(f"numeric coefficient {coeff} not allowed in a tree: {expr}")
        args = sp.Mul.make_args(rest)
        if len(args) == 1:
            return to_tree(args[0])
        return ("mul", *[to_tree(a) for a in args])
    if isinstance(expr, sp.Pow):
        base, k = expr.args
        if not (k.is_Integer and int(k) >= 2):
            raise ValueError(f"only integer powers >= 2 allowed: {expr}")
        return (f"pow{int(k)}", to_tree(base))
    if isinstance(expr, sp.sin):
        return ("sin", to_tree(expr.args[0]))
    if isinstance(expr, sp.cos):
        return ("cos", to_tree(expr.args[0]))
    raise ValueError(f"unsupported expression in tree: {expr!r}")


def tree_size(t: Tree) -> int:
    """Number of nodes in a tree (used as term complexity)."""
    if t[0] in (LEAF, "one"):
        return 1
    return 1 + sum(tree_size(c) for c in t[1:])


def tree_to_sympy(t: Tree) -> sp.Expr:
    if t[0] == LEAF:
        return t[1]
    return _rebuild(t[0], [tree_to_sympy(c) for c in t[1:]])


@dataclass
class Level:
    """Index tensors for one DAG height (>= 1).

    Unary part: ``u_nodes [Nu]``, ``u_ops [Nu]``, ``u_child [Nu]``.
    Commutative part: ``c_nodes [Nc]``, ``c_ops [Nc]``, ``c_child [E]`` (flat
    child node ids), ``c_seg [E]`` (position in ``c_nodes`` of each child's
    parent, for ``index_add``), ``c_arity [Nc]``.
    """

    u_nodes: torch.Tensor
    u_ops: torch.Tensor
    u_child: torch.Tensor
    c_nodes: torch.Tensor
    c_ops: torch.Tensor
    c_child: torch.Tensor
    c_seg: torch.Tensor
    c_arity: torch.Tensor

    def to(self, device) -> "Level":
        return Level(**{k: v.to(device) for k, v in self.__dict__.items()})


@dataclass
class BucketDAG:
    """Hash-consed DAG of all subexpressions in one bucket's vocabulary.

    - ``node_op [M]``: op id per node (``op_names``), 0 for leaves.
    - ``node_var [M]``: variable index (on the V axis) for leaves, -1 otherwise.
    - ``node_height [M]``.
    - ``leaf_nodes [Nl]``, ``leaf_vars [Nl]``: leaves and their variable index.
    - ``const_nodes [Nk]``, ``const_ops [Nk]``: nullary nodes (``one``).
    - ``roots [T]``: node id of each vocabulary term.
    - ``levels``: list of :class:`Level`, for heights 1..max.
    """

    ops: list[str]
    node_op: torch.Tensor
    node_var: torch.Tensor
    node_height: torch.Tensor
    leaf_nodes: torch.Tensor
    leaf_vars: torch.Tensor
    const_nodes: torch.Tensor
    const_ops: torch.Tensor
    roots: torch.Tensor
    levels: list[Level]
    children: list[tuple[int, ...]] = field(repr=False)
    leaf_symbols: dict[int, sp.Symbol] = field(repr=False)

    @property
    def num_nodes(self) -> int:
        return int(self.node_op.numel())

    def node_to_sympy(self, node: int) -> sp.Expr:
        """Reconstruct the SymPy expression of the subtree rooted at ``node``."""
        op = self.ops[int(self.node_op[node])]
        if op == LEAF:
            return self.leaf_symbols[node]
        return _rebuild(op, [self.node_to_sympy(c) for c in self.children[node]])

    def to(self, device) -> "BucketDAG":
        kw = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in self.__dict__.items()}
        kw["levels"] = [lv.to(device) for lv in self.levels]
        return BucketDAG(**kw)


def _rebuild(op: str, ch: list[sp.Expr]) -> sp.Expr:
    if op == "one":
        return sp.Integer(1)
    if op == "add":
        return sp.Add(*ch)
    if op == "mul":
        return sp.Mul(*ch)
    if op == "neg":
        return -ch[0]
    if op == "sin":
        return sp.sin(ch[0])
    if op == "cos":
        return sp.cos(ch[0])
    if op.startswith("pow"):
        return ch[0] ** int(op[3:])
    raise ValueError(op)


def build_dag(terms: list[sp.Expr], syms: BucketSymbols, D0: int) -> BucketDAG:
    """Hash-cons the canonical terms of a bucket into one DAG (§7.3)."""
    ops = op_names(D0)
    op_id = {o: i for i, o in enumerate(ops)}
    key_to_id: dict[tuple, int] = {}
    node_op: list[int] = []
    node_var: list[int] = []
    height: list[int] = []
    children: list[tuple[int, ...]] = []
    leaf_symbols: dict[int, sp.Symbol] = {}

    def intern(t: Tree) -> int:
        op = t[0]
        if op == LEAF:
            key = (LEAF, t[1])
            ch: tuple[int, ...] = ()
        elif op == "one":
            key = ("one",)
            ch = ()
        else:
            ch = tuple(intern(c) for c in t[1:])
            if op in COMMUTATIVE:
                ch = tuple(sorted(ch))  # multiset of children
            key = (op, ch)
        if key in key_to_id:
            return key_to_id[key]
        nid = len(node_op)
        key_to_id[key] = nid
        node_op.append(op_id[op])
        if op == LEAF:
            node_var.append(syms.var_index(t[1]))
            leaf_symbols[nid] = t[1]
        else:
            node_var.append(-1)
        height.append(0 if not ch else 1 + max(height[c] for c in ch))
        children.append(ch)
        return nid

    roots = [intern(to_tree(t)) for t in terms]

    L = torch.long
    max_h = max(height)
    levels: list[Level] = []
    for h in range(1, max_h + 1):
        u_nodes, u_ops, u_child = [], [], []
        c_nodes, c_ops, c_child, c_seg, c_arity = [], [], [], [], []
        for nid in range(len(node_op)):
            if height[nid] != h:
                continue
            op = ops[node_op[nid]]
            if op in COMMUTATIVE:
                pos = len(c_nodes)
                c_nodes.append(nid)
                c_ops.append(node_op[nid])
                c_arity.append(len(children[nid]))
                for c in children[nid]:
                    c_child.append(c)
                    c_seg.append(pos)
            else:
                assert len(children[nid]) == 1, (op, children[nid])
                u_nodes.append(nid)
                u_ops.append(node_op[nid])
                u_child.append(children[nid][0])
        levels.append(
            Level(
                *(torch.tensor(v, dtype=L) for v in (u_nodes, u_ops, u_child, c_nodes, c_ops, c_child, c_seg, c_arity))
            )
        )

    leaf_nodes = [i for i in range(len(node_op)) if ops[node_op[i]] == LEAF]
    const_nodes = [i for i in range(len(node_op)) if ops[node_op[i]] == "one"]
    return BucketDAG(
        ops=ops,
        node_op=torch.tensor(node_op, dtype=L),
        node_var=torch.tensor(node_var, dtype=L),
        node_height=torch.tensor(height, dtype=L),
        leaf_nodes=torch.tensor(leaf_nodes, dtype=L),
        leaf_vars=torch.tensor([node_var[i] for i in leaf_nodes], dtype=L),
        const_nodes=torch.tensor(const_nodes, dtype=L),
        const_ops=torch.tensor([node_op[i] for i in const_nodes], dtype=L),
        roots=torch.tensor(roots, dtype=L),
        levels=levels,
        children=children,
        leaf_symbols=leaf_symbols,
    )
