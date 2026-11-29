"""Plain-dataclass configuration loaded from YAML (configs/*.yaml)."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class DataConfig:
    # sizes (§1, §3)
    N: int = 512  # subsampled points per example
    D0: int = 3  # max polynomial degree of category (a) with tau = 1
    buckets: list[list[int]] = field(default_factory=lambda: [[n, m] for n in (1, 2, 3, 4) for m in (0, 1)])
    # structure (§2.2)
    p_second_order: float = 0.3
    p_angle: float = 0.35
    # right-hand side (§2.3)
    k_max: int = 5
    complexity_lambda: float = 0.5
    p_stabiliser: float = 0.7
    stab_c_range: tuple[float, float] = (0.1, 2.0)
    coef_mag_range: tuple[float, float] = (0.1, 10.0)
    # derivative coupling (§2.4)
    p_rational: float = 0.3
    coupling_mag_range: tuple[float, float] = (0.1, 0.5)
    # inputs / ICs (§2.5)
    input_amp_range: tuple[float, float] = (0.1, 5.0)
    angle_ic: float = 3.141592653589793
    linear_ic: float = 2.0
    # integration (§2.6)
    pilot_dt: float = 0.01
    pilot_steps: int = 400
    rate_clip: tuple[float, float] = (0.01, 100.0)
    dt_frac_range: tuple[float, float] = (0.02, 0.2)
    substeps: int = 10
    max_abs: float = 1e3
    min_var: float = 1e-6
    max_cond: float = 1e3
    # measurement (§2.7)
    sigma_rel_max: float = 0.05
    sg_window: int = 11
    sg_order: int = 3
    # equivalence classes (§2.8): uncentred cosine similarity
    equiv_cos: float = 0.9999
    equiv_min_norm: float = 1e-8
    # reject examples whose largest equivalence class exceeds
    # min(ceiling, max(ceil(frac * T), floor)) members (§2.6)
    max_class_frac: float = 0.05
    max_class_floor: int = 4
    max_class_ceiling: int = 8
    # screening (§6)
    top_k: int = 64
    resid_terms: int = 5
    # generation
    oversample: float = 1.5
    max_attempts: int = 20


@dataclass
class ModelConfig:
    d: int = 128
    heads: int = 4
    L: int = 6
    R: int = 2
    F: int = 16
    K: int = 64
    pair_hidden: int = 256
    id_draws_eval: int = 8
    eps: float = 0.01


@dataclass
class TrainConfig:
    batch_size: int = 64
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup: int = 2000
    steps: int = 100_000
    grad_clip: float = 1.0
    pos_weight: float = 8.0
    bf16: bool = True
    seed: int = 0
    val_per_bucket: int = 256
    normaliser_examples: int = 10_000
    out_dir: str = "outputs"


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def _merge(dc, values: dict):
    names = {f.name: f for f in dataclasses.fields(dc)}
    for k, v in (values or {}).items():
        if k not in names:
            raise KeyError(f"unknown config key {type(dc).__name__}.{k}")
        cur = getattr(dc, k)
        if isinstance(cur, tuple):
            v = tuple(v)
        setattr(dc, k, v)
    return dc


def load_config(path: str | Path | None = None) -> Config:
    cfg = Config()
    if path is None:
        return cfg
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    for section in ("data", "model", "train"):
        _merge(getattr(cfg, section), raw.get(section, {}))
    return cfg
