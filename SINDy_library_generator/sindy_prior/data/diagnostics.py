"""M0 visual check: sample trajectories, rejection rates and label statistics per bucket.

    python -m sindy_prior.data.diagnostics --config configs/v1.yaml --per-bucket 32 --out outputs/m0

Writes ``trajectories_n{n}_m{m}.png``, ``rejection.csv`` and ``labels.csv`` to ``--out``.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from ..config import load_config  # noqa: E402
from ..utils import default_device, make_rngs, seed_all  # noqa: E402
from ..vocab.vocabulary import get_vocab  # noqa: E402
from .dataset import RejectionLog, process, simulate_accepted  # noqa: E402


def _plot(specs, sim, bucket, path: Path, k: int = 6):
    n, m = bucket
    k = min(k, len(specs))
    fig, axes = plt.subplots(k, 1, figsize=(9, 1.8 * k), sharex=False)
    axes = [axes] if k == 1 else axes
    for a, b in zip(axes, range(k)):
        x = sim["x"][b].cpu()
        t = torch.arange(x.shape[0]) * float(sim["dt"][b])
        for j in range(n):
            a.plot(t, x[:, j], lw=1, label=f"x{j + 1} ({specs[b].state_types[j][0]})")
        if m:
            a.plot(t, sim["u"][b, :, 0].cpu(), "k--", lw=0.8, label="u")
        tag = "rational" if specs[b].rational else "explicit"
        tag += ", 2nd-order" if specs[b].second_order else ""
        a.set_title(f"({n},{m}) {tag}, dt={float(sim['dt'][b]):.3g}, r={float(sim['rate'][b]):.3g}", fontsize=8)
        a.legend(fontsize=6, loc="upper right", ncol=n + m)
        a.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/v1.yaml")
    p.add_argument("--per-bucket", type=int, default=32)
    p.add_argument("--N", type=int, default=None, help="override data.N")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="outputs/m0")
    a = p.parse_args(argv)

    cfg = load_config(a.config).data
    if a.N:
        cfg.N = a.N
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seed_all(a.seed)
    dev = default_device()
    rng, gen = make_rngs(a.seed, dev)
    log = RejectionLog()
    label_rows = []
    for bucket in [tuple(b) for b in cfg.buckets]:
        t0 = time.time()
        vocab = get_vocab(*bucket, cfg.D0)
        specs, sim = simulate_accepted(vocab, cfg, a.per_bucket, rng, gen, dev, torch.float32, log)
        batch = process(specs, sim, vocab, cfg, gen)
        _plot(specs, sim, bucket, out / f"trajectories_n{bucket[0]}_m{bucket[1]}.png")
        pos = batch["labels"].sum(-1)  # [B, n]
        true = batch["true_mask"].sum(-1).float()
        infl = pos / true.clamp_min(1)
        label_rows.append(
            {
                "n": bucket[0],
                "m": bucket[1],
                "T": vocab.T,
                "true_per_row": round(float(true.mean()), 3),
                "pos_per_row": round(float(pos.mean()), 3),
                "median_pos_per_row": float(pos.median()),
                "frac_rows_pos_gt_3x_true": round(float((infl > 3).float().mean()), 3),
                "frac_rows_pos_gt_10pct_T": round(float((pos > 0.1 * vocab.T).float().mean()), 3),
                "frac_rational": round(float(batch["rational"].float().mean()), 3),
                "frac_second_order": round(sum(s.second_order for s in specs) / len(specs), 3),
                "reject_rate": round(log.rate(bucket), 3),
                "seconds": round(time.time() - t0, 1),
            }
        )
        print(label_rows[-1], flush=True)
    for name, rows in (("rejection.csv", log.rows()), ("labels.csv", label_rows)):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
