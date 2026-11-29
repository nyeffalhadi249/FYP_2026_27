# CLAUDE.md

Project: learned library priors for Bayesian SINDy. A network maps trajectory data from general ODE systems (explicit or rational, with inputs) to per-term prior inclusion probabilities, and Bayesian SINDy does the final fit.

**`DESIGN.md` is the source of truth.** Read it before writing code. If something here or in a request conflicts with it, ask before deviating.

## Location: a subfolder of a larger repo

This project lives in **its own folder inside an existing repository**. "This folder" below means the folder containing this file and `DESIGN.md`.

- **Work only inside this folder.** Don't create, edit, move or delete anything outside it, including root config, CI, lockfiles, `.gitignore` and other projects, without asking first.
- **Respect the parent repo's conventions.** If the repo root has its own `CLAUDE.md`, linters, formatter or test setup, follow them for style and tooling. If they conflict with `DESIGN.md` on substance, ask.
- **Self-contained package.** This folder gets its own `pyproject.toml` and is installed in editable mode (`pip install -e .` from this folder). Don't import from other projects in the repo, and don't make them import from this one.
- **Dependencies.** If the repo already has a shared environment or pinned versions of the packages below, use those. Otherwise declare dependencies in this folder's `pyproject.toml`. Don't add them to a root-level requirements file.
- **Large artifacts stay out of git:** generated datasets, checkpoints, logs, plots. Write them to `outputs/` in this folder and gitignore it with a `.gitignore` in this folder, not the root one.
- Commit messages for this project start with the folder name, e.g. `sindy-prior: M0 vocabulary builder`.

## Scope rules

- Build **v1 only** (DESIGN.md §0–§13), in milestone order **M0 → M1 → M2 → M3** (§13). Finish a milestone, with its tests passing, before starting the next.
- **Do not implement anything from DESIGN.md §14 (Extras)** unless explicitly asked, even if it looks like a small or obvious improvement. That includes the signed-log channel, mask token, stats row/CLS readout, global token, ISAB, multiple PMA seeds, per-node stats, RVM ΔL feature, Δz clamp, focal loss, auxiliary heads, REINFORCE, padding/mixed batches, extra operators/atoms, wrapped angles, and every pipeline extra.
- **Keep the generator general.** Don't add structure that exists only to match a benchmark system (§0.3). The benchmarks must stay held out.
- If something in v1 looks underspecified, pick the simplest option consistent with DESIGN.md, write the choice down in `NOTES.md`, and carry on. Ask only if the choice is hard to reverse.

## Stack

- Python 3.11, PyTorch ≥ 2.2, SymPy, NumPy, SciPy (Savitzky–Golay only). Matplotlib for diagnostic plots. pytest.
- No other ML frameworks. No PySR/ODEFormer in v1.
- Integration: our own batched fixed-step RK4 in torch, with a batched linear solve for rational systems (DESIGN §2.6). No torchdiffeq.
- Config: plain dataclasses + YAML files in `configs/`.

## Layout (relative to this folder)

```
pyproject.toml
.gitignore      outputs/, caches
sindy_prior/
  vocab/        grammar.py  canonical.py  vocabulary.py  dag.py
  data/         generator.py  integrate.py  inputs.py  measure.py  labels.py
                benchmarks.py  dataset.py
  features/     scale_stats.py  library.py  screening.py  normalizers.py
  model/        cell_embedding.py  axial.py  pooling.py  tree_encoder.py
                pair_scorer.py  set_refiner.py  calibration.py  model.py
  downstream/   evidence_search.py
  train.py  evaluate.py
configs/        smoke.yaml  m1.yaml  v1.yaml
tests/
outputs/        datasets, checkpoints, logs, plots (gitignored)
NOTES.md        decisions and deviations log
```

## Code conventions

- **Row-vector convention** (DESIGN §1). Every tensor-producing function gets a docstring with input and output shapes, batch dimension first, e.g. `H: [B, N, V, d]`.
- **No positional encodings** on the sample or variable axis. **No parameter may depend on a variable index** (from M2 onward; M1 deliberately uses per-index embeddings).
- **Raw vs normalised data:** normalise only inside `cell_embedding.py`. Θ, screening stats and the downstream fit always use raw (smoothed) data.
- **One differentiator** (`data/measure.py`) for training, validation and benchmark systems alike.
- Random IDs are drawn inside the forward pass on every call, including at eval.
- Generator, vocabulary, labels and benchmarks must use the **same** canonicalisation function.
- Equivalence classes (DESIGN §2.8) are computed on the noise-free trajectory with exact derivatives, and stored with each example.
- Use `index_copy` (out-of-place) in the tree encoder, never in-place writes into tensors autograd needs.
- Seed everything through one `seed_all(seed)` helper. Save the validation and test sets to disk with their seeds.
- Save normaliser statistics (§4.5, §6.2) and the fitted temperature τ with every checkpoint.

## Tests (must pass before a milestone counts as done)

**M0**
- `test_canonical_idempotent`: canonicalising twice gives the same result as canonicalising once.
- `test_vocab_closed_under_relabelling`: for every bucket, every state permutation (x and ẋ permuted together) maps the vocabulary to itself (DESIGN §3.4).
- `test_vocab_sizes`: vocabulary sizes are within 10% of the DESIGN §3.2 table.
- `test_generator_terms_in_vocab`: across 1k generated systems per bucket, every true term is found in the vocabulary.
- `test_benchmarks_in_vocab`: every term of every benchmark system's canonical form (DESIGN §0.3) is in its bucket's vocabulary.
- `test_labels_match_dynamics`: for noise-free data with exact ẋ, OLS on the true support reproduces ẋ_i with relative residual < 1e-6, for explicit **and** rational systems.
- `test_equivalence_classes`: in a second-order system, θ(x)·ẋ_p and θ(x)·v land in the same class; unrelated terms don't; a pair related only affinely (θ' = aθ + b, b ≠ 0) does **not** land in the same class; a column that is constant along the trajectory lands in the constant term's class.
- `test_rational_integration`: for a system with D̃ ≠ 0, the integrated trajectory satisfies (I + D̃)ẋ = N to solver tolerance.
- `test_dag_matches_trees`: the DAG has one node per unique subexpression, and each root's subtree reconstructs its SymPy term.
- `test_screening_sanity`: a column equal to the target gives ρ = 1; a pure-noise column gives |ρ| small.
- `test_rejection`: blown-up, constant and ill-conditioned trajectories are rejected.

**M1/M2**
- `test_shapes`: a forward pass on the smoke config returns `z`, `z_ref`, `pi` with shape `[B, n, T]`, for every bucket, including T < 64.
- `test_sample_order_invariance`: shuffling the N samples leaves `pi` unchanged (to fp tolerance, same ID draw).
- `test_variable_equivariance` (M2): permuting states (IDs and vocabulary permuted consistently) permutes `pi` accordingly. Average over 16 ID draws; tolerance 1e-2.
- `test_refiner_zero_init`: at initialisation, `z_ref == z`.
- `test_overfit_one_batch`: the model drives the loss on a single fixed batch close to zero.

**Downstream**
- `test_evidence_search_recovers_truth`: with noise-free data and π = 0.9 on true terms, 0.05 elsewhere, the search returns the true support (equivalence-aware), for one explicit and one rational system.

## Running

All commands are run **from this folder**, after `pip install -e .`. Run tests with `pytest tests/` here, so they don't pick up other projects' tests.

- `configs/smoke.yaml`: tiny model (d=32, L=1, N=64, D₀=2), runs on CPU in under a minute. Use it for all tests and CI.
- `configs/m1.yaml` and `configs/v1.yaml`: GPU training per DESIGN §11.
- `python -m sindy_prior.train --config configs/v1.yaml`
- `python -m sindy_prior.evaluate --ckpt <path> --suite {synthetic,heldout,benchmarks}`

## Logging

Log to stdout and CSV (no external services): training loss per stage, validation stage-1 recall@K, recall@{10,20,40}, ECE and the stats-only baseline recall, each broken down by bucket and by explicit/rational. Log generator rejection rates per bucket.
