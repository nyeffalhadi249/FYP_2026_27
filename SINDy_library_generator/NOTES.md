# NOTES: decisions and deviations

Choices made where DESIGN.md is underspecified, per CLAUDE.md ("pick the simplest option, write it down").

## Environment

- No shared environment or pins in the repo, so this folder has its own `.venv/` (gitignored), with deps declared in `pyproject.toml`. Set up with:
  `python -m venv .venv && .venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu && .venv/Scripts/python -m pip install -e .[test]`
- This machine has no GPU, so the CPU torch build is installed. GPU training (M1+) needs a CUDA build.
- Modules added beyond the CLAUDE.md layout: `sindy_prior/config.py` (dataclass config), `sindy_prior/utils.py` (`seed_all`, RNG helpers), `sindy_prior/data/diagnostics.py` (M0 plots and rejection rates).

## M0: vocabulary

- **Symbols**: `x1..xn`, `dx1..dxn`, `u1`. The variable axis is always ordered `[x_1..x_n, dx_1..dx_n, u_1..u_m]`.
- **Canonicalisation** (`vocab/canonical.py`): orient trig arguments (`sin(-a) -> -sin(a)`, `cos(-a) -> cos(a)`, using SymPy's `could_extract_minus_sign`, which gives `x_a - x_b` with a < b), then `powsimp`, then strip the numeric coefficient with `as_coeff_Mul`. It returns `(coeff, term)` so signs are tracked when specs are mapped onto vocabulary columns. Results are memoised.
- **Constant term `1`** has no symbol. In the DAG it is a nullary operator node `one`, so there is still no constant leaf (§3.5). The tree encoder (M2) will give it a learned embedding.
- **Operators**: `pow_k` for k = 2..D0, so the D0 ∈ {4, 5} experiments get `pow4`/`pow5`. With D0 = 3 this is exactly §3.5.
- Vocabulary sizes match the §3.2 table exactly for every bucket (no duplicates arise).
- **Two evaluators.** Θ for the model uses SymPy `lambdify` → torch (§6.1). The integrator's right-hand side uses a structured evaluator (trig-atom table × monomial table × dx/u factors) built by parsing the canonical terms, because looping over ~800 lambdified expressions at every RK stage is far too slow. A test checks that the two agree to 1e-12 in every bucket.

## M0: generator

- **Term complexity** (§2.3 weights): number of nodes in the §3.5 expression tree (e.g. `x1` = 1, `x1**2` = 2, `sin(x1 - x2)` = 5).
- **Coupling terms** (§2.4): 1 or 2 per row with equal odds, sampled with the same `exp(-λ·complexity)` weights as the RHS, without replacement, respecting state types.
- If fewer allowed terms exist than the drawn `k_i` (e.g. n = 1 with an angle state), `k_i` is clipped.
- **Second-order layout**: positions and velocities go to *random* state indices (with a random pairing), not the first and second half. This keeps the generator symmetric.
- **Stabiliser with D0 < 3** (smoke config): `x_i^3` isn't in the vocabulary, so the stabiliser falls back to `-c x_i`.
- **Input guarantee** (§2.3): the added term is `τ·u` with τ an allowed trig atom (including 1), drawn with complexity weights, added to a random non-kinematic row.
- Regression form everywhere: a coupling entry `D~_ij = d·θ(x)` is stored as the term `θ(x)·dx_j` with coefficient `-d`.
- **Pilot run** (§2.6): fixed step 0.01 for 400 steps (t = 4), with inputs generated for a unit time scale (r = 1). r is clipped to [0.01, 100], and a NaN r becomes 1. A system that blows up in the pilot is rejected and counted under `nonfinite_or_large`.
- **Input signals** (§2.5), relative to r: multisine with 3–8 angular frequencies `r·logU[0.1, 3]`, random phases, unit RMS; low-pass noise filtered in the FFT domain by `1/sqrt(1 + (ω/ω_c)^4)` with `ω_c = r·logU[0.1, 3]`, unit std; random steps with exponential holds of mean `logU[0.5, 10]/r` and levels `U[-√3, √3]`. All are then scaled by `A = logU[0.1, 5]`.
- **RK4 inputs** are evaluated on a half-step grid. The condition number of `I + D~` is checked at the recorded sample points, not at every RK stage. Diverging states (non-finite or |x| > 1e6) are frozen to NaN and rejected.
- For n = 1 the condition number of the 1×1 matrix is always 1, so a singular `1 + D~` there shows up as a blow-up, not as `ill_conditioned`.
- **Length**: `2N + 10` raw samples, which is exactly `2N` after the 5-sample trims. `N` points are subsampled from those `2N`.

## M0: measurement, labels, features

- Noise std is `σ_rel · std(clean signal over the whole trajectory)`, per variable.
- Savitzky–Golay is applied as a valid-mode `conv1d` with `scipy.signal.savgol_coeffs` kernels. Valid mode *is* the 5-sample trim at each end.
- **Equivalence classes** are computed on the trimmed noise-free trajectory (the same `2N` time points as the measured data, before subsampling) with exact ẋ, using **uncentred cosine similarity** (DESIGN §2.8, revised). Overlapping classes within a row are merged. They are stored as `class_of: [B, n, T]` (class id per row, -1 = none), with `labels = class_of >= 0`. Classes are computed once in the acceptance loop (`simulate_accepted`, needed for rule (b) below) and reused by `process`.
- **Rejection rules added after M0 review** (DESIGN §2.6, revised):
  - (a) State and input variance are checked on the trimmed window (the samples the data and labels come from), not on the raw trajectory. A first version also required variance on the second half of the window. That clause was dropped after review: it rejected systems that settle after an informative transient and biased the prior toward sustained excitation.
  - (b) An example is rejected if any equivalence class has more than `min(8, max(ceil(0.05·T), 4))` members (`max_class_ceiling`, `max_class_frac`, `max_class_floor` in config), i.e. 4, 4, 5, 6 for n ≤ 2 and 8 for n ≥ 3. The floor keeps the rule usable for small vocabularies. The ceiling stops 5% of T from allowing classes of ~40 in the large buckets. Logged as reason `large_equiv_class`.
  - Benchmarks go through `simulate` and so get rule (a), but not rule (b). They are fixed test systems, not samples from the prior.
- **Screening** (§6.2): constant columns get ρ = 0 (a zero column after centring). Log-std clamps std at 1e-8. The residual OLS uses a pseudo-inverse of the Gram matrix, because the top-5 columns can be exactly collinear (a plain solve failed in float32). Max collinearity is taken over the top-K by |ρ|, K = min(64, T).
- **Saved datasets** hold Z, labels and specs but not Θ or stats. Those are recomputed from Z on load (deterministic), which keeps n = 4 sets small.

## M0: benchmarks

- Normalisation: `M0` = constant part of each entry of `M(x)` (terms with no symbols; `cos θ` has constant part 0), then `D~ = M0^{-1}(M - M0)` and `N = M0^{-1} f`, expanded without touching trig arguments.
- Parameters: Lorenz (10, 28, 8/3); LV (2/3, 4/3, 1, 1); VdP μ = 1; Duffing δ = 0.3, α = -1, β = 1, γ = 0.5, u = cos(1.2t); Kuramoto ω = (1, 1.3, 1.7), K = 1; MM V = 1, K = 0.5 in the §0.3 form `(K + s)ṡ = -Vs + Ku`, with inflow u = 0.6 + 0.3 cos(0.7t); pendulum g/L = 9.81 (undamped); cart-pole M = 1, m = 0.1, l = 0.5 (θ from upright), force = fixed multisine; double pendulum m = l = 1, g = 9.81.
- Benchmarks use the same integrator, pilot time-scale rule and measurement function, with `Δt_s·r` fixed to 0.05 by default.

## Open questions / observations (M0 diagnostics, 48 examples/bucket, N = 512, seed 0)

Produced by `python -m sindy_prior.data.diagnostics --config configs/v1.yaml --per-bucket 48 --out outputs/m0`.

| bucket | T | rejection rate | true terms/row | positive labels/row (mean / median) | rows with > 3× inflation |
|---|---|---|---|---|---|
| (1,0) | 15 | 0.47 | 3.0 | 5.4 / 4 | 0.13 |
| (1,1) | 21 | 0.26 | 3.6 | 4.4 / 4 | 0.02 |
| (2,0) | 86 | 0.40 | 3.4 | 7.3 / 5 | 0.18 |
| (2,1) | 107 | 0.48 | 3.4 | 5.8 / 4 | 0.12 |
| (3,0) | 293 | 0.57 | 3.6 | 11.0 / 6 | 0.20 |
| (3,1) | 345 | 0.58 | 3.8 | 6.5 / 5 | 0.10 |
| (4,0) | 751 | 0.69 | 3.5 | 11.4 / 6 | 0.25 |
| (4,1) | 856 | 0.76 | 3.2 | 7.3 / 4 | 0.13 |

1. **Rejections are almost all blow-ups** (`nonfinite_or_large`), rising from 26% to 76% with n. With ±10 coefficients and cubic terms this is expected. It only costs generation time, but it does bias the accepted distribution toward dissipative systems.
2. **Equivalence-class inflation near equilibria.** Trajectories that settle onto a fixed point quickly (state std ~1e-3, which still passes the 1e-6 variance rule) make almost every column an affine function of one slow coordinate. §2.8 then puts hundreds of terms in one class (seen: >250 positives per row in a (4,0) example). It is rare in the median but drives the mean up, mostly in m = 0 buckets (no input to keep the system excited). Implemented exactly as specified. **Needs a decision** before M1 training, e.g. rejecting such trajectories or capping class size.
3. **Generation speed.** At N = 512 a batch needs ~10k sequential RK4 steps (substeps = 10 × 1034 samples). On this CPU a 48-example (4,1) batch takes ~5 min including retries. On a GPU this is kernel-launch bound. M1 will probably need pre-generated shards or a generation worker, not strictly on-the-fly generation.
4. Angle states often rotate (linear drift), and many m = 0 systems settle within a few characteristic times. That is consistent with §2, noted for the write-up.

### After the fix (cosine classes + rules (a), (b)); same settings, `outputs/m0_fix/`

| bucket | rejection rate (before → after) | positives/row, mean (before → after) | rows > 3× true (before → after) | rejections by reason: blow-up / low var (a) / large class (b) |
|---|---|---|---|---|
| (1,0) | 0.47 → 0.81 | 5.4 → 2.9 | 0.13 → 0.02 | 109 / 93 / 2 |
| (1,1) | 0.26 → 0.24 | 4.4 → 4.5 | 0.02 → 0.00 | 14 / 0 / 3 |
| (2,0) | 0.40 → 0.77 | 7.3 → 4.0 | 0.18 → 0.03 | 94 / 67 / 1 |
| (2,1) | 0.48 → 0.63 | 5.8 → 4.3 | 0.12 → 0.00 | 64 / 13 / 2 |
| (3,0) | 0.57 → 0.80 | 11.0 → 5.0 | 0.20 → 0.03 | 131 / 58 / 0 |
| (3,1) | 0.58 → 0.69 | 6.5 → 4.7 | 0.10 → 0.01 | 94 / 11 / 1 |
| (4,0) | 0.69 → 0.80 | 11.4 → 4.6 | 0.25 → 0.05 | 155 / 40 / 0 |
| (4,1) | 0.76 → 0.79 | 7.3 → 4.6 | 0.13 → 0.03 | 154 / 26 / 0 |

- Rule (a) does most of the work; rule (b) is a rare backstop (0–3 per bucket). No row has more than 10% of T positive any more.
- The cost is rejection: m = 0 buckets reject ~80%. For (1,0) a 1-D autonomous system can only settle, blow up or rotate, so accepted (1,0) systems are now mostly rotating angles. Note for the write-up.
- **Superseded.** These numbers are for the first version of rule (a), with the second-half clause, plus the 5% cap. Comparison runs (`outputs/m0_trimonly/`, `outputs/m0_cap8/`, scratch scripts) led to the adopted rule: trimmed-window variance plus cap `min(8, max(ceil(0.05·T), 4))`. Expected from those runs, per bucket under its cap: rows with > 3× true positives 0.00 / 0.00 / 0.00 / 0.02 for n ≤ 2 and 0.15 (3,0), 0.04 (3,1), 0.11 (4,0), 0.04 (4,1); about 15–60% of accepted examples settle within the window; rejection ~0.4–0.8. Watch (3,0) in training. If its labels look noisy, a ceiling of 5 for n ≥ 3 is the next step. Not re-run with the exact final rule (by decision).
- Generation cost per batch is dominated by fixed per-step dispatch overhead (~44k RHS evaluations per `simulate` call, ~0.2–0.4 ms each on this CPU), nearly independent of batch size. Small retry batches (B = 2) cost as much as large ones. A cheap speed-up is a minimum retry batch size; not done yet.
