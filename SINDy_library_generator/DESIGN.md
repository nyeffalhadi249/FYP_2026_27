# Learned library priors for Bayesian SINDy — design spec (v1)

## 0. Purpose and scope

Train a neural network that maps **trajectory data → a prior inclusion probability for every candidate library term**, per equation. Those probabilities become the per-term priors of a Bayesian SINDy fit, which picks the final model and its coefficients.

The network only has to be *complete*: it needs high recall, and false positives are cheap because Bayesian SINDy prunes them. The coefficients and the final term selection stay with Bayesian SINDy.

**This document specifies v1.** Everything outside the v1 scope is listed in **§14 Extras (deferred)**. Nothing from §14 is to be implemented in v1. Where this spec mentions an alternative design, v1 uses the one marked "v1".

### 0.1 Problem class

v1 covers **first-order ODE systems with inputs**, written in a form that is linear in the derivatives:

$$
\big(I + \tilde D(x)\big)\,\dot x = N(x, u),\qquad x \in \mathbb{R}^{n},\ u \in \mathbb{R}^{m}
$$

- $N(x, u)$ is a sparse combination of vocabulary terms (§3).
- $\tilde D(x)$ is a sparse matrix of **non-constant** vocabulary terms. Its constant part has been normalised to the identity.
- **Explicit systems** are the special case $\tilde D = 0$: $\dot x = N(x, u)$.
- **Rational / implicit systems** have $\tilde D \neq 0$. This covers denominators with a constant part (Michaelis–Menten-type saturation) and state-dependent coupling between derivatives (mass-matrix mechanical systems written in first-order form).

Row $i$ rearranges into an **ordinary sparse linear regression with target $\dot x_i$**:

$$
\dot x_i = N_i(x, u) - \sum_{j=1}^{n}\tilde D_{ij}(x)\,\dot x_j
$$

The regressors are vocabulary terms in $(x, u)$, plus non-constant terms multiplied by some $\dot x_j$. Two properties make the labels unique: the normalisation (the constant coefficient of $\dot x_i$ in row $i$ is 1) and the requirement that $\tilde D$ has no constant entries. Together they remove both the scale ambiguity and constant row-mixing.

### 0.2 Assumptions (v1)

1. The dynamics have the form in §0.1, with every term drawn from the vocabulary grammar (§3).
2. The constant part of the derivative-coupling matrix is invertible, so normalising it to $I$ is possible.
3. System sizes: $n \in \{1, 2, 3, 4\}$ states and $m \in \{0, 1\}$ inputs, giving 8 buckets (§3.6). Number of variables: $V = 2n + m$ (states, derivatives, inputs).
4. **All states and inputs are observed** with noise. $\dot x$ is *estimated* by a fixed differentiator, identical in training and evaluation (§2.7).
5. Autonomous apart from the inputs: no explicit time dependence. Time-varying forcing enters through $u$.
6. Complete data: no missing samples or variables.

These are structural assumptions, not physics. State them explicitly in the write-up.

### 0.3 Benchmark systems (held out, never in training)

Each is simulated with its own true equations and written in the canonical form of §0.1. A test (CLAUDE.md) checks that every canonical term is in the vocabulary.

| System | n | m | Form | Exercises |
|---|---|---|---|---|
| Lorenz | 3 | 0 | explicit, polynomial | chaos, bilinear terms |
| Lotka–Volterra (2 species) | 2 | 0 | explicit, polynomial | bilinear terms |
| Van der Pol | 2 | 0 | explicit, polynomial (first-order form) | limit cycle, cubic terms |
| Forced Duffing | 2 | 1 | explicit, polynomial + input | forcing via $u = \cos\omega t$ |
| Kuramoto (3 oscillators) | 3 | 0 | explicit, trig of differences | phase coupling, constant drift |
| Michaelis–Menten with inflow | 1 | 1 | rational ($s\,\dot s$ term) | denominator via $\tilde D$ |
| Pendulum | 2 | 0 | explicit, trig | angle-type state |
| Cart-pole | 4 | 1 | rational (mass coupling) | trig × derivative coupling |
| Double pendulum | 4 | 0 | rational (mass coupling) | coupled trig, Coriolis terms |

For example, Michaelis–Menten $(K + s)\dot s = -Vs + K u$ normalises to $\dot s = -\tfrac{V}{K}s + u - \tfrac1K s\,\dot s$.

---

## 1. Conventions (apply everywhere)

- **Row vectors.** A $d$-vector is $1\times d$; matrices act from the right: $y = xW$.
- **Shapes** are given per example. The batch dimension $B$ comes first in code.
- **No positional encodings** on the sample axis or the variable axis.
- **No variable-index parameters.** Nothing learned may depend on a variable's index. Pairing comes only from random IDs (§4.4).
- **Raw vs normalised data.** Normalisation happens only inside the cell embedding. Library evaluation (Θ), screening statistics and the downstream SINDy fit all use **raw** (smoothed) data.
- **Symbols:**

| Symbol | Meaning | v1 value |
|---|---|---|
| $n$ | number of states = number of equations | 1–4 |
| $m$ | number of inputs | 0–1 |
| $V$ | number of variables | $2n + m$ |
| $N$ | subsampled points per example | 512 |
| $T$ | vocabulary size (bucket-dependent) | ~15–860 |
| $d$ | embedding width | 128 |
| $n_h$ | attention heads | 4 ($d_h = 32$) |
| $L$ | axial blocks | 6 |
| $K$ | refinement candidates per equation | $\min(64, T)$ |
| $R$ | refinement blocks | 2 |

`MHA`, `LN` and the FFN $\phi$ are defined once in §5.1 and reused.

---

## 2. Synthetic data generator

The generator **defines the prior** the network learns. Keep it broad and symmetric, and keep it free of any one benchmark's structure.

### 2.1 Overview per example

1. Sample a bucket $(n, m)$ (§3.6).
2. Sample structure: optional second-order layout, state types (§2.2).
3. Sample $N(x, u)$ (§2.3) and, optionally, $\tilde D(x)$ (§2.4).
4. Sample an input signal and initial conditions (§2.5).
5. Integrate with time-scale-adaptive sampling; reject bad trajectories (§2.6).
6. Add noise, smooth, estimate $\dot x$ (§2.7).
7. Build labels with equivalence classes (§2.8), Θ and stats (§6), then subsample $N$ points.

Generate on the GPU on the fly for training. Save a fixed validation set and fixed test sets to disk.

### 2.2 Structure

- **Second-order layout** (probability 0.3, only when $n$ is even): split the states into positions $p_1..p_{n/2}$ and velocities $v_1..v_{n/2}$. **Kinematic rows** are exactly $\dot p_j = v_j$. The velocity rows are sampled like any other row (§2.3–2.4). Otherwise every row is a general row.
- **State types.** Each state that isn't a velocity is an **angle** with probability 0.35; otherwise it is **linear**. Velocities are always linear.
  - Angle states appear in the generated dynamics only inside trig atoms.
  - Linear states appear only in polynomial factors.
  - The vocabulary is symmetric and doesn't know these types. The network has to infer them from the data.

### 2.3 Right-hand side $N(x, u)$

For each non-kinematic row $i$:

- Draw $k_i \sim \mathcal U\{1, \dots, 5\}$ terms from vocabulary categories (a) and (c) (§3.2), with probability $\propto \exp(-\lambda\,\mathrm{complexity}(t))$, $\lambda = 0.5$, respecting the state types (§2.2).
- **Stabiliser** (probability 0.7, only if state $i$ is linear): add $-c\,x_i$ or $-c\,x_i^3$ (equal odds), $c \sim \exp(\mathcal U[\log 0.1, \log 2])$. It counts as a true term.
- Coefficients: random sign, magnitude $\exp(\mathcal U[\log 0.1, \log 10])$.
- If $m = 1$, make sure the input appears in at least one row; if it doesn't, add a $\tau\cdot u$ term to a random row.

### 2.4 Derivative coupling $\tilde D(x)$

- With probability 0.3 the system is **rational**. Each non-kinematic row then gets 1–2 coupling terms $\theta(x)\,\dot x_j$ from category (b), with $j$ chosen among the non-kinematic states (including $j = i$). Coefficient magnitudes are $\mathcal U[0.1, 0.5]$ with a random sign.
- Otherwise $\tilde D = 0$.

### 2.5 Inputs and initial conditions

- **Input** $u(t)$ when $m = 1$: one of these, chosen uniformly per trajectory:
  - a multisine with 3–8 random frequencies;
  - low-pass filtered Gaussian noise;
  - random steps.
  
  Frequencies and hold times are set relative to the system time scale (§2.6). Amplitude $\exp(\mathcal U[\log 0.1, \log 5])$.
- **Initial conditions:** angles $\mathcal U[-\pi, \pi]$; linear states $\mathcal U[-2, 2]$.

### 2.6 Integration, time scale and rejection

- At each RK stage, solve $(I + \tilde D(x))\,\dot x = N(x, u)$ for $\dot x$ with a batched linear solve. Use batched fixed-step RK4 in PyTorch on the GPU.
- **Time scale:** run a short pilot integration and estimate a characteristic rate $r = \mathrm{median}_t\big(\|\dot x\| / \|x - \bar x\|\big)$. Set the output sample interval $\Delta t_s = \mathcal U[0.02, 0.2]/r$ and the integration step $\Delta t_s / 10$. This keeps systems with very different speeds comparable.
- **Length:** at least $2N$ samples after trimming the differentiator's edge effects.
- **Reject** a trajectory if any of these hold:
  - it contains NaN/Inf, or any $|x| > 10^3$;
  - the variance of any state is below $10^{-6}$, measured on the **trimmed** window (the samples the data and labels are built from). Trajectories that settle after an informative transient are kept;
  - the condition number of $I + \tilde D(x)$ exceeds $10^3$ anywhere along the trajectory;
  - $m = 1$ and the input variance on the trimmed window is below $10^{-6}$;
  - after labelling (§2.8), any equivalence class has more than $\min\big(8, \max(\lceil 0.05\,T\rceil, 4)\big)$ members (4, 4, 5, 6 for $n \le 2$; 8 for $n \ge 3$). This catches uninformative trajectories, e.g. near an equilibrium, on which many columns become proportional. The fixed ceiling keeps every row's true classes well inside the $K = 64$ refinement candidates.

### 2.7 Measurement model and differentiation (identical at train and test)

- Add Gaussian noise to $x$ and $u$ with standard deviation $\sigma_{\text{rel}}\cdot\mathrm{std}(\text{signal})$, where $\sigma_{\text{rel}} \sim \mathcal U[0, 0.05]$ per trajectory.
- Smooth $x$ and $u$ with a Savitzky–Golay filter (window 11, order 3).
- $\hat{\dot x}$ = Savitzky–Golay first derivative of the noisy $x$, same filter settings.
- Trim 5 samples at each end, then subsample $N$ indices uniformly at random without replacement.

The same function must be used for the benchmark systems.

### 2.8 Labels and equivalence classes

**True terms of row $i$:** every term of $N_i$, plus every $\theta\,\dot x_j$ term in row $i$ of $\tilde D$. For kinematic rows the only true term is $v_j$. Canonicalise each one with the vocabulary's canonicalisation (§3.3) and look up its index. **Assert** that every true term is found in the vocabulary.

**Equivalence classes.** Some terms are numerically identical on a given system. For example, in a second-order layout $\theta(x)\,\dot p_j \equiv \theta(x)\,v_j$, because $\dot p_j = v_j$ exactly. To handle this:

1. On the **noise-free** trajectory, using the integrator's exact $\dot x$, evaluate each true term's column and compare it with every other vocabulary column using **uncentred** cosine similarity. Don't use correlation: it centres the columns and would wrongly accept affine relations $\theta' = a\theta + b$, which are only interchangeable if a constant term absorbs $b$.
2. The class of true term $t$ is every term $t'$ with
   $$\frac{|\langle\theta_t, \theta_{t'}\rangle|}{\|\theta_t\|\,\|\theta_{t'}\|} > 0.9999$$
   (both columns must have $\|\theta\| > 10^{-8}$). This captures exact proportionality $\theta' \approx a\theta$, for example kinematic identities, and a column that is constant along the trajectory being equivalent to the constant term.
3. Equivalences are pairwise only. Near-identities involving three or more terms (θ ≈ aθ' + bθ'') are ordinary collinearity, which Bayesian SINDy handles, not label equivalence.
4. **Training label:** $\ell_{i,t'} = 1$ for every member $t'$ of every true term's class in row $i$, and 0 otherwise.
5. Store the class assignments with the example for evaluation (§12.2).

---

## 3. Vocabulary

### 3.1 Primitives

For a bucket $(n, m)$:
- symbols $x_j$, $\dot x_j$ ($j = 1..n$), $u_k$ ($k = 1..m$);
- **trig atoms** $\mathcal T$: $\{1\} \cup \{\sin x_j, \cos x_j\} \cup \{\sin(x_a - x_b), \cos(x_a - x_b) : a < b\}$, so $|\mathcal T| = n^2 + n + 1$;
- **polynomial atoms** $\mathcal P_D$: monomials in $\{x_j\}$ of total degree $\le D$, including 1.

### 3.2 Terms (shared across all rows of a bucket)

- **(a) state terms:** $\tau\cdot p$, with $\tau \in \mathcal T$, $p \in \mathcal P_D$. $D = D_0$ if $\tau = 1$, else $D_0 - 1$.
- **(b) derivative-coupling terms:** $\tau\cdot p\cdot\dot x_j$, with $\tau \in \mathcal T$, $p \in \mathcal P_1$, $(\tau, p) \neq (1, 1)$. That last condition keeps them non-constant (§0.1).
- **(c) input terms:** $\tau\cdot p\cdot u_k$, with $\tau \in \mathcal T$, $p \in \mathcal P_1$.

**v1 default:** $D_0 = 3$. Store $D_0$ in config, because the library-size experiment (§12.4) varies it.

Approximate sizes before deduplication:

| n | (a) | (b) | (c) per input | T (m = 0) | T (m = 1) |
|---|---|---|---|---|---|
| 1 | 10 | 5 | 6 | 15 | 21 |
| 2 | 46 | 40 | 21 | 86 | 107 |
| 3 | 140 | 153 | 52 | 293 | 345 |
| 4 | 335 | 416 | 105 | 751 | 856 |

Every term is valid for every row, so v1 has no pair mask.

### 3.3 Canonicalisation

- Build terms in SymPy. Apply default canonical ordering and `powsimp`. **Never** expand trig arguments.
- Drop numeric coefficients and signs (SINDy estimates them). Canonical orientation $a < b$ for differences: $\sin(x_b - x_a) \equiv \sin(x_a - x_b)$ up to sign.
- Deduplicate by canonical form. The function must be **idempotent**.

### 3.4 Closure under relabelling (required)

The vocabulary must be **closed under permutations of the state indices**, with $x_j$ and $\dot x_j$ permuted together, and likewise for inputs. Generating every term from the templates in §3.2 over all index assignments guarantees this. Write a test for it (CLAUDE.md).

### 3.5 Expression-tree conventions (for the tree encoder)

- **Operators (v1):** `add`, `mul` (commutative, n-ary); `neg`, `sin`, `cos`, `pow2`, `pow3` (unary).
- `Mul(-1, a)` → `neg(a)`. Integer powers → `pow_k`. No binary `pow` and no `div`.
- Leaves are symbols. There are no constant leaves.

### 3.6 Buckets

There are 8 buckets, $(n, m)$ with $n \in \{1..4\}$ and $m \in \{0, 1\}$. Each has its own vocabulary and its own DAG (§7.3). **Every batch contains a single bucket**: sample the bucket first, then generate the whole batch. Sample buckets with probability proportional to $\sqrt{T}$, so the larger, harder buckets are seen more often. With bucketing, v1 has no variable padding.

---

## 4. Cell embedding

**Input:** raw grid $Z \in \mathbb{R}^{N\times V}$, roles, state ids, and per-variable scale stats.
**Output:** $H^{(0)} \in \mathbb{R}^{N\times V\times d}$.

$$
c_{k,v} = \mathrm{LN}\Big(E_{\text{val}}(\tilde z_{k,v}) + r_{\text{role}(v)} + \mathrm{ID}_{\text{id}(v)} + S(\text{stats}_v)\Big)
$$

The last three parts are constant along $k$ and are broadcast over samples.

### 4.1 Normalisation

$\tilde z_{k,v} = (z_{k,v} - \mu_v)/\sigma_v$, with $\mu_v$ and $\sigma_v$ computed per example over the $N$ subsampled points. This is used only inside $E_{\text{val}}$.

### 4.2 Value encoding

$$
E_{\text{val}}(\tilde z) = \mathrm{MLP}\big([\,\tilde z,\ \sin(2\pi f_1\tilde z), \cos(2\pi f_1\tilde z), \dots, \sin(2\pi f_F\tilde z), \cos(2\pi f_F\tilde z)\,]\big)
$$

- $F = 16$. Frequencies are learnable, initialised log-spaced in [0.1, 10].
- Input width $1 + 2F = 33$.
- MLP: `Linear(33, d) → GELU → Linear(d, d)`, with no activation after the last layer.

### 4.3 Role embedding

`nn.Embedding(3, d)` with roles {`state`, `deriv`, `input`}.

### 4.4 Random identity vectors (pairing)

- Each **state** $j$ gets an ID shared by $x_j$ and $\dot x_j$. Each input $u_k$ gets its own ID.
- A fresh $\mathrm{ID} \sim \mathcal N(0, I/d)$ is drawn **on every forward pass**, at training and at test time, and multiplied by a learnable scalar (initialised to 1).
- **Inference:** average the final priors $\pi$ over 8 ID draws.

### 4.5 Scale embedding

The per-variable stats are computed on the **full trajectory**, after the §2.7 processing and before subsampling. Four stats:

| Stat | Transform |
|---|---|
| $\log\sigma_v$ | clip to [−8, 8] |
| $\mu_v / \sigma_v$ | clip to [−10, 10] |
| $(\min - \mu)/\sigma$ | — |
| $(\max - \mu)/\sigma$ | — |

After the transforms, standardise each stat with fixed means and stds estimated from 10k generated examples before training. Save them with the checkpoint.

$S = $ `Linear(4, d) → GELU → Linear(d, d)`.

---

## 5. Axial transformer

### 5.1 Building blocks

- $\mathrm{LN}(x) = \gamma \odot (x - \mu(x)\mathbf 1)/\sqrt{\sigma^2(x) + \epsilon} + \beta$, applied per row.
- Multi-head attention with queries $X \in \mathbb{R}^{T_q\times d}$ and keys/values $Y \in \mathbb{R}^{S\times d}$. For head $j$:
  $$Q_j = XW^Q_j,\quad K_j = YW^K_j,\quad U_j = YW^U_j,\qquad W^{\cdot}_j \in \mathbb{R}^{d\times d_h}$$
  $$A_j = \mathrm{softmax}_{\text{row}}\big(Q_jK_j^\top/\sqrt{d_h} + M\big)$$
  $$\mathrm{MHA}(X, Y; M) = [A_1U_1 \mid \cdots \mid A_{n_h}U_{n_h}]\,W^O$$
- FFN: $\phi(x) = \mathrm{GELU}(xW_1 + b_1)W_2 + b_2$, with $W_1 \in \mathbb{R}^{d\times 4d}$.

### 5.2 Block (pre-LN, variable attention first)

For block $\ell$, with $R_k = H_{k,:,:} \in \mathbb{R}^{V\times d}$ and $C_v = H_{:,v,:} \in \mathbb{R}^{N\times d}$:

1. **Variable attention**, for each $k$: $H'_{k,:,:} = H_{k,:,:} + \mathrm{MHA}_v(\mathrm{LN}_v(R_k))$.
2. **Sample attention**, for each $v$: $H''_{:,v,:} = H'_{:,v,:} + \mathrm{MHA}_s(\mathrm{LN}_s(C'_v))$. **Full attention** in v1.
3. **FFN**, per cell: $h^{(\ell+1)}_{k,v} = h''_{k,v} + \phi(\mathrm{LN}_f(h''_{k,v}))$.

Stack $L = 6$ blocks, then apply a final LN. Output: $H_{\text{out}} \in \mathbb{R}^{N\times V\times d}$.

**Implementation:** reshape to `[B·N, V, d]` for variable attention and to `[B·V, N, d]` for sample attention. Use `scaled_dot_product_attention` / flash attention.

---

## 6. Numeric screening statistics

### 6.1 Library matrix

$\Theta \in \mathbb{R}^{N\times T}$: every vocabulary term evaluated on the **raw** (smoothed) subsampled data using SymPy `lambdify` → torch. Category (b) terms use $\hat{\dot x}$. The targets are $Y = [\hat{\dot x}_1, \dots, \hat{\dot x}_n] \in \mathbb{R}^{N\times n}$.

### 6.2 Statistics per (row $i$, term $t$): 6 features

Centre each Θ column and each target, and scale them to unit norm.

| # | Feature | Definition |
|---|---|---|
| 1 | $\rho_{i,t}$ | $\mathrm{corr}(\theta_t, y_i)$ |
| 2 | $|\rho_{i,t}|$ | |
| 3 | Fisher z | $\operatorname{atanh}(\mathrm{clip}(\rho, \pm 0.999))\sqrt{N-3}$ |
| 4 | residual corr | $\mathrm{corr}(\theta_t, r_i)$, where $r_i$ is the OLS residual of $y_i$ on its top-5 terms by $|\rho|$ |
| 5 | raw log-std | $\log\mathrm{std}(\theta_t)$ on raw data |
| 6 | max collinearity | $\max_{t' \in \text{top-}K(i),\, t' \neq t}|\mathrm{corr}(\theta_t, \theta_{t'})|$ |

- Computed under `torch.no_grad()` inside the data pipeline.
- Each feature is standardised with fixed training-set means and stds (as in §4.5) before entering the model.
- If $T < 5$, the residual stat uses $\min(5, T-1)$ terms.

---

## 7. Variable pooling and term tree encoder

### 7.1 Pooling: PMA with one seed (v1)

For each variable $v$, with $\hat C_v = \mathrm{LN}_p(H_{\text{out}}[:, v, :])$:

$$
z_v = s + \mathrm{MHA}_p(s, \hat C_v),\qquad h_v = z_v + \phi_p(\mathrm{LN}(z_v))
$$

$s \in \mathbb{R}^{1\times d}$ is a learned seed shared across variables. Output: $h \in \mathbb{R}^{V\times d}$.

### 7.2 Term tree encoder

There's one vector $g_n \in \mathbb{R}^{1\times d}$ per DAG node, computed bottom-up. Operator embeddings are $\omega_o \in \mathbb{R}^{1\times 32}$.

- **Leaf** for variable $v(n)$: $g_n = \mathrm{LN}(h_{v(n)})W_L + b_L$
- **Unary** $o$ with child $c$: $g_n = \psi_1([\,\mathrm{LN}(g_c) \mid \omega_o\,])$
- **Commutative** $o \in \{\text{add}, \text{mul}\}$ with children $\mathrm{ch}(n)$:
  $$g_n = \psi_2\Big(\Big[\,\mathrm{LN}\Big(\textstyle\sum_{c\in\mathrm{ch}(n)}\rho(g_c)\Big) \;\Big|\; \omega_o \;\Big|\; \log|\mathrm{ch}(n)|\,\Big]\Big)$$
- **Term embedding:** $e_t = \mathrm{LN}(g_{\mathrm{root}(t)})$, so $e \in \mathbb{R}^{T\times d}$.

$\psi_1$, $\psi_2$ and $\rho$ are `Linear → GELU → Linear` with hidden width $2d$.

### 7.3 DAG implementation

- Hash-cons the whole bucket vocabulary into one DAG: one node per unique subexpression.
- Group nodes by height. Precompute index tensors per level (node ids, op ids, child ids, segment ids for n-ary sums, arities) and register them as buffers.
- Evaluate level by level with batched gathers, `index_add` for the n-ary sums, and out-of-place `index_copy`.
- Build one DAG per bucket at startup.

---

## 8. Pair scorer

### 8.1 Inputs

- Equation query $q_i = h_{\dot x_i}$, for $i = 1..n$.
- Term embedding $e_t$.
- Standardised stats $\tilde s_{i,t} \in \mathbb{R}^{6}$.

### 8.2 Score

$$
\mathrm{pre}_{i,t} = q_iW_q + b_q + e_tW_e + (q_i \odot e_t)W_p + \mathrm{MLP}_s(\tilde s_{i,t})W_s
$$

with $q$ and $e$ LayerNormed first, $W_q, W_e, W_p \in \mathbb{R}^{d\times 256}$, $\mathrm{MLP}_s$: 6 → 64 → 64, and $W_s \in \mathbb{R}^{64\times 256}$. Then

$$
a_{i,t} = \mathrm{GELU}(\mathrm{pre}_{i,t}) \in \mathbb{R}^{1\times 256},\qquad z_{i,t} = \mathrm{MLP}_z(a_{i,t})
$$

with $\mathrm{MLP}_z$: `Linear(256, 256) → GELU → Linear(256, 1)`.

### 8.3 Efficiency

Splitting the first layer like this means $q_iW_q$ is computed once per row and $e_tW_e$ once per term, then broadcast. If memory requires it, process $T$ in chunks. Use bf16.

### 8.4 Outputs

$z \in \mathbb{R}^{n\times T}$ and $a \in \mathbb{R}^{n\times T\times 256}$. Both go to set refinement.

---

## 9. Set refinement

### 9.1 Candidates

- Per row, take the top $K = \min(64, T)$ terms by $z_{i,t}$.
- Concatenate the candidates of **all rows** into one set of $nK$ tokens (joint across equations; at most 256 tokens).

### 9.2 Tokens

$$
x^{(0)}_{i,t} = [\,a_{i,t} \mid z_{i,t}\,]\,W_c + q_iW_\epsilon \in \mathbb{R}^{1\times d}
$$

- $W_c \in \mathbb{R}^{257\times d}$, $W_\epsilon \in \mathbb{R}^{d\times d}$.
- Stacked: $X^{(0)} \in \mathbb{R}^{nK\times d}$. No positional encodings.

### 9.3 Blocks

$R = 2$ pre-LN transformer blocks (self-MHA + FFN).

### 9.4 Readout

$$
\Delta z_{i,t} = \mathrm{LN}(x^{(R)}_{i,t})\,w_o + b_o
$$

**$w_o$ and $b_o$ are initialised to zero** (refinement starts as a no-op). Then

$$
z'_{i,t} = z_{i,t} + \Delta z_{i,t}\ \ \text{for top-}K\text{ pairs},\qquad z'_{i,t} = z_{i,t}\ \ \text{otherwise}
$$

---

## 10. Calibration and model output

$$
\pi_{i,t} = \epsilon + (1 - 2\epsilon)\,\sigma(z'_{i,t}/\tau),\qquad \epsilon = 0.01
$$

- $\tau$ is fitted **after training** by minimising unweighted BCE on the validation set (temperature scaling). Fix $\tau = 1$ during training.
- **Inference:** average $\pi$ over 8 random-ID draws (§4.4).

**Model interface:**
```python
out = model(batch)        # dict: z [B,n,T], z_ref [B,n,T], pi [B,n,T]
```

---

## 11. Training

- **Loss** (deep supervision): weighted BCE on both stages against the equivalence-class labels (§2.8), summed over all pairs, with positive-class weight $w_+ = 8$:
  $$\mathcal L = \mathrm{BCE}_{w_+}(z, \ell) + \mathrm{BCE}_{w_+}(z', \ell)$$
- **Optimiser:** AdamW, lr $3\times 10^{-4}$, weight decay 0.01, 2k-step linear warmup, cosine decay, gradient clipping at 1.0, bf16 autocast.
- **Batch:** 64 examples from a single bucket (§3.6).
- **Budget:** 100k steps initially. Stop early when validation recall@K plateaus.
- **Dropout:** 0 (synthetic data is unlimited).
- **Approximate parameter count:** axial ~1.6M, refinement ~0.45M, PMA ~0.2M, scorer ~0.2M, tree ~0.25M. Total ≈ 2.7M.

---

## 12. Downstream fit and evaluation

### 12.1 Downstream: prior-weighted evidence search (v1 harness)

Interface: `fit(Theta_raw, y, pi) -> (support, mean, cov)`. Your own Bayesian-SINDy implementation can replace it as long as it matches this interface.

For row $i$, take the candidate pool of the top $\min(64, T)$ terms by $\pi_{i,\cdot}$ and standardise the columns. For a support $S$:

- **Model:** $y = \Theta_S\xi + \varepsilon$, with $\varepsilon \sim \mathcal N(0, \sigma^2 I)$ and $\xi \sim \mathcal N(0, \alpha^{-1}I)$.
- **Evidence**, using $\Lambda = \alpha I + \sigma^{-2}\Theta_S^\top\Theta_S$:
  $$\log p(y \mid S) = -\tfrac12\Big[N\log 2\pi + N\log\sigma^2 + \log|\Lambda| - |S|\log\alpha + \sigma^{-2}y^\top y - \sigma^{-4}y^\top\Theta_S\Lambda^{-1}\Theta_S^\top y\Big]$$
  $\alpha$ and $\sigma^2$ come from type-II maximum likelihood (≤ 20 MacKay fixed-point iterations per $S$).
- **Objective:**
  $$J(S) = \log p(y \mid S) + \sum_{t\in S}\log\pi_t + \sum_{t\in\text{pool}\setminus S}\log(1 - \pi_t)$$
- **Search:** greedy forward–backward (add the best $\Delta J$, then try removals) until nothing improves.
- **Uniform-prior baseline:** the same search over the **full** library, with $\pi_t = \bar k / T$, where $\bar k$ is the mean number of true terms per row in the generator.

**Known limitation:** category (b) regressors contain the noisy $\hat{\dot x}$, which is also in the target. That is an errors-in-variables bias, shared with SINDy-PI. Report it and don't correct for it in v1.

### 12.2 Metrics

- **Network:** stage-1 recall@K (must be ≥ 0.99), recall@{10, 20, 40} and precision on $\pi$, expected calibration error. Recall counts a true term as hit if **any member of its equivalence class** is hit.
- **End-to-end support recovery (equivalence-aware):** map the recovered and true supports to class ids. A row is exactly recovered when every true class is hit exactly once and no other class is selected. Report this per row and per system, together with coefficient error on recovered terms.
- **Rollout error:** assemble $\hat N$ and $\hat{\tilde D}$ from the identified rows, solve $(I + \hat{\tilde D})\dot x = \hat N$ at each step, integrate from held-out initial conditions, and report normalised RMSE over a horizon of 20 characteristic times ($1/r$, §2.6). Chaotic systems (Lorenz, double pendulum) get a short horizon (2 characteristic times) plus an invariant-statistics comparison (state histograms).

### 12.3 Test sets

1. **In-distribution synthetic** (fixed seed), per bucket.
2. **Held-out compositions:** systems whose true terms combine atoms in ways excluded from training. For example, remove every $\cos(x_a - x_b)\cdot x_c x_d$ and every $\sin x_a \cdot\dot x_b$ term from the training generator, but not from the vocabulary.
3. **Benchmark systems** (§0.3), each at noise levels $\sigma_{\text{rel}} \in \{0, 0.01, 0.03, 0.05\}$, with trajectory lengths of 1k and 4k samples.

### 12.4 Experiments and ablations (v1 plan)

These are experiments on the v1 architecture. None of them adds a component.

- **Library-size curve (headline figure):** recovery rate vs $|T|$ (vary $D_0$ ∈ {2, 3, 4, 5}). Compare the uniform-prior baseline against network priors, at 2–3 noise levels, on synthetic data and on the benchmarks.
- **Explicit vs rational:** report everything separately for $\tilde D = 0$ and $\tilde D \neq 0$.
- **Stats-only baseline:** logistic regression on $\tilde s_{i,t}$ alone (SIS-style). The network must beat it.
- **Ablations:**
  - embeddings only (no stats);
  - no $q\odot e$ term;
  - no variable attention;
  - sample-first vs variable-first ordering;
  - $L \in \{2, 4, 6, 8\}$;
  - mean pooling vs PMA;
  - no refinement vs per-equation vs joint refinement;
  - $K \in \{32, 64, 128\}$;
  - no random IDs;
  - lookup-table term embeddings vs tree encoder, on held-out compositions.

---

## 13. Build milestones

- **M0 — data and vocabulary.** Grammar, canonicalisation, vocabulary per bucket, DAG builder, generator (all §2 features), differentiator, labels with equivalence classes, Θ and stats, benchmark systems in canonical form. Tests in CLAUDE.md. Plot sample trajectories per bucket for a visual check, and record rejection rates per bucket.
- **M1 — scaffold model.** One bucket, (3, 0). Term embeddings from a lookup table indexed by term id. Learned per-index variable embeddings in place of random IDs. No set refinement. Train end-to-end and confirm recall rises well above the stats-only baseline. *This is a stepping stone toward v1, not a separate model.*
- **M2 — v1 complete.** Replace the lookup table with the tree encoder and the per-index embeddings with random IDs. Add set refinement, all 8 buckets, calibration, the downstream harness (§12.1) and the full evaluation (§12.2–12.3).
- **M3 — experiments.** §12.4.

---

## 14. Extras (deferred — do NOT implement in v1)

These are ideas raised during design and explicitly left out of v1. Implement one only when asked.

**Problem class and data**
- Implicit systems whose derivative coupling has **no constant part**: SINDy-PI with multiple left-hand-side candidates, null-space screening.
- Larger systems ($n > 4$, $m > 1$).
- Partial observation / latent states, and missing data.
- Explicit time dependence.
- Wrapped angle observations (with unwrapping before differentiation) plus a jump-ratio scale stat for detecting them.
- More atoms and operators: `exp`, `tanh`, `abs`, harmonics (`scale_k`), sums $x_a + x_b$, products of two trig atoms, and the matching vocabulary growth.
- PDEs.

**Cell embedding**
- Signed-log raw-value channel $\mathrm{sign}(z)\log(1 + |z|)$ in $E_{\text{val}}$.
- Mask token for missing cells.
- **Stats row:** an extra CLS-like "stats sample" row that takes part in sample attention. Enables CLS-readout pooling.
- Global token (Δt, N, noise estimate) as an extra column with a `global` role.
- Extra scale stats: lag-1 autocorrelation, dominant frequency relative to the sampling rate.
- Coordinate tokens (one token per state holding $[x_j, \dot x_j]$) as an alternative to random IDs.
- Weak-form tokens (test-function integrals) instead of pointwise derivatives.

**Axial transformer**
- ISAB (induced set attention, $m \approx 32$ inducing points) for sample attention when $N$ is large.

**Pooling**
- CLS readout from the stats row.
- Multiple PMA seeds ($k > 1$) with projection.

**Tree encoder**
- Per-node numeric stats: evaluate each subexpression on the data and feed its statistics into the node update.
- Alternative encoders: child-sum Tree-LSTM, transformer over prefix tokens, bidirectional GNN on the DAG.

**Pair scorer**
- RVM marginal-likelihood gain $\Delta\mathcal L_{i,t}$ (Tipping & Faul add criterion) as a 7th stat.

**Set refinement**
- Lower clamp on corrections, $\Delta z \ge -c$, if refinement reduces recall.

**Training**
- Focal loss instead of weighted BCE.
- Auxiliary heads: regress $\log|\xi|$ for true terms; per-variable "is angle" classifier.
- REINFORCE fine-tuning with Bayesian-SINDy log-evidence as the reward.
- Mixed-size batches with variable/sample padding and masks.

**Pipeline**
- Residual loop: feed (data, current library, residual) back to propose missing terms.
- Grammar-guided beam search that grows the library from scored subexpressions (no full enumeration).
- Active excitation design using the posterior.
- Errors-in-variables correction for category (b) regressors.

**Baselines**
- ODEFormer beam outputs decomposed into a library (no training required).
- AutoSINDy-style PySR library construction.
