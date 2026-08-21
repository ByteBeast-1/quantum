# The Complete QBNN Guide
## Quantum Bayesian Neural Networks — from first principles to running code

> **Read this document if you want to understand the whole project.**
> It assumes no prior quantum computing knowledge and builds up to every design
> decision, every line of the architecture, and every number we measured.
>
> Base paper: [Quantum Bayesian Neural Networks, arXiv:2107.09599](https://arxiv.org/abs/2107.09599)

---

# TABLE OF CONTENTS

| Part | Topic |
|---|---|
| 0 | The project in one page |
| 1 | The problem: why quantum neural networks fail |
| 2 | Background you actually need |
| 3 | Three problems, three solutions |
| 4 | The architecture, layer by layer |
| 5 | The quantum circuit, gate by gate |
| 6 | One dot product, end to end, with real numbers |
| 7 | The training loop |
| 8 | The codebase: every file and what it does |
| 9 | How to run it |
| 10 | What we measured |
| 11 | Defects found in the reference implementation |
| 12 | Limitations and what is NOT established |
| 13 | Defense Q&A |

---

# PART 0 — THE PROJECT IN ONE PAGE

**What it is.** A neural network whose matrix multiplications are performed by a
quantum computer instead of a CPU, trained using Bayesian statistics instead of
gradient descent.

**Why that is hard.** Quantum hardware is noisy. Every time you measure a
quantum computer you get a slightly wrong answer, randomly. Normal neural
network training breaks completely under this: gradients become garbage, and
errors compound layer after layer.

**The standard fix, and why it is bad.** Run the same quantum circuit 30-50
times and take the median. The noise averages out — but you have just made your
"fast" quantum computer 30-50x slower. The speed advantage that justified using
quantum hardware is gone.

**What this project does instead.** It changes what consumes the noisy number.
Rather than feeding it to an optimizer that cannot tolerate randomness, it feeds
it to a **Bayesian sampler (NUTS)**, which is a machine that already expects
randomness. Because the quantum noise is *zero-mean* (it is equally likely to be
too high or too low), the sampler absorbs it as exploration jitter and converts
it into **honest uncertainty in the final prediction**.

**The result.** The circuit fires **exactly once** per estimate. No median loop.
Full quantum speedup preserved. And the model tells you how confident it is.

**The one-sentence version.**
> Instead of fighting quantum noise, we make it part of the statistics — the
> network's uncertainty estimate absorbs exactly the error the hardware injects.

---

# PART 1 — THE PROBLEM: WHY QUANTUM NEURAL NETWORKS FAIL

A neural network layer computes:

```
z = tanh(X · W)
```

`X · W` is a pile of dot products. Dot products are exactly what quantum
computers can do fast. So the idea "run the layer on a quantum computer" is
natural. It fails for three separate reasons.

### Problem 1: Gradient breakdown
Training a network needs derivatives. Derivatives need a differentiable
function. But reading a result out of a quantum computer requires
**measurement**, and measurement **collapses the wave function** — an abrupt,
random, non-differentiable event. Standard backpropagation simply cannot pass
through it.

### Problem 2: Compounding noise
Each layer's output feeds the next. A small random error in layer 1 becomes a
larger error in layer 2, and larger still in layer 3. By the output, the signal
can be buried.

### Problem 3: The qubit memory wall
A real weight matrix might be 500x500 = 250,000 numbers. Today's quantum
computers have on the order of 100 usable qubits. The matrix does not fit.

### The old workaround and its cost
The classical answer to Problem 2 is a **median-evaluation loop**: run the
circuit `k` times (typically 30-50), take the median, and the error shrinks.
This introduces a `log(1/Δ)` runtime factor. If quantum gave you a quadratic
speedup and you spend 30-50x re-running circuits, you have spent the speedup on
error correction. The algorithm is now pointless.

---

# PART 2 — BACKGROUND YOU ACTUALLY NEED

You need four ideas. Nothing more.

### 2.1 Amplitude encoding — how data gets into a quantum computer
A quantum state over `m` qubits is a list of `2^m` numbers (amplitudes) that
must square-sum to 1. So a vector of `D` numbers, normalized to length 1, fits
into

```
m = ceil(log2(D))  qubits
```

**This is the answer to the qubit-scaling question.** For the Boston Housing
dataset with 13 features: `ceil(log2 13) = 4 qubits`. Not 2^13. Not one qubit
per row. **Four.** And it stays four whether you have 10 rows or 10 million —
dataset size affects how many times you run the circuit, not how big it is.

### 2.2 Quantum Phase Estimation (QPE) — the measuring instrument
QPE is the standard quantum subroutine for reading a number out of a quantum
state. Given a phase `ω`, QPE with `n` "precision qubits" returns an estimate of
`ω` snapped to a grid of `2^n` points.

It is **not exact**. It returns a *random* grid point, drawn from a distribution
sharply peaked at the true value (Nielsen & Chuang, 10th anniversary ed.,
pp. 221-224):

```
P(l) = (1/2^(2n)) · sin²(π(2ⁿδ − l)) / sin²(π(δ − l/2ⁿ))
```

**That randomness IS the shot noise.** It is not a simulation artifact — it is
what real hardware does. More precision qubits `n` means a finer grid and less
noise, at the cost of a deeper circuit.

### 2.3 Bayesian Neural Networks — learning a distribution, not a number
A normal network learns one number per weight. A **Bayesian** network learns a
*probability distribution* over each weight.

- Prediction = run the network many times with different weights sampled from
  that distribution, and look at the spread.
- Narrow spread = confident. Wide spread = uncertain.

This matters here because a distribution has *room* to absorb noise. A single
number does not.

### 2.4 NUTS — how you fit a Bayesian network
The No-U-Turn Sampler is an MCMC method. It explores the space of possible
weights by simulating a physical trajectory, proposing new weight sets and
accepting or rejecting them.

**The key property:** MCMC is *built* on randomness. It does not need exact
values; it needs values that are right *on average*. That tolerance is exactly
the property we need.

---

# PART 3 — THREE PROBLEMS, THREE SOLUTIONS

| Problem | Solution | Mechanism |
|---|---|---|
| Gradient breakdown | **Custom JAX JVP bridge** | Don't differentiate *through* the measurement. Compute the derivative analytically and evaluate it with more quantum calls. |
| Compounding noise | **Bayesian framework (NUTS)** | Don't remove the noise. Let the posterior absorb it as uncertainty. |
| Qubit memory wall | **Low-rank factorization** | Never build `W`. Store two thin matrices `U`, `V` with `W = U·V`. |

### 3.1 The JVP bridge, explained properly
The derivative of a dot product is elementary:

```
d⟨u,v⟩ = ⟨v, du⟩ + ⟨u, dv⟩
```

Both terms on the right are **themselves dot products**. So instead of asking
"what is the derivative of this quantum measurement" (unanswerable), we say:
"the derivative is these two other dot products" — and estimate them with two
more single-shot quantum calls.

The gradient is therefore *also* noisy, and *also* unbiased. That is fine,
because NUTS is consuming it.

**Consequence:** this defines a *forward-mode* derivative (JVP) only. There is
no reverse-mode rule. NUTS **must** run with
`forward_mode_differentiation=True`. This is not a tuning knob — reverse mode
raises an exception, and we have a test asserting that it does.

### 3.2 Why zero-mean matters so much
The whole argument rests on the noise being **zero-mean**: on average, the
estimate equals the truth.

- If noise is zero-mean → it is *jitter*. MCMC handles jitter.
- If noise is *biased* → every estimate leans the same way, the posterior
  shifts, and the model learns something wrong.

We did not assume this. We measured it — see Part 10.1.

### 3.3 Low-rank factorization
Instead of a `D_in x D_out` matrix, store:

```
U : D_in x r        V : r x D_out        W = U · V
r = floor(log2(2 · D_H))
```

For `D_H = 5`, `r = 3`.

**An honest caveat:** at small sizes this uses *more* parameters, not fewer.
See Part 10.4. Low-rank is a qubit-memory strategy for large networks, not a
free parameter saving at every scale.

---

# PART 4 — THE ARCHITECTURE, LAYER BY LAYER

```
================================================================================
                     QBNN — LAYERED EXECUTION ARCHITECTURE
================================================================================

L0  PLATFORM        Python 3.11 · JAX/XLA (CPU) · NumPyro · pinned lockfile
      |
      v
L1  CONFIG          RunConfig -> deterministic run_id -> runs/<run_id>/
                    every number traceable to config + seed + git SHA
      |
      v
L2  DATA            fixed index splits · Z-score from TRAIN statistics only
                    (X_train, Y_train, X_test, Y_test, mu_Y, sigma_Y)
      |
      v
L3  QUANTUM SUBSTRATE                        <-- THE NOISE ENTERS HERE
      +----------------------------------------------------------------+
      | phase_estimation(w)  : sample the Nielsen-Chuang distribution   |
      | amplitude_estimation : A -> w = asin(sqrt(A))/pi -> w^ -> A^    |
      | IPE(u,v)             : normalize -> A=(<u,v>+1)/2 -> (2A^-1)... |
      | custom_jvp           : JVP = IPE(v,du) + IPE(u,dv)              |
      | matvec / matmat      : vmap over rows / columns                 |
      +----------------------------------------------------------------+
      INVARIANT: exactly ONE circuit execution per estimate. No median loop.
      |
      v
L4  MODEL           priors U,V ~ N(0,I) · W = U·V · 2 hidden layers
                    z1=tanh(X(x)W1) -> z2=tanh(z1(x)W2) -> z3=z2(x)W3
                    regression: prec_obs~Gamma(3,1), Y~N(z3, 1/sqrt(prec))
                    classifier: Y~Bernoulli(sigmoid(z3))
      |
      v
L5  INFERENCE       NUTS(forward_mode_differentiation=True)
                    diagnostics: n_eff, divergences, wall time
                    checkpoint posterior BEFORE prediction
      |
      v
L6  PREDICTION      vmap over S posterior samples (chunked)
                    denormalize -> mean, std, 95% band
                    3-way uncertainty split: epistemic / aleatoric / SHOT
      |
      v
L7  EVALUATION      RMSE · test log-likelihood · CRPS · coverage@95
                    baseline grid · figures · LaTeX tables · slide frames
================================================================================
```

### The four invariants (violating any of these is a bug)

1. **One shot per estimate.** No repetition or median mitigation anywhere in the
   IPE path. Removing it is the entire contribution.
2. **Forward-mode only.** Any reverse-mode path through the IPE primitive is a bug.
3. **Train-set statistics only.** Normalization constants never see test data.
4. **Every number traces to a `run_id`.** Config + seed + git SHA determine the output.

### What each layer owns

**L0 Platform.** Python 3.11 (JAX ships no wheels for 3.14). JAX gives us three
things we cannot do without: `vmap` (run thousands of quantum estimates in
parallel without Python loops), `jit` (compile to fast machine code), and
`custom_jvp` (define our own derivative rule). NumPyro gives us NUTS on top of JAX.

**L1 Config.** Every knob that can change a number lives in one dataclass. Its
hash becomes the run directory name. This is what makes "which settings produced
this figure?" answerable months later.

**L2 Data.** Loads the paper's fixed train/test index splits so results are
comparable. Z-scores using **training** mean and std only — using test
statistics would leak information and inflate results. Also returns `Y_test`,
which the original code did not, making metrics impossible.

**L3 Quantum substrate.** The heart. Converts a dot product into an amplitude,
the amplitude into a phase, samples the phase noisily, and converts back. Also
holds the `custom_jvp` gradient bridge.

**L4 Model.** The Bayesian network definition. Note the forward pass is factored
into **one shared function** used by both training and prediction — the original
code duplicated this logic, which is how a serious bug hid there for years.

**L5 Inference.** Runs NUTS, captures diagnostics, and checkpoints the posterior
to disk *before* prediction starts, so a crash during prediction never destroys
hours of sampling.

**L6 Prediction.** Runs the network with every posterior weight sample, chunked
so memory stays bounded. Produces mean and uncertainty bands.

**L7 Evaluation.** Turns predictions into defensible numbers and figures.

---

# PART 5 — THE QUANTUM CIRCUIT, GATE BY GATE

Full annotated diagram: `figs/circuit/qbnn_ipe_circuit_annotated.png`
Qiskit implementation: `qbnn/circuit.py`

### Register layout (n=4 precision, D=4 features -> m=2 data qubits)

| Qubits | Register | Purpose |
|---|---|---|
| q0-q3 | precision / counting | holds the estimated phase; measured at the end |
| q4 | ancilla | the "good state" flag; carries the inner product |
| q5-q6 | data | amplitude-encodes û and v̂ |
| c | classical | 4 bits receiving the measurement |

### Stage 1 — Superposition
Hadamard on every precision qubit:
```
|0000> -> (1/4) * sum over y=0..15 of |y>
```
All 16 possible phase values now exist at once.

### Stage 2 — The 𝒜 operator (encode + Hadamard test)
This is the step that puts the inner product into the quantum state.

```
|0>_anc |00>_data
  --H on anc-->            (|0> + |1>)/sqrt(2)  |00>
  --ctrl-prep-->           (|0>|û> + |1>|v̂>)/sqrt(2)
  --H on anc-->            (1/2)[ |0>(|û>+|v̂>) + |1>(|û>-|v̂>) ]
```
Therefore:
```
P(anc = 0) = (1/4)·|| |û> + |v̂> ||²  =  (1 + <û,v̂>) / 2  =  a
```
A final `X` moves that probability onto `|1>`, so "good" = ancilla set.

**The inner product is now an amplitude.**

### Stage 3 — Amplitude estimation (the crucial step)
We could stop and just measure the ancilla repeatedly to estimate `a`. **That
would be the median loop.** Getting precision `ε` that way needs O(1/ε²) shots.

Instead we build the Grover operator:
```
Q = 𝒜 · S₀ · 𝒜† · S_χ
```
- `S_χ` = Z on the ancilla — flips the sign of the good state
- `𝒜†`  = un-prepare
- `S₀`  = reflect about |00...0⟩  (X on all, H, multi-controlled-X, H, X on all)
- `𝒜`   = re-prepare

`Q` rotates the state by `2θ` in the good/bad plane where `a = sin²θ`. Its
eigenvalues are `e^(±2iθ)`, so phase-estimating `Q` estimates `a` itself.

We apply **controlled Q^(2^j)** from precision qubit j:
```
prec0 -> Q¹      prec1 -> Q²      prec2 -> Q⁴      prec3 -> Q⁸
```
Total: `2ⁿ - 1 = 15` applications.

**This is the trade at the heart of the method.** The repetition still exists —
but as *coherent circuit depth inside one execution*, not as repeated
executions. One run of the circuit, one estimate.

### Stage 4 — Inverse QFT
SWAPs reverse the bit order, then Hadamards and controlled phase rotations
`R†_k = e^(−iπ/2^k)` convert the accumulated phase into a binary integer.

### Stage 5 — Measure and decode
```
1. measure precision register  -> integer y
2. omega = y / 2^n                          (estimated phase)
3. a_hat = sin²(π·omega)                    (estimated amplitude)
4. <û,v̂> = 2·a_hat − 1                      (back to [-1,1])
5. <u,v>  = (2·a_hat − 1)·||u||·||v||       (undo normalization)
```

### Circuit cost
| n | depth | qubits |
|---:|---:|---:|
| 3 | 10 | 6 |
| 4 | 18 | 7 |
| 5 | 34 | 8 |
| 6 | 66 | 9 |

Depth grows as `2ⁿ`. That is the honest price of precision.

---

# PART 6 — ONE DOT PRODUCT, END TO END, WITH REAL NUMBERS

Take `u = [0.7, −0.2, 0.5, 0.1]`, `v = [0.3, 0.9, −0.4, 0.2]`.

**Step 1 — norms.**
`||u|| = 0.8888`, `||v|| = 1.0488`

**Step 2 — normalize.**
`û = [0.7876, −0.2250, 0.5625, 0.1125]`
`v̂ = [0.2860, 0.8581, −0.3814, 0.1907]`

**Step 3 — exact normalized inner product.**
`<û,v̂> = −0.1609`

**Step 4 — map to amplitude.**
`a = (−0.1609 + 1)/2 = 0.4195`     ← now in [0,1], encodable as an amplitude

**Step 5 — map to phase.**
`ω = arcsin(sqrt(0.4195))/π = 0.2243`

**Step 6 — quantum phase estimation (n=5).**
Grid spacing = 1/32 = 0.03125. The true `ω = 0.2243` falls **between** grid
points `y=7` (0.21875) and `y=8` (0.25000). QPE returns one of them *randomly*,
most often the nearer one.

**Step 7 — decode, for each possible outcome.**

| outcome | ω̂ | â = sin²(πω̂) | ⟨û,v̂⟩ = 2â−1 | ⟨u,v⟩ = (2â−1)‖u‖‖v‖ |
|---|---|---|---|---|
| `y = 7` | 0.21875 | 0.4025 | −0.1951 | **−0.1819** |
| `y = 8` | 0.25000 | 0.5000 | 0.0000 | **0.0000** |

Exact answer: `⟨u,v⟩ = −0.1500`.

**Look at what just happened.** One outcome gives −0.18 (error 0.03); the other
gives exactly 0.00 (error 0.15 — it loses the sign entirely). *That* is shot
noise, and it is why a point-estimate network trained by gradient descent dies
here: sometimes the layer output is simply wrong.

The Bayesian answer is not to fix that number. It is to run the circuit once,
accept the number, and let the sampler see many such draws across many
iterations — because they **average to the truth**. The error becomes posterior
width instead of a wrong weight update.

**Step 8 — the network uses this directly.** No repetition, no median. The
noisy number goes straight into `tanh(...)` and onward.

**Step 8 — the network uses this directly.** No repetition, no median. The
noisy number goes straight into `tanh(...)` and onward.

---

# PART 7 — THE TRAINING LOOP

```
   NUTS proposes weights U, V
            |
            v
   W = U · V   (low rank; W is never stored full-size)
            |
            v
   FORWARD PASS
     z1 = tanh(X  (x) W1)      each (x) = N x D_H single-shot IPE calls
     z2 = tanh(z1 (x) W2)
     z3 =      z2 (x) W3
            |
            v
   LIKELIHOOD   p(Y | z3, sigma)   -> log density
            |
            v
   GRADIENT  needed by NUTS
     custom JVP: d<u,v> = <v,du> + <u,dv>
     -> 2 MORE single-shot quantum calls per estimate
            |
            v
   NUTS accepts or rejects, proposes again  ---> loop
            |
            v
   after S accepted samples: POSTERIOR {U,V}_1..S
            |
            v
   PREDICT: run test data through all S weight sets
            -> mean prediction + 95% credible band
```

### The cost, honestly
One forward pass = `N × D_out` circuit executions **per layer**.

For Boston (`N = 455`, `D_H = 5`):
- layer 1: 455 × 5 = 2,275 IPE calls
- layer 2: 455 × 5 = 2,275
- layer 3: 455 × 1 = 455
- **≈ 5,000 quantum estimates per forward pass**

Each gradient costs ~3x that (the JVP fires two extra calls per estimate). NUTS
uses up to `2^tree_depth` leapfrog steps per iteration. Multiply by hundreds of
iterations.

**Measured on this machine: ~23 seconds per NUTS iteration** for the full
quantum loop at `D_H=5, n=8` on 40 synthetic rows. This is the binding
constraint on the whole project — see Part 12.

---

# PART 8 — THE CODEBASE

```
Quantum_BNN/
├── qbnn/                      the importable package
│   ├── config.py              paths, RunConfig, run_id, PRNG split tree
│   ├── data.py                UCI loaders, fixed splits, normalization
│   ├── quantum_computer.py    QPE, amplitude estimation, IPE, custom JVP
│   ├── circuit.py             GATE-LEVEL circuit (Qiskit) + validation
│   ├── model.py               low-rank priors, shared forward pass
│   ├── inference.py           NUTS driver, diagnostics, checkpointing
│   ├── predict.py             chunked vmap prediction, uncertainty split
│   ├── metrics.py             RMSE, test LL, CRPS, coverage
│   ├── plots.py               figure builders
│   ├── slides.py              beamer frame generator
│   └── runner.py              end-to-end orchestration
├── experiments/
│   ├── run_qbnn.py            single experiment CLI
│   ├── run_ipe_noise.py       noise vs precision-qubits study
│   ├── run_circuit.py         build/draw/validate the real circuit
│   ├── draw_circuit_diagram.py  the annotated circuit figure
│   ├── sweep.py               baseline grid + ablations
│   └── report.py              aggregate everything into tables/figures
├── tests/                     37 tests (substrate + pipeline)
├── runs/<run_id>/             per-run artifacts (gitignored)
├── results/                   CSV, LaTeX tables, slide frames
├── figs/                      generated figures
├── docs/                      this guide + 01-11
└── scripts/                   ORIGINAL paper code, kept read-only
```

### The functions that matter most

**`quantum_computer.py :: _phase_estimation`** — builds the Nielsen-Chuang
probability vector and draws one sample. *This single random draw is the
project's entire noise model.*

**`quantum_computer.py :: quantum_inner_product_estimation_func_jvp`** — the
gradient bridge. Three lines of real logic, and the reason training works.

**`model.py :: forward_pass`** — shared by inference AND prediction, so the two
can never drift apart.

**`model.py :: weight_site_names`** — returns `w1_U, w1_V, ...` for low rank vs
`w1, w2, w3` for full rank. Trivial-looking, and the fix for the bug that made
the headline configuration unrunnable.

---

# PART 9 — HOW TO RUN IT

### Setup
```bash
py -3.11 -m venv qbnn_env
./qbnn_env/Scripts/python.exe -m pip install -r requirements.txt
```

### Verify the science before trusting any result
```bash
./qbnn_env/Scripts/python.exe -m pytest tests/ -q
./qbnn_env/Scripts/python.exe experiments/run_ipe_noise.py
./qbnn_env/Scripts/python.exe experiments/run_circuit.py
```

### Run experiments, cheapest first
```bash
# fully classical -- pipeline sanity, seconds
./qbnn_env/Scripts/python.exe experiments/run_qbnn.py --dataset synthetic_reg -ci -cp --num_hidden 5

# classical training + quantum prediction -- best value for money
./qbnn_env/Scripts/python.exe experiments/run_qbnn.py --dataset synthetic_reg -ci --num_hidden 5 -n 8

# real dataset
./qbnn_env/Scripts/python.exe experiments/run_qbnn.py --dataset boston -ci --num_hidden 5 -n 8

# full quantum loop -- the proposed system, HOURS
./qbnn_env/Scripts/python.exe experiments/run_qbnn.py --dataset synthetic_reg --num_hidden 5 -n 8
```

### Collect results
```bash
./qbnn_env/Scripts/python.exe experiments/report.py
```

### Key flags
| Flag | Meaning |
|---|---|
| `-ci` | classical inference (exact matmul during training) |
| `-cp` | classical prediction |
| `-fr` | full-rank weights (default is low-rank) |
| `-n` | precision qubits (more = less noise, deeper circuit) |
| `--max_train` | subsample training rows (cost lever) |
| `--max_tree_depth` | cap NUTS leapfrog doublings (biggest cost lever) |
| `--bias` | add bias terms (extension; the paper has none) |

---

# PART 10 — WHAT WE MEASURED

> All results are at **smoke-ladder scale**: `D_H=5`, low rank, 50-200 posterior
> samples, single split. Sufficient to demonstrate mechanism; **not** at the
> paper's publication scale. Do not compare directly to published leaderboards.

### 10.1 IPE noise is zero-mean at every precision — the central claim
32 random vector pairs, 960 single-shot calls per setting, errors normalized by ‖u‖‖v‖:

| n | error std | bias | 2×SEM | zero-mean? |
|---:|---:|---:|---:|:--|
| 4 | 0.27624 | +0.01026 | 0.01784 | **yes** |
| 5 | 0.17910 | +0.00277 | 0.01156 | **yes** |
| 6 | 0.10774 | −0.00056 | 0.00696 | **yes** |
| 7 | 0.10625 | +0.00384 | 0.00686 | **yes** |
| 8 | 0.09721 | +0.00279 | 0.00628 | **yes** |
| 9 | 0.03532 | −0.00175 | 0.00228 | **yes** |
| 10 | 0.02072 | +0.00064 | 0.00134 | **yes** |
| 11 | 0.00968 | −0.00050 | 0.00062 | **yes** |

Bias is statistically indistinguishable from zero at all eight precisions.
Noise falls **28.5x** from n=4 to n=11.

### 10.2 The simulator matches a real gate-level circuit
Dimension-4 vectors, 4000 shots, target amplitude a = 0.85000:

| n | E[a] circuit | E[a] simulator | TV distance | depth |
|---:|---:|---:|---:|---:|
| 3 | 0.8534 | 0.8535 | 0.0005 | 10 |
| 4 | 0.8530 | 0.8531 | 0.0015 | 18 |
| 5 | 0.8528 | 0.8528 | 0.0030 | 34 |
| 6 | 0.8527 | 0.8520 | 0.0055 | 66 |

**Worst TV distance 0.0055.** The fast simulator is a faithful stand-in for the
real circuit, so everything built on it stands on validated ground.

### 10.3 Noise becomes uncertainty, not error
Synthetic regression, D_H=5, low rank, n=8:

| Configuration | RMSE | Test LL | Coverage@95 | Epistemic σ | Width |
|---|---:|---:|---:|---:|---:|
| classical train + classical predict | 0.0525 | 1.500 | 0.98 | 0.021 | 0.243 |
| classical train + **quantum** predict | 0.0544 | 1.430 | 1.00 | 0.067 | 0.349 |

Quantum measurement moves RMSE by **3.6%** while **tripling** the epistemic
spread. The noise went into uncertainty, not into error. *That is the thesis.*

Boston, classical train + quantum predict: **RMSE 4.134**, coverage 1.00,
interval width 37.2 — accurate, but far too conservative.

### 10.4 Honest negative finding: low rank does not always compress
At `D_H=5, D_X=3` the factorization uses **1.6x MORE** parameters than dense
(72 vs 45). Compression arrives only once `D_H` is large enough for the `D_H²`
term to dominate. Logged per run as `diag_compression_ratio`.

### 10.5 Honest negative finding: the classifier cannot place a boundary
ROC-AUC **0.994** but accuracy **0.633** — near-perfect ranking, wrong threshold.

Cause: **the paper's model has no bias terms**, so it cannot shift its output to
match a 75%-positive base rate.

| Model | Accuracy | ROC-AUC | Brier | NLL |
|---|---:|---:|---:|---:|
| no bias (as published) | 0.633 | 0.994 | 0.191 | 0.546 |
| **with bias (`--bias`)** | **0.900** | 0.993 | **0.059** | **0.216** |

Regression is largely immune (z-scoring centers the target); classification is not.

### 10.6 A hypothesis we tested and REFUTED
Low rank has a continuous symmetry (`U→UA, V→A⁻¹V` leaves `W` unchanged), so it
was natural to blame it for poor MCMC mixing. **The data says no.**

Boston, fully classical, tree depth capped at 8:

| Parameterization | RMSE | n_eff (min) | Coverage@95 | Width | Time |
|---|---:|---:|---:|---:|---:|
| low rank | **2.223** | 3.31 | 1.00 | 13.02 | 346s |
| full rank | 2.889 | 3.58 | **0.92** | 10.70 | 233s |

Full rank mixes just as badly. Poor mixing is a property of BNN posteriors
generally (hidden-unit permutation and tanh sign symmetries), not something the
factorization introduces.

What the comparison *does* show: low rank is **more accurate** on Boston
(2.22 vs 2.89) but **worse calibrated** (coverage 1.00 vs 0.92).

---

# PART 11 — DEFECTS FOUND IN THE REFERENCE IMPLEMENTATION

The physics core of the original code was correct. The engineering shell was not.
Three of these independently prevented the headline low-rank quantum path from
ever completing end to end.

| ID | Defect | Consequence |
|---|---|---|
| **B4** | `predict()` hardcoded weight names `w1/w2/w3`; a low-rank posterior contains `w1_U`, `w1_V`, … | `KeyError` on every low-rank prediction — **the headline configuration could not run** |
| **B12** | The `custom_jvp` bridge put the PRNG key in `nondiff_argnums`, marking an unhashable array as *static* | Modern JAX aborts the instant NUTS takes a derivative — **full quantum inference was impossible** |
| **B13** | Timing measured JAX's **asynchronous dispatch**, not compute | Reported 47s for work taking 235s — every cost estimate was ~5x optimistic |
| **B11** | On-grid phase gives 0/0 → NaN in the QPE probability vector | Returned correct answers *by accident* (`random.choice` lands on index 0 under a NaN CDF). Latent fragility, not active corruption. |

Plus infrastructure gaps: hardcoded absolute paths in 10 files, a missing output
directory that would crash at the *end* of a multi-hour run, no metrics module,
no requirements file, no run manifest, and no classifier driver.

---

# PART 12 — LIMITATIONS AND WHAT IS *NOT* ESTABLISHED

State these plainly; do not let a claim outrun the evidence.

1. **No multi-split or multi-dataset statistics.** All results are single-split.
   Error bars across the paper's 20 splits were not affordable.
2. **No measured median-loop speedup.** The k=30 comparison baseline is
   specified but has not been run. The speedup is an argument from
   construction, not a measurement.
3. **No r-hat convergence statistics.** Single-chain runs cannot produce
   Gelman-Rubin r-hat. We record divergences and n_eff instead — and n_eff of
   ~3 from 200 draws means the effective posterior sample is *tiny*.
4. **Uncertainty is over-conservative on real data.** Boston coverage hit 1.00
   against a 0.95 nominal, with an interval width of 37.2.
5. **Classifier evaluated on synthetic data only.**
6. **No GPU benchmark.** CPU-first was a deliberate decision; the benchmark that
   would justify CUDA has not been run.
7. **Simulation cost, not method cost.** The ~23s/iteration figure is the cost of
   *simulating* quantum hardware classically. On real hardware an IPE call is one
   circuit execution. Do not present the slowness as a property of the method.
8. **The full-quantum run at proper sample size was still running** when this
   document was written; the current full-quantum row comes from a 5-sample
   probe and is not statistically meaningful.

---

# PART 13 — DEFENSE Q&A

**Q: With 1,000 data samples, don't you need 2^1000 qubits?**
No. Quantum circuits process one feature vector at a time. Qubit count depends
on the **feature dimension** `D`, as `ceil(log2 D)`. Boston has 13 features →
**4 qubits**. Ten rows or ten million, still 4. Dataset size affects how many
times you *run* the circuit, not how big it is.

**Q: What is IPE and how does it estimate the inner product?**
Inner Product Estimation. Normalize both vectors, amplitude-encode them, use a
Hadamard test to map `<û,v̂>` onto an amplitude `a = (1+<û,v̂>)/2`, use amplitude
estimation (QPE on the Grover operator) to read `a` out with `n` precision
qubits, then invert: `<u,v> = (2â−1)·‖u‖·‖v‖`.

**Q: How is this the same as normal matrix multiplication?**
A classical layer computes `Z_ij = Σ_k x_ik · W_kj = <x_i, W_:,j>`. We compute
the identical quantity, but call a quantum circuit instead of a CPU multiply.
Same mathematics, different instrument — one exact, one probabilistic.

**Q: Why Bayesian instead of a standard QNN?**
A standard QNN trained with SGD/Adam dies under shot noise: the gradients are
random, and the optimizer cannot tell signal from noise. A BNN learns a
*distribution*, and NUTS treats zero-mean noise as exploration jitter. We
**measured** that the noise is zero-mean at eight precisions — that is what
makes the argument work rather than merely sound plausible.

**Q: Where exactly is the novelty?**
The median-evaluation loop is gone. Prior work runs each circuit 30-50 times and
takes the median, spending the quantum speedup on error mitigation. We fire each
circuit **once** and let the posterior absorb the error. The circuit diagram
shows how: amplitude estimation converts repetition into coherent depth inside a
single execution.

**Q: Why forward-mode differentiation?**
The IPE primitive defines a JVP (forward) and no VJP (reverse), because you
cannot backpropagate through a wave-function collapse. Reverse-mode raises an
exception — we have a test asserting exactly that. Hence
`NUTS(forward_mode_differentiation=True)` is mandatory.

**Q: How do you know your simulator is right?**
Four ways. (1) The QPE sampler matches the Nielsen-Chuang distribution to TV
distance < 0.02. (2) The error is zero-mean at all eight precisions. (3) The JVP
is unbiased against the analytic derivative. (4) We built the **actual gate-level
circuit in Qiskit** and it reproduces the simulator's output distribution to a
worst-case TV distance of 0.0055.

**Q: What is the weakest part of the work?**
Two things, stated plainly. Effective sample size is ~3 out of 200 draws, so the
posterior is poorly explored and uncertainty numbers should be read as
indicative. And the whole evaluation is single-split at small scale, because
simulating quantum hardware classically is expensive. Neither is a flaw in the
method; both limit how strongly we can claim results.

---

## Where to go next

| Document | Contents |
|---|---|
| `docs/10_execution_architecture_and_phase_plan.md` | The 9-phase engineering plan with exit criteria |
| `docs/11_results_and_analysis.md` | Detailed results, negative findings, defect analysis |
| `docs/01`–`09` | Original theory and derivation notes |
| `README.md` | Setup and command reference |
| `figs/circuit/qbnn_ipe_circuit_annotated.png` | The full annotated circuit |
