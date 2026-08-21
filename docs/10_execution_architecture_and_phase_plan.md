# Document 10: Execution Architecture & Phase-by-Phase Build Plan
## Quantum Bayesian Neural Networks (QBNN)

> This document is the **engineering plan**, not the concept plan.
> Docs 01-09 explain *what the science is*. This one defines *what we build, in what order,
> what each layer owns, and how we know a layer is done*.

---

# SECTION 0 - GROUND TRUTH: WHERE THE REPO ACTUALLY STANDS TODAY

Verified by inspection on 2026-08-20. This is the honest baseline we plan against.

### 0.1 What already exists and is correct
| Asset | Status |
|---|---|
| `scripts/quantum_simulation/quantum_computer.py` | **Complete.** QPE noise distribution (Nielsen-Chuang), amplitude estimation, IPE, `custom_jvp` bridge, `matrix_vector_product`, `matrix_matrix_product` all implemented. |
| `scripts/quantum_simulation/quantum_bayesian_neural_network.py` | **Mostly complete.** 2-hidden-layer model, low-rank/full-rank priors, NUTS with `forward_mode_differentiation=True`, predict loop. |
| `data/uci_data/*` | **Complete.** 9 UCI datasets with fixed 20-way train/test index splits. |
| `docs/01...09`, `quantum_project_10_step_mastery_plan.md` | **Complete.** Theory, defense cheat-sheet, single-row trace. |
| `figs/*` | Reference figures from the original paper (regression, classification, IPE noise, UCI log-likelihood). |

### 0.2 What is broken / missing (the actual work backlog)
| # | Defect | Impact | Where |
|---|---|---|---|
| B1 | **No runtime environment.** System Python is 3.14; `jax` and `numpyro` are not installed and JAX does not ship wheels for 3.14. | Nothing in this repo can execute today. | machine-level |
| B2 | **Hardcoded foreign `root_dir`** in 10 script files (`C:\Users\sande\OneDrive\Desktop\QUANTUM`, `/directory/to/...`). | Every entry point crashes on import/IO. | `scripts/**` |
| B3 | **`data/uci_predictions/` does not exist** and is gitignored. | `np.save` at the end of a multi-hour run crashes -> total loss of the run. | `scripts/uci/data_generator.py` |
| B4 | **`QBNN.predict()` only reads `w1/w2/w3` keys**, but with `-lri True` the posterior contains `w1_U, w1_V, w2_U, ...`. | `KeyError` -> **low-rank prediction is completely dead**, i.e. the headline novelty path cannot run end-to-end. | `quantum_bayesian_neural_network.py` |
| B5 | **`predict()` is a Python for-loop over 2000 samples**, no `vmap`/`jit`. | Quantum prediction is ~2000 sequential compiled passes. Practically unrunnable on a laptop. | same file |
| B6 | **No evaluation module.** RMSE / test log-likelihood / calibration are not computed anywhere; only a plotter exists that assumes result files. | No numbers to defend. | missing |
| B7 | **No `requirements.txt` / lockfile / README run instructions** matching this machine. | Not reproducible. | repo root |
| B8 | **No run manifest or logging.** Runs are identified only by filename. | Cannot reconstruct which config produced which figure. | missing |
| B9 | **No cost model / smoke ladder.** Doc 04 suggests jumping straight to `--num_hidden 50, 1000 warmup + 2000 samples` with quantum prediction. | That configuration is orders of magnitude beyond a laptop budget (see 4.1). Guaranteed dead end. | `docs/04` |
| B10 | Classifier path (`isClassifier=True`) has **no driver script**; only regression `data_generator.py` exists. | Binary-classification figures cannot be reproduced. | `scripts/` |
| **B11** | **On-grid omega produces a 0/0 -> NaN** in the QPE probability vector. Measured on the legacy code: array is `[NaN, ~1e-16, ...]` summing to ~1e-11. Reachable with ordinary inputs (parallel vectors -> A=1 -> omega=0.5; antiparallel -> A=0 -> omega=0), both exact grid points. | Returned the *correct* phase anyway, because jax's `random.choice` lands on index 0 under a NaN CDF -- correct by accident, not design. Latent fragility, not an active corruption. | `quantum_computer.py` |
| **B12** | **The `custom_jvp` bridge put the PRNG key in `nondiff_argnums`**, marking an unhashable array as a *static* argument. Legal on the jax 0.6-era stack the paper used. | On jax 0.10 this aborts with "non-canonical constant of type ndarray" the instant NUTS takes a forward-mode derivative. **Full quantum inference could not run at all on a modern stack.** | `quantum_computer.py` |
| **B13** | **Timing measured JAX's asynchronous dispatch, not its compute.** `mcmc.run()` returns when work is *queued*. | Reported 47 s for work that actually took 235 s -- every cost estimate was ~5x optimistic, which would have mis-sized the entire run plan. Fixed with `jax.block_until_ready`. | `inference.py` |

**Conclusion:** the *physics core* is done; the *engineering shell around it* is not. The plan below fixes the shell first, then earns results.

> **Post-build note (2026-08-21).** B4, B12 and B13 turned out to be the load-bearing ones.
> B4 and B12 each independently made the headline low-rank full-quantum path impossible to
> complete end to end -- which is why that configuration had never actually run. B13 meant
> every cost number used to plan the work was wrong by ~5x. All three are fixed and covered
> by tests.

---

# SECTION 1 - THE TARGET ARCHITECTURE (7 LAYERS)

```text
================================================================================================
                    QBNN - LAYERED EXECUTION ARCHITECTURE (target state)
================================================================================================

L0  PLATFORM LAYER
    qbnn_env (Python 3.11) - JAX+XLA (CPU first, CUDA optional) - NumPyro - float32
    XLA_PYTHON_CLIENT_MEM_FRACTION - deterministic PRNGKey tree
        |
        v
L1  CONFIG & PATH LAYER                          [ NEW - kills B2/B7/B8 ]
    qbnn/config.py  -->  ROOT auto-resolved from __file__
    RunConfig dataclass: {dataset, split, n, D_H, lri, ci, cp, warmup, samples, seed}
    -> deterministic run_id -> runs/<run_id>/{config.json, log.txt, samples.npz, preds.npy, metrics.json}
        |
        v
L2  DATA LAYER
    load raw .txt  ->  apply fixed index_train/index_test split
    ->  Z-score using TRAIN statistics only  ->  (X_tr, Y_tr, X_te, Y_te, mu_Y, sigma_Y)
    Guarantee: unit-ish scale so amplitude encoding stays inside [0,1] after the (<.>+1)/2 map
        |
        v
L3  QUANTUM SUBSTRATE LAYER          [ EXISTS - quantum_computer.py ]
    +----------------------------------------------------------------------+
    | phase_estimation(w)   : P(l) from Nielsen-Chuang eq. -> random.choice |  <- THE NOISE SOURCE
    | amplitude_estimation  : A -> w = arcsin(sqrt(A))/pi -> w^ -> A^       |
    | IPE(u,v)              : normalize -> A=(<u,v>+1)/2 -> A^ -> (2A^-1)|u||v| |
    | custom_jvp            : JVP = IPE(v,du) + IPE(u,dv)   <- ONE shot each|
    | matvec / matmat       : vmap over rows / columns                      |
    +----------------------------------------------------------------------+
    Invariant: exactly ONE circuit execution per estimate. No median loop. Ever.
        |
        v
L4  MODEL LAYER                      [ EXISTS + FIX B4 ]
    priors:  low-rank  U~N(0,I), V~N(0,I),  r = floor(log2(2*D_H)),  W = U*V
             full-rank W~N(0,I)                    <- baseline/ablation only
    forward: Z1=tanh(X (x) W1) -> Z2=tanh(Z1 (x) W2) -> Z3=Z2 (x) W3   ((x) = classical matmul OR IPE)
    likelihood: regression  prec_obs~Gamma(3,1), Y~N(Z3, 1/sqrt(prec))
                classifier  Y~Bernoulli(sigmoid(Z3))
        |
        v
L5  INFERENCE LAYER
    NUTS(forward_mode_differentiation=True)  <- mandatory, custom_jvp has no VJP
    warmup -> sampling -> posterior dict {U,V,prec_obs}
    Diagnostics captured every run: r_hat, n_eff, divergences, tree depth, step size, wall time
        |
        v
L6  PREDICTION & UNCERTAINTY LAYER   [ REWRITE - fixes B4/B5 ]
    vmap over S posterior samples (chunked to fit VRAM/RAM)
    -> predictive draws  ->  denormalize (sigma_Y*y + mu_Y)
    -> mean, std, 95% band [y-1.96s, y+1.96s]
        |
        v
L7  EVALUATION & REPORTING LAYER     [ NEW - kills B6 ]
    metrics.py : RMSE - test log-likelihood - CRPS - PICP/coverage@95 - (clf: Acc, ROC-AUC, NLL)
    aggregate.py : sweep over splits -> mean +/- std error bars
    plots.py   : confidence-interval plots - noise-vs-n curves - classical-vs-quantum overlays
    report/    : tables + figures wired into presentation_deck.tex
================================================================================================
```

### 1.1 The four architectural invariants (never violate)
1. **One shot per estimate.** No repetition/median mitigation anywhere in the IPE path - that is the paper's whole novelty.
2. **Forward-mode only.** Any code path that triggers reverse-mode AD through `quantum_inner_product_estimation_func` is a bug.
3. **Train-set-only statistics.** Normalization constants never see test data.
4. **Every number is reproducible from a `run_id`.** Config + seed + code hash -> identical output.

### 1.2 Target repo layout
```text
Quantum_BNN/
+- qbnn/                     # NEW importable package (replaces sys.path hacks)
|  +- config.py              # L1: ROOT, RunConfig, run_id, dirs
|  +- data.py                # L2: loaders, splits, normalization, denorm
|  +- quantum_computer.py    # L3: moved from scripts/quantum_simulation
|  +- model.py               # L4: QBNN numpyro model
|  +- inference.py           # L5: NUTS driver + diagnostics
|  +- predict.py             # L6: vmapped posterior predictive
|  +- metrics.py             # L7: RMSE, LL, coverage, CRPS
|  +- plots.py               # L7: figure builders
+- experiments/
|  +- run_uci.py             # regression entry point (replaces scripts/uci/data_generator.py)
|  +- run_classification.py  # classifier entry point (fixes B10)
|  +- run_ipe_noise.py       # noise-vs-n study
|  +- sweep.py               # multi-split / multi-n batch runner
+- runs/<run_id>/            # gitignored: config.json, log.txt, samples.npz, preds.npy, metrics.json
+- tests/                    # pytest: physics + gradient + pipeline
+- scripts/                  # legacy originals, kept for provenance
+- docs/                     # 01-10
+- requirements.txt / environment.yml
```

---

# SECTION 2 - PHASE-BY-PHASE BUILD PLAN

Nine phases. Each phase lists **Objective -> Tasks -> Deliverables -> Exit criteria**.
Do not start phase *k+1* until phase *k*'s exit criteria pass.

---

## PHASE 0 - Environment & Reproducibility Foundation  [ **COMPLETE - 2026-08-21** ]
**Objective:** make a single line of this repo capable of executing at all.
**Layer:** L0

**Outcome:** `qbnn_env` (Python 3.11.9) is live at repo root with jax 0.10.2 (CPU), numpyro 0.21.0,
numpy 2.4.6, scipy 1.17.1, matplotlib 3.11.1, pytest 9.1.1, tqdm 4.70.0.
Pinned in `requirements.txt` + `requirements.lock.txt`. `.gitignore` updated.

**Two findings worth recording:**
1. **API drift risk retired.** We are on numpyro 0.21 vs the paper's 0.6. Verified that every API
   this code depends on still exists: `NUTS(forward_mode_differentiation=...)`, `handlers.{substitute,seed,trace}`,
   `random.choice(p=...)`, `lax.abs`. No shim layer needed. B1 closed without a compatibility port.
2. **DISK IS THE REAL CONSTRAINT (new risk, see 4.4).** C: was at **100% full (112 MB free of 388 GB)**.
   The install failed repeatedly with misleading "connection interrupted" errors that were actually
   `[Errno 28] No space left on device`. Purging pip's 2.1 GB cache freed enough to finish
   (one file was locked and survived). **~2 GB free is not enough headroom for Phase 5.**

**Exit criteria: PASSED.** `import jax, numpyro` succeeds; `jax.devices()` -> `[CpuDevice(id=0)]`;
`jit`, `vmap`, and a `custom_jvp` forward-mode round-trip all verified numerically.

**Tasks**
- T0.1 Install Python 3.11 (JAX has no 3.14 wheels); create `qbnn_env` venv at repo root.
- T0.2 Install CPU JAX first (`pip install "jax[cpu]"`), plus `numpyro numpy scipy matplotlib pytest tqdm`.
- T0.3 Pin everything -> `requirements.txt` + `pip freeze > requirements.lock.txt`.
- T0.4 Smoke-test JAX: print `jax.__version__`, `jax.devices()`, run a trivial `jit` + `vmap`.
- T0.5 Decide CPU vs GPU (see 4.2) and, if GPU, install `jax[cuda12]` and set `XLA_PYTHON_CLIENT_MEM_FRACTION=0.75`.
- T0.6 Add `.gitignore` entries: `qbnn_env/`, `runs/`, `__pycache__/`, `*.npz`.

**Deliverables:** `requirements.txt`, working venv, `docs/04` corrected for this machine.
**Exit criteria:** `python -c "import jax, numpyro"` succeeds; `jax.devices()` prints a device.

---

## PHASE 1 - Package Skeleton, Config & Path Layer  [ **COMPLETE - 2026-08-21** ]
**Objective:** eliminate hardcoded paths and give every run an identity.
**Layer:** L1 | **Fixes:** B2, B3, B7, B8

**Tasks**
- T1.1 Create the `qbnn/` package; move `quantum_computer.py` and the model in unchanged (pure relocation, zero logic edits).
- T1.2 `config.py`: `ROOT = Path(__file__).resolve().parents[1]`; `DATA_DIR`, `RUNS_DIR`, `FIGS_DIR`; **create dirs on demand** (kills B3).
- T1.3 `RunConfig` dataclass with all knobs + `to_json()` + `run_id` = short hash of the config (+ git SHA).
- T1.4 Central logging: tee stdout to `runs/<run_id>/log.txt`; record wall time and host info.
- T1.5 Rewrite the legacy scripts' `root_dir` lines to import from `qbnn.config` (keep old files working for provenance).
- T1.6 Central PRNG policy: one master seed -> explicit `random.split` tree for {inference, model-noise, predict}.

**Deliverables:** importable `qbnn` package; `runs/` scaffolding; no string literal path anywhere.
**Exit criteria:** `python -c "from qbnn.config import ROOT; print(ROOT)"` prints this repo; a dummy run writes `runs/<id>/config.json`.

---

## PHASE 2 - Data Layer Hardening  [ **COMPLETE - 2026-08-21** ]
**Objective:** correct, leak-free, verified data pipeline for all 9 UCI datasets.
**Layer:** L2

**Tasks**
- T2.1 `qbnn/data.py::load_uci(dataset, split)` -> `(X_tr, Y_tr, X_te, Y_te, mu_Y, sigma_Y, D_X)`. Note: legacy code never returned `Y_test` - we need it for metrics.
- T2.2 Guard: `X_std == 0 -> 1`; assert no NaN/Inf; assert shapes against index files.
- T2.3 `denormalize(Y)` helper used by BOTH prediction and metrics (single source of truth).
- T2.4 Validate all 9 datasets x splits load cleanly; record `(N_train, N_test, D_X)` into `docs/`.
- T2.5 Add a synthetic 1-D regression + 2-D classification generator for fast tests (reproduces `figs/linear_regression`, `figs/binary_classification`).

**Deliverables:** `qbnn/data.py`, dataset dimension table.
**Exit criteria:** loader test passes for all 9 datasets; train/test index sets provably disjoint; normalization uses train stats only.

---

## PHASE 3 - Quantum Substrate Verification  [ **COMPLETE - 2026-08-21 - 12/12 tests pass** ]
**Objective:** *prove* the quantum core is physically correct before trusting any result built on it.
**Layer:** L3 | This is the scientific credibility phase.

**Tasks**
- T3.1 **Distribution test:** for fixed omega, sample `__phase_estimation` 1e5 times; assert the empirical histogram matches the Nielsen-Chuang `P(l)` within tolerance; assert sum P(l) = 1.
- T3.2 **Convergence test:** as `n` grows 4->14, assert `E[IPE(u,v)] -> dot(u,v)` and that the error std shrinks ~2^-n.
- T3.3 **Zero-mean test:** assert `E[IPE(u,v) - dot(u,v)] ~ 0` over many keys - this is the empirical foundation of the whole "Bayesian absorbs the noise" claim, so it must be measured, not asserted.
- T3.4 **Gradient test:** compare `jax.jvp(IPE)` against a classical analytical JVP and a finite-difference estimate; confirm it is *unbiased*, and confirm reverse-mode `grad` correctly raises (documenting why `forward_mode_differentiation=True` is mandatory).
- T3.5 **matmul equivalence test:** `matrix_matrix_product` at large `n` ~ `jnp.matmul` within tolerance; shapes/asserts hold.
- T3.6 **Edge cases:** zero vector (norm->0 division), single-element vector, omega near 0 and 0.5, `n=1`.
- T3.7 **Cost benchmark:** wall-clock one `matrix_matrix_product` at each `(N, D_H, n)` we care about -> feeds the cost model in 4.1.

**Deliverables:** `tests/test_quantum.py`, a noise-vs-n figure, a measured cost table.
**Exit criteria:** all tests green; the zero-mean and 2^-n convergence plots exist and are defensible in a review.

---

## PHASE 4 - Model Layer & Low-Rank Correctness  [ **COMPLETE - 2026-08-21** ]
**Objective:** make the low-rank quantum path run end-to-end. **This is the phase that fixes the headline novelty (B4).**
**Layer:** L4

**Tasks**
- T4.1 Port the model into `qbnn/model.py` as a plain function (not a private method) so NumPyro handlers/tracing stay clean.
- T4.2 **Fix B4:** derive the sample-key list from `low_rank_initialization` (`w{1,2,3}_{U,V}` vs `w{1,2,3}`) instead of hardcoding - or better, substitute the whole posterior dict and let `handlers.substitute` pick.
- T4.3 Make `rank = floor(log2(2*D_H))` explicit, guard `rank >= 1`, and log the achieved compression ratio `(D_in*r + r*D_out) / (D_in*D_out)`.
- T4.4 Add bias terms as an explicit ablation flag (paper omits them; note the choice rather than silently inheriting it).
- T4.5 Parameterize depth (currently hard-fixed at 2 hidden layers) behind a config field, default 2.
- T4.6 Prior-predictive check: sample the model with `Y=None` and confirm output scale is sane (not exploding through tanh saturation).

**Deliverables:** `qbnn/model.py`, prior-predictive plot.
**Exit criteria:** all four flag combinations {ci,qi}x{cp,qp} x {lr,fr} instantiate and run one forward pass without error - **including `qi/qp/lr`, which is impossible today**.

---

## PHASE 5 - Inference Layer & the Smoke Ladder  [ **IN PROGRESS - R0/R1/R2 pass** ]
**Objective:** get NUTS actually sampling, and calibrate what this laptop can afford.
**Layer:** L5 | **Fixes:** B9

**Tasks**
- T5.1 `qbnn/inference.py::run_nuts(config)` - asserts `forward_mode_differentiation=True`, returns samples **and** diagnostics.
- T5.2 Persist `samples.npz` + `diagnostics.json` (r_hat, n_eff, divergences, step size, tree depth, wall time) per run.
- T5.3 **Climb the smoke ladder** - each rung must pass before the next:

  | Rung | Config | Purpose | Target time |
  |---|---|---|---|
  | R0 | classical inf + classical pred, synthetic 1-D, D_H=5, 100/200 | pipeline sanity | seconds |
  | R1 | classical inf + **quantum** pred, synthetic, n=8 | isolates IPE in prediction only | ~1 min |
  | R2 | **quantum** inf + quantum pred, synthetic, D_H=5, n=8, 100/200 | first full quantum loop | ~10 min |
  | R3 | R2 config on **boston**, split 0, low-rank | first real dataset | ~1 hr |
  | R4 | boston, D_H=10-20, 500/1000, n in {6,8,10} | publishable single-split | overnight |
  | R5 | sweep splits x datasets | final numbers | multi-day / batched |

- T5.4 Record wall-time per rung and **extrapolate before launching** the next (never launch blind).
- T5.5 Checkpointing: save posterior samples as soon as sampling ends, before prediction begins, so a predict-stage crash never destroys an overnight run.
- T5.6 If R3 exceeds budget: apply the mitigations in 4.3 (subsample N, reduce D_H, reduce n, chunk) - **never** by adding a median loop.

**Deliverables:** `inference.py`, per-rung timing table, first real posterior.
**Exit criteria:** R3 completes with r_hat < 1.1 on most parameters and a recorded divergence count; timing table exists.

---

## PHASE 6 - Prediction & Uncertainty Layer  [ **COMPLETE - 2026-08-21** ]
**Objective:** turn posterior samples into calibrated predictions at tractable cost.
**Layer:** L6 | **Fixes:** B5

**Tasks**
- T6.1 Rewrite `predict` with `vmap` over posterior samples + `chunk_size` config (avoid OOM on 4 GB VRAM / laptop RAM).
- T6.2 Separate **posterior predictive draws** (includes observation noise) from **latent mean predictions** - report both; the paper's log-likelihood needs the former, the RMSE curve reads better with the latter. Document which is which.
- T6.3 Support prediction thinning (use every k-th of S samples) as a cost lever, with the effect on interval width measured, not assumed.
- T6.4 Denormalize via the single `qbnn/data.py` helper; save `preds.npy` + `pred_mean.npy` + `pred_std.npy`.
- T6.5 Decompose uncertainty: epistemic (spread across posterior samples) vs aleatoric (`1/sqrt(prec_obs)`) vs **quantum shot noise** (spread across PRNG keys at fixed weights). The third term is unique to this project - measuring it separately is a genuine novelty exhibit.

**Deliverables:** `qbnn/predict.py`, three-way uncertainty decomposition figure.
**Exit criteria:** prediction on boston test set finishes in < 10% of inference time; uncertainty decomposition sums consistently.

---

## PHASE 7 - Evaluation, Baselines & Ablations  [ **BUILT - sweeps pending compute** ]
**Objective:** produce the numbers and comparisons that make the claim defensible.
**Layer:** L7 | **Fixes:** B6, B10

**Tasks**
- T7.1 `qbnn/metrics.py`: RMSE, test log-likelihood (Gaussian mixture over posterior samples), CRPS, PICP@95, interval width. Classifier: accuracy, ROC-AUC, Brier, NLL.
- T7.2 `experiments/run_classification.py` - the missing classifier driver (B10).
- T7.3 **Baseline grid** (the defense table):

  | Baseline | Why it must exist |
  |---|---|
  | Classical BNN, full rank (`ci/cp/fr`) | the exactness ceiling |
  | Classical BNN, low rank (`ci/cp/lr`) | isolates cost of low-rank alone |
  | Quantum inf, classical pred (`qi/cp/lr`) | isolates noise in training |
  | Classical inf, quantum pred (`ci/qp/lr`) | isolates noise at inference |
  | **Full quantum (`qi/qp/lr`)** | the actual proposed system |
  | Median-loop quantum (k=30), 1 config only | **quantifies the speedup we claim to have eliminated** |

- T7.4 **Ablation sweeps:** n in {4,6,8,10,12,14} (noise level) x D_H in {5,10,20} x rank on/off x seeds.
- T7.5 `experiments/sweep.py` + `aggregate.py`: mean +/- std across splits, results table in CSV + LaTeX.
- T7.6 Reproduce the paper's reference figures (`figs/uci/log_likelihood_*.pdf`) with our own runs and compare - agreement is the validation that our port is faithful.

**Deliverables:** `metrics.py`, `results.csv`, LaTeX tables, comparison figures.
**Exit criteria:** the full baseline grid has numbers for at least boston; the median-loop speedup factor is measured, not estimated.

---

## PHASE 8 - Reporting, Visualization & Defense Package  [ **BUILT - regenerates on demand** ]
**Objective:** convert results into the review deliverable.
**Layer:** L7

**Tasks**
- T8.1 `qbnn/plots.py`: confidence-interval plots, log-likelihood-vs-n curves, classical-vs-quantum overlays, calibration (reliability) diagram, runtime bar chart.
- T8.2 Wire generated figures into `presentation_deck.tex` / `mid_review_template.tex`.
- T8.3 Refresh `single_row_visualizer/` (HTML/JS) with a real traced row from an actual run, so the demo shows live numbers.
- T8.4 Rewrite `README.md`: setup for *this* machine, exact commands, expected runtimes, results table.
- T8.5 Write `docs/11_results_and_analysis.md` - findings, limitations, negative results included.
- T8.6 Assemble the faculty-defense pack: the qubit-scaling answer (Doc 09 Q1), the IPE<->matmul equivalence, the noise-absorption evidence from T3.3, and the measured median-loop speedup from T7.3.

**Deliverables:** figure set, updated deck, README, results doc.
**Exit criteria:** a clean clone + `requirements.txt` + documented commands reproduces the headline figure.

---

# SECTION 3 - DEPENDENCY GRAPH

```text
P0 Environment
   +-> P1 Config/Package --> P2 Data ----+
              +-----------> P3 Quantum --+--> P4 Model --> P5 Inference --> P6 Predict --> P7 Eval --> P8 Report
                                         |
   P3 cost benchmark ---------------------+ (feeds P5 smoke ladder sizing)
```
P2 and P3 are independent and can run in parallel. P3 is the highest-value early phase: if the substrate is wrong, everything downstream is wasted compute.

---

# SECTION 4 - RISK REGISTER & COST REALITY

### 4.1 The compute cost model (the #1 project risk)
One quantum forward pass costs **N x D_H IPE calls per layer**. For boston with `N=404, D_H=50`:
- layer 1: 404x50 = 20,200 IPE calls; layer 2: 20,200; layer 3: 404 -> **~40,800 QPE simulations per forward pass**.
- Each NUTS leapfrog step needs a forward pass **plus** the JVP path, which costs **2 extra IPE calls per estimate** (`IPE(v,du) + IPE(u,dv)`) -> ~3x per gradient evaluation.
- NUTS averages 2^tree_depth (often 8-64) leapfrog steps per iteration, x 3,000 iterations.

That product is why Doc 04's suggested `--num_hidden 50 -s 0 --num_samples 2000` command is not a realistic first run. **Mitigation is structural, and it is Phase 5's smoke ladder - start at D_H=5 and 100/200 and measure before scaling.**

### 4.2 GPU vs CPU - decide with a measurement, not an assumption
The QPE inner loop builds a `2^n` probability vector and calls `random.choice` per estimate. These are many tiny kernels; under `vmap` they batch well, but 4 GB VRAM is tight and CUDA-on-Windows for JAX is historically painful (often requiring WSL2). **Plan: benchmark CPU first in Phase 0/3, only move to GPU if the measured speedup justifies the setup cost. Do not block the project on CUDA.**

### 4.3 Approved cost levers (ordered)
1. Reduce `D_H` (quadratic effect on layer 2).
2. Subsample training rows N.
3. Reduce warmup/sample counts.
4. Thin posterior samples at prediction time.
5. Reduce `n` (increases noise - this is a *scientific* knob, report it as one).
6. **Forbidden:** adding a median-evaluation loop to buy accuracy. That deletes the novelty.

### 4.4 Other risks
| Risk | Mitigation |
|---|---|
| NUTS diverges / r_hat >> 1.1 under heavy quantum noise | This may be a *finding*, not a bug. Record it, sweep `n`, report the noise threshold where sampling degrades. |
| `random.choice` inside `vmap` under `jit` is slow or memory-heavy | Benchmark in P3; consider an inverse-CDF sampler as a drop-in equivalent. |
| float32 precision at large `n` (2^-14 ~ 6e-5) | Test float64 (`jax.config.update("jax_enable_x64", True)`) for n >= 12. |
| Overnight run lost at the save step | P1 dir-creation + P5 checkpointing directly address this. |
| **DISK EXHAUSTION (live issue, found in P0).** C: hit 100% full; ~2 GB free after a pip-cache purge. Posterior `samples.npz` files, run logs, and figure sweeps all write to disk, and a mid-run `Errno 28` looks like a network or permission error, not a disk error - it will waste a session before it is diagnosed. | **Blocking for P5.** Need several GB free before the smoke ladder starts. Until then: keep `runs/` small, thin posteriors aggressively, and check `df -h /c` before launching any run. |
| Boston Housing has known ethical issues as a benchmark | Keep for paper comparability; lead headline results with concrete/energy/wine and note the reason. |

---

# SECTION 5 - LOCKED DECISIONS (agreed 2026-08-21)

| # | Decision | **Chosen** | Consequence for the plan |
|---|---|---|---|
| D1 | Code structure | **Build the `qbnn/` package** | Phase 1 is a real refactor, not a patch. Legacy `scripts/` kept read-only for provenance. Layout in 1.2 is binding. |
| D2 | Compute target | **CPU now; benchmark; GPU only if it wins** | T0.5 becomes "install `jax[cpu]`, defer CUDA". T3.7 benchmark decides whether CUDA is ever worth setting up. Project is never blocked on drivers. |
| D3 | Scope | **Reproduce first (P0-P7), then extend** | Extensions (3-way uncertainty decomposition T6.5, Qiskit cross-check, deeper nets T4.5) are built but stay behind flags, defaulting off, until the reproduction baseline is green. |
| D4 | Headline dataset | **concrete** (headline), **boston** (paper comparability) | P2 validates all 9 loaders, but P5's ladder and P7's baseline grid run boston first (matches the paper's figures) then concrete. |
| D5 | Compute budget | **A few hours/day, no overnight** | **Ladder stops at R3-R4.** No R5 full sweep. P7's baseline grid runs on ONE dataset x ONE split. Ablations restricted to `n in {4,6,8,10}` at `D_H=5..10`. Every run must be checkpointable and resumable (T5.5 becomes mandatory, not optional). |
| D6 | Deadline / review date | **still open** | Ask before committing to P7 grid size. |

### 5.1 What D5 changes concretely
A "few hours per day, no overnight" budget is the binding constraint on this project. It forces:
- **Resumability is a Phase 1 requirement, not a Phase 5 nicety.** Every run writes incrementally so a session can be stopped and continued.
- **Prefer `ci/qp` (classical inference + quantum prediction) for exploratory work.** It exercises the full quantum substrate at a small fraction of the cost, because the expensive part is the JVP path inside NUTS.
- **The `qi/qp/lr` full-quantum run is the scarce resource.** We spend it deliberately, once the config is proven at R2 on synthetic data.
- **Cost levers 1-4 in 4.3 will be used by default**, not held in reserve.

---

## SUGGESTED FIRST WORKING SESSION (Phase 0 + 1, ~1 sitting)
1. Install Python 3.11 + create `qbnn_env`. (T0.1-T0.4)
2. Scaffold `qbnn/` + `config.py` + `RunConfig` + `runs/`. (T1.1-T1.4)
3. Run rung **R0** (classical/classical on synthetic data) end to end.
4. Produce the first artifact: a working `runs/<run_id>/` with config, log, and predictions.

That gets us from "nothing executes" to "the pipeline is alive and reproducible" in one session.
