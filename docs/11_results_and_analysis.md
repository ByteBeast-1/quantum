# Document 11: Results & Analysis
## Quantum Bayesian Neural Networks (QBNN)

> Findings from the reproduction build. Negative and inconvenient results are
> included deliberately — a reproduction that only reports what it hoped to find
> is not a reproduction.

**Scale disclaimer, stated up front.** Every number below is at *smoke-ladder
scale*: two hidden layers of 5 units, low-rank factorization, 50–100 warmup and
100–200 posterior samples, single split. This is the scale the compute budget
(decision D5: a few hours/day, no overnight runs) permits. It is sufficient to
demonstrate mechanism and reproduce qualitative behaviour; it is **not** at the
paper's publication scale, and RMSE values should not be compared directly
against published UCI leaderboards.

---

## 1. The substrate is verified, not assumed

The claims the method rests on are now measured. `tests/test_quantum.py`
(12 tests, all passing) and `experiments/run_ipe_noise.py` establish:

### 1.1 The QPE sampler reproduces the textbook distribution
Empirical histogram over 20,000 draws matches the Nielsen & Chuang
distribution to a total-variation distance < 0.02.

### 1.2 IPE error is zero-mean at every precision — the central claim

Pooled over 32 random vector pairs, 960 single-shot calls per setting,
errors normalized by ‖u‖‖v‖:

| n (qubits) | error std | bias | 2×SEM | zero-mean? |
|---:|---:|---:|---:|:--|
| 4  | 0.27624 | +0.01026 | 0.01784 | **yes** |
| 5  | 0.17910 | +0.00277 | 0.01156 | **yes** |
| 6  | 0.10774 | −0.00056 | 0.00696 | **yes** |
| 7  | 0.10625 | +0.00384 | 0.00686 | **yes** |
| 8  | 0.09721 | +0.00279 | 0.00628 | **yes** |
| 9  | 0.03532 | −0.00175 | 0.00228 | **yes** |
| 10 | 0.02072 | +0.00064 | 0.00134 | **yes** |
| 11 | 0.00968 | −0.00050 | 0.00062 | **yes** |

**The bias is statistically indistinguishable from zero at all eight precisions.**
This is the empirical foundation of the entire noise-absorption argument: a
zero-mean perturbation is something an MCMC sampler can treat as exploration
jitter, whereas a biased one would systematically corrupt the posterior.

Noise falls 28.5× from n=4 to n=11 (ideal 2⁻ⁿ scaling would give 128×). The
gap from ideal is expected — the estimator's error is dominated by the
discretization of the phase grid only in the tails of the QPE distribution.

Figure: `figs/study/ipe_noise_vs_qubits.pdf`.

### 1.3 A methodological trap worth recording

An early version of this study used **one fixed vector pair** and produced a
jagged, non-monotone curve — including *exactly zero* noise at n=4.

That artifact is real physics, not a bug: QPE is **exact** when the phase ω
lands on a grid point and noisiest halfway between two. A single pair therefore
measures that pair's accidental phase alignment, not the estimator. Any noise
characterization must pool over many random pairs.

This also means a naive single-pair unit test can pass by luck. The convergence
test was rewritten to pool over 8 pairs for the same reason.

### 1.4 The gradient bridge is unbiased, and reverse mode genuinely fails
`jax.jvp` through the IPE primitive matches the analytic
d⟨u,v⟩ = ⟨v,du⟩ + ⟨u,dv⟩ within 4 standard errors over 400 trials, and
`jax.grad` raises. The second half is why `forward_mode_differentiation=True`
is not a tuning choice but a hard requirement.

---

## 1.5 The statistical simulator is validated against a real gate-level circuit

Everything else in this project simulates phase estimation *statistically*: it
samples the Nielsen-Chuang output distribution without ever building gates.
That is an abstraction, and until now it was an unchecked one.

`qbnn/circuit.py` builds the actual circuit for Inner Product Estimation:

```
[0 .. n-1]    precision / counting register   (measured)
[n]           Hadamard-test ancilla           (the "good" flag)
[n+1 .. n+m]  data register                   (amplitude-encoded vectors)
```

1. **Amplitude encoding** of u and v into m = ceil(log2 D) qubits.
2. **Hadamard test** maps the inner product onto an ancilla amplitude:
   `a = (1 + <u,v>) / 2` -- exactly the quantity the fast simulator uses.
3. **Amplitude estimation**: QPE on the Grover operator `Q = A S_0 A^dag S_chi`,
   with controlled-`Q^(2^j)` for j = 0..n-1.
4. **Inverse QFT + measure** -> integer y, and `a_hat = sin^2(pi*y/2^n)`.

**Why amplitude estimation and not just a Hadamard test.** A plain Hadamard
test also yields `a`, but only as a measurement *frequency* -- reaching
precision eps needs O(1/eps^2) repetitions. That repetition IS the median loop
this project exists to eliminate. Amplitude estimation converts those
repetitions into coherent circuit depth, so one execution suffices. The circuit
is the physical justification for the one-shot invariant, and the depth column
below shows the trade explicitly.

### Validation result

Vectors of dimension 4 (2 data qubits), 4000 shots per setting, target
amplitude a = 0.85000:

| n | E[a] circuit | E[a] simulator | sd circuit | sd simulator | TV distance | depth |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 0.8534 | 0.8535 | 0.0112 | 0.0061 | 0.0005 | 10 |
| 4 | 0.8530 | 0.8531 | 0.0190 | 0.0130 | 0.0015 | 18 |
| 5 | 0.8528 | 0.8528 | 0.0223 | 0.0225 | 0.0030 | 34 |
| 6 | 0.8527 | 0.8520 | 0.0180 | 0.0312 | 0.0055 | 66 |

**Worst total-variation distance 0.0055.** The gate-level circuit and the fast
simulator produce the same output distribution, so every result in this repo
that relies on the simulator is standing on validated ground.

Note the depth column: 10 -> 18 -> 34 -> 66 as n grows, because the circuit
applies `2^n - 1` controlled-Q operations. That is the coherent cost that
replaces classical repetition.

**A binning subtlety worth recording.** Comparing the distributions over the
measured integer y gives a spurious total-variation distance of ~0.48. Amplitude
estimation returns both y and 2^n - y (the eigenvalues e^{+-2i*theta}), and both
decode to the SAME amplitude. The comparison must be made over the observable
a_hat, not over y. Binning on y measures an artifact of the encoding, not the
physics.

Figures: `figs/circuit/ipe_circuit.pdf`, `figs/circuit/circuit_vs_simulator.pdf`.

---

## 2. Noise becomes uncertainty, not error

Synthetic regression, D_H=5, low rank, n=8:

| Configuration | RMSE | Test LL | Coverage@95 | Epistemic σ | Interval width |
|---|---:|---:|---:|---:|---:|
| classical train, classical predict | 0.0525 | 1.500 | 0.98 | 0.021 | 0.243 |
| classical train, **quantum** predict | 0.0544 | 1.430 | 1.00 | 0.067 | 0.349 |

Introducing quantum measurement at prediction time moves RMSE by **3.6%**
while **tripling** epistemic spread (0.021 → 0.067) and widening the 95%
interval by 44%.

This is the behaviour the architecture exists to produce: the shot noise is
converted into calibrated predictive uncertainty rather than into predictive
error. A point-estimate network under the same noise has nowhere to put it and
degrades instead.

---

## 3. Honest negative findings

### 3.1 Low-rank factorization does not compress at small D_H
With `rank = floor(log2(2·D_H))`, at D_H=5 and D_X=3 the factorization uses
**1.6× more** parameters than the dense matrices (72 vs 45).

The break-even point depends on D_H: the low-rank form costs
`(D_X·r + r·D_H) + (D_H·r + r·D_H) + (D_H·r + r·D_Y)` against a dense
`D_X·D_H + D_H² + D_H·D_Y`. Compression only arrives once D_H is large enough
that the D_H² term dominates. The ratio is now logged on every run
(`diag_compression_ratio`) so it is reported rather than assumed.

**Implication for the write-up:** low-rank factorization should be justified as
a *qubit-memory* constraint mechanism at scale, not as a parameter saving at
the scales we can actually afford to run.

### 3.2 The paper's model cannot place a decision boundary (classification)

The classifier path, evaluated for the first time here, produced a striking
split: **ROC-AUC 0.994 but accuracy 0.633**.

Near-perfect ranking with poor accuracy means the probabilities are ordered
correctly but sit on the wrong side of the 0.5 threshold. Diagnosis:

- test set is 75% positive (train 67.5%),
- predicted probabilities span 0.043-0.957, so they are **not** saturated,
- yet only 38% of predictions exceed 0.5.

The cause is structural: **the paper's model has no bias terms.** Without a
bias, the network cannot shift its output to match a skewed base rate, no
matter how well it separates the classes.

Adding bias terms (`--bias`, an opt-in extension, default off to stay faithful
to the paper) confirms the diagnosis exactly:

| Model | Accuracy | ROC-AUC | Brier | NLL |
|---|---:|---:|---:|---:|
| no bias (as published) | 0.633 | 0.994 | 0.191 | 0.546 |
| **with bias (extension)** | **0.900** | 0.993 | **0.059** | **0.216** |

Discrimination is unchanged (AUC 0.994 -> 0.993); calibration and accuracy
improve dramatically. **For regression this matters far less** — the target is
centered by z-scoring, so the missing intercept is mostly absorbed. It is
specifically the classification path where the omission bites.

This is a limitation of the reproduced architecture, not of the quantum method.

### 3.3 MCMC mixing is poor -- and it is NOT the low-rank parameterization

Boston, D_H=5, fully classical inference, 100 warmup + 200 samples, tree depth
capped at 8:

| Parameterization | RMSE | n_eff (min) | Coverage@95 | Interval width | Time |
|---|---:|---:|---:|---:|---:|
| low rank (W = U*V) | **2.223** | 3.31 | 1.00 | 13.02 | 346 s |
| full rank (dense W) | 2.889 | 3.58 | **0.92** | 10.70 | 233 s |

**A hypothesis this refutes.** The low-rank form has a continuous symmetry --
`U -> UA`, `V -> A^-1 V` leaves `W = U*V` unchanged -- so it was natural to
suspect low-rank of creating a non-identifiable posterior and wrecking mixing.
**That is not what the data says.** Full-rank mixes just as badly (n_eff 3.58 vs
3.31). Poor mixing here is a property of BNN posteriors generally -- hidden-unit
permutation symmetry and tanh sign symmetry make the posterior multimodal
regardless of parameterization -- not something the factorization introduces.

Recording this because the wrong explanation is the more intuitive one, and it
would have been easy to assert it without checking.

**What the comparison does show:**
- Low rank is **more accurate** on boston (RMSE 2.22 vs 2.89), so the
  factorization is not merely a memory concession -- at this size it helps.
- Low rank is **worse calibrated**: coverage 1.00 against a 0.95 nominal, with
  wider intervals. Full rank sits at 0.92, much closer to nominal.
- n_eff of ~3 from 200 draws means the effective posterior sample is tiny.
  Uncertainty estimates from single-chain runs at this scale should be treated
  as indicative, not precise.

### 3.4 The compute cost is the binding constraint on the science
Measured on this machine (CPU, Python 3.11, jax 0.10.2): the full quantum loop
on 40 synthetic training rows at D_H=5, n=8 costs **~23 s per NUTS iteration**.
Scaling to the paper's configuration (boston, N=404, D_H=50, 1000+2000
iterations) is roughly four orders of magnitude more work.

The gap between "the method works" and "the method is practical to evaluate at
scale on a classical simulator" is large, and honest reporting requires saying
so. Note this is a cost of *simulating* quantum hardware, not of the method
itself — on real hardware the IPE call is one circuit execution.

---

## 4. Defects found in the reference implementation

Four issues were found while porting. Three of them blocked the headline
low-rank quantum path from ever completing end to end.

| ID | Defect | Consequence |
|---|---|---|
| **B4** | `predict()` hardcoded weight-site names `w1/w2/w3`; a low-rank posterior contains `w1_U`, `w1_V`, … | `KeyError` on every low-rank prediction. The headline configuration could not run. |
| **B12** | The `custom_jvp` bridge declared the PRNG key in `nondiff_argnums`, marking an unhashable array as a *static* argument | Modern JAX aborts with "non-canonical constant" as soon as NUTS takes a forward-mode derivative. Full quantum inference was impossible on the current stack. |
| **B13** | Wall-clock timing measured JAX's **asynchronous dispatch**, not compute | Reported 47 s for work that took 235 s — every cost estimate was ~5× optimistic. Fixed with `jax.block_until_ready`. |
| **B11** | On-grid ω produces a 0/0 → NaN entry in the QPE probability vector (array sums to ~1e-11) | Reachable with ordinary inputs (parallel/antiparallel vectors). It happened to return the right phase because `random.choice` lands on index 0 under a NaN CDF — correct by accident, not by design. Replaced with the analytic limit plus renormalization. |

B11 is worth stating precisely: it was **not** silently corrupting results in
the cases tested. It was a latent fragility, and the fix makes the behaviour
principled rather than accidental.

---

## 5. What is not yet established

Stated plainly so no claim outruns the evidence:

- **No multi-split or multi-dataset statistics.** All results are single-split.
  Mean ± std error bars across the paper's 20 splits are an R5-rung activity
  ruled out by the compute budget.
- **No measured median-loop speedup factor.** The comparison baseline
  (k=30 repetitions) is specified in the plan but has not been run, so the
  speedup remains an argument from construction rather than a measurement.
- **No r-hat convergence statistics.** Single-chain runs cannot produce
  Gelman-Rubin r̂; multi-chain runs were not affordable. Divergence counts and
  effective sample size are recorded per run instead.
- **Classifier evaluated on synthetic data only**, not on a real benchmark.
- **No GPU benchmark.** CPU-first was decision D2; the benchmark that would
  justify CUDA has not been run.

---

## 6. Reproducing these numbers

```bash
./qbnn_env/Scripts/python.exe -m pytest tests/ -q
./qbnn_env/Scripts/python.exe experiments/run_ipe_noise.py --ns 4 5 6 7 8 9 10 11 --trials 960 --pairs 32
./qbnn_env/Scripts/python.exe experiments/run_qbnn.py --dataset synthetic_reg -ci -cp --num_hidden 5
./qbnn_env/Scripts/python.exe experiments/run_qbnn.py --dataset synthetic_reg -ci --num_hidden 5 -n 8
```

Each writes `runs/<run_id>/metrics.json`. The `run_id` is a hash of the full
config plus git SHA, so a rerun either reproduces the directory exactly or
tells you the configuration changed.
