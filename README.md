# Quantum Bayesian Neural Networks (QBNN)

Reproduction and extension of **[Quantum Bayesian Neural Networks](https://arxiv.org/abs/2107.09599)** (arXiv:2107.09599).

A Bayesian neural network whose matrix products are computed by simulated
quantum phase estimation. Each circuit is executed **exactly once** — there is no
median-evaluation loop — and the NUTS sampler absorbs the resulting zero-mean
shot noise as posterior width instead of fighting it.

- **Architecture & phase plan:** [`docs/10_execution_architecture_and_phase_plan.md`](docs/10_execution_architecture_and_phase_plan.md)
- **Theory & defense material:** [`docs/01`–`09`](docs/), [`quantum_project_10_step_mastery_plan.md`](quantum_project_10_step_mastery_plan.md)

---

## Setup

Requires **Python 3.11** (JAX publishes no wheels for 3.14; 3.10–3.13 work).

```bash
py -3.11 -m venv qbnn_env
./qbnn_env/Scripts/python.exe -m pip install -r requirements.txt
```

Verify the install:

```bash
./qbnn_env/Scripts/python.exe -c "import jax, numpyro; print(jax.__version__, numpyro.__version__, jax.devices())"
```

GPU is **not** required and not recommended to start: the phase-estimation inner
loop is many small kernels, and CUDA-on-Windows for JAX generally needs WSL2.
Benchmark before investing in it.

---

## Running

Every run writes a self-describing directory under `runs/<run_id>/` containing
`config.json`, `samples.npz`, `diagnostics.json`, `preds.npy`, and `metrics.json`.
Runs are **resumable** — re-invoking a completed config reuses its posterior.

```bash
# fully classical smoke test (seconds)
./qbnn_env/Scripts/python.exe experiments/run_qbnn.py --dataset synthetic_reg -ci -cp --num_hidden 5

# classical training, quantum prediction (minutes) -- best cost/insight ratio
./qbnn_env/Scripts/python.exe experiments/run_qbnn.py --dataset synthetic_reg -ci --num_hidden 5 -n 8

# full quantum loop (hours) -- the proposed system
./qbnn_env/Scripts/python.exe experiments/run_qbnn.py --dataset synthetic_reg --num_hidden 5 -n 8

# real dataset, quantum prediction only
./qbnn_env/Scripts/python.exe experiments/run_qbnn.py --dataset boston -ci --num_hidden 5 -n 8
```

Flags: `-ci` classical inference, `-cp` classical prediction, `-fr` full-rank
weights (default is low-rank), `-n` precision qubits, `--max_train` subsample
rows, `--predict_thin` thin the posterior at prediction time.

### Studies and sweeps

```bash
# IPE noise vs precision qubits -- cheap, and the core scientific figure
./qbnn_env/Scripts/python.exe experiments/run_ipe_noise.py

# build the REAL gate-level circuit, draw it, and validate the fast simulator
# against it (requires qiskit + qiskit-aer)
./qbnn_env/Scripts/python.exe experiments/run_circuit.py

# the baseline grid (classical / quantum-train / quantum-predict / full quantum)
./qbnn_env/Scripts/python.exe experiments/sweep.py --mode baseline --dataset synthetic_reg

# ablation over precision qubits
./qbnn_env/Scripts/python.exe experiments/sweep.py --mode qubits --ns 4 6 8 10
```

### Tests

```bash
./qbnn_env/Scripts/python.exe -m pytest tests/ -q
```

The substrate suite verifies the claims the method rests on: that the QPE
sampler matches the Nielsen–Chuang distribution, that IPE error is **zero-mean**,
that it shrinks with `n`, that the custom JVP is **unbiased**, and that
reverse-mode AD genuinely fails (which is why NUTS must run in forward mode).

---

## Cost model — read before launching anything long

One quantum forward pass costs **N × D_out single-shot circuit executions per
layer**. For boston at `N=404, D_H=50` that is ~40,800 phase-estimation
simulations per forward pass, ~3× that per gradient (the JVP fires two extra
circuits per estimate), times 8–64 leapfrog steps per NUTS iteration, times
thousands of iterations.

**Start small and measure before scaling.** The smoke ladder in
`docs/10` (R0 → R5) exists for exactly this. Cost levers, in order: reduce
`D_H`, subsample `N`, cut warmup/samples, thin the posterior, reduce `n`.

Adding a median-evaluation loop to reduce noise is **forbidden** — it is the
thing this method exists to eliminate.

---

## Layout

```
qbnn/            importable package
  config.py      paths, RunConfig, deterministic run ids, PRNG tree
  data.py        UCI loaders, fixed splits, train-only normalization
  quantum_computer.py   QPE, amplitude estimation, IPE, custom JVP bridge
  model.py       low-rank priors, shared forward pass, NumPyro model
  inference.py   NUTS driver + diagnostics + checkpointing
  predict.py     chunked vmap prediction, uncertainty decomposition
  metrics.py     RMSE, test log-likelihood, CRPS, coverage
  plots.py       figure builders
  circuit.py     GATE-LEVEL IPE circuit (Qiskit) + simulator cross-validation
  slides.py      beamer frame generator
  runner.py      end-to-end orchestration
experiments/     CLI entry points and sweeps
tests/           substrate and pipeline verification
runs/            per-run artifacts (gitignored)
results/         aggregated CSV / LaTeX tables
scripts/         original paper code, kept read-only for provenance
```

---

## Notes on the port

The original code is faithful in its physics and was left mathematically
unchanged. Three defects blocked the low-rank quantum path from completing end
to end and are fixed here: prediction hardcoded full-rank weight names; the JVP
bridge marked the PRNG key as a static argument (rejected by modern JAX); and
timing measured JAX's asynchronous dispatch rather than its compute, making
every cost estimate ~5× optimistic. See `docs/10` §0.2.


