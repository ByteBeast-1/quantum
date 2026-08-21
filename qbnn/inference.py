"""L5: Inference layer.

Runs NUTS over the QBNN posterior and captures the diagnostics needed to tell
"the sampler is fine" from "the quantum noise broke the sampler".
"""
from __future__ import annotations

import json
import time
from typing import Dict, Tuple

import numpy as np
import jax
import jax.numpy as jnp
from numpyro.infer import MCMC, NUTS

from .config import RunConfig, ensure_dir, key_tree
from .model import make_model, rank_for, compression_ratio
from .quantum_computer import Quantum_Computer


def _ess_numpy(x: np.ndarray) -> float:
    """Effective sample size for a (S, ...) draw array, via FFT autocorrelation.

    NumPy rather than numpyro.diagnostics: the JAX versions JIT-compile once per
    parameter-site shape, costing a fixed ~180 s that dwarfs short smoke-ladder
    runs. This is the standard initial-positive-sequence estimator.
    """
    x = np.asarray(x, dtype=np.float64)
    S = x.shape[0]
    if S < 4:
        return float(S)
    flat = x.reshape(S, -1)

    ess_vals = []
    for j in range(flat.shape[1]):
        v = flat[:, j] - flat[:, j].mean()
        var = np.dot(v, v) / S
        if var <= 0 or not np.isfinite(var):
            ess_vals.append(float(S))
            continue
        nfft = 1 << (2 * S - 1).bit_length()
        f = np.fft.rfft(v, n=nfft)
        acov = np.fft.irfft(f * np.conjugate(f), n=nfft)[:S] / S
        rho = acov / acov[0]

        # sum paired autocorrelations while they remain positive
        total = 0.0
        for t in range(1, S - 1, 2):
            pair = rho[t] + rho[t + 1]
            if pair <= 0:
                break
            total += pair
        ess_vals.append(float(S / (1.0 + 2.0 * total)))

    return float(np.nanmin(ess_vals)) if ess_vals else float(S)


def _rhat_numpy(x: np.ndarray) -> float:
    """Split-chain Gelman-Rubin r_hat for a (chains, S, ...) array."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim < 2 or x.shape[0] < 2:
        return float("nan")
    C, S = x.shape[0], x.shape[1]
    flat = x.reshape(C, S, -1)
    chain_means = flat.mean(axis=1)
    chain_vars = flat.var(axis=1, ddof=1)
    W = chain_vars.mean(axis=0)
    B = S * chain_means.var(axis=0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        var_hat = (S - 1) / S * W + B / S
        r = np.sqrt(var_hat / W)
    return float(np.nanmax(r))


def _diagnostics(mcmc, elapsed: float) -> Dict:
    """Extract r_hat / n_eff / divergences without printing to stdout."""
    out = {"wall_time_s": round(elapsed, 2)}
    try:
        extra = mcmc.get_extra_fields()
        if "diverging" in extra:
            out["divergences"] = int(np.sum(np.asarray(extra["diverging"])))
    except Exception:
        pass

    try:
        samples = mcmc.get_samples(group_by_chain=True)
        rhats, neffs = [], []
        for name, v in samples.items():
            v = np.asarray(v)          # (chains, S, ...)
            if v.ndim < 2:
                continue
            neffs.append(_ess_numpy(v[0] if v.shape[0] == 1 else v.reshape(-1, *v.shape[2:])))
            if v.shape[0] > 1:
                rhats.append(_rhat_numpy(v))
        if neffs:
            out["n_eff_min"] = round(float(np.nanmin(neffs)), 2)
        finite = [r for r in rhats if np.isfinite(r)]
        if finite:
            out["r_hat_max"] = round(float(np.nanmax(finite)), 4)
    except Exception as e:
        out["diagnostics_error"] = str(e)

    return out


def run_inference(cfg: RunConfig, X_train, Y_train, verbose: bool = True
                  ) -> Tuple[Dict[str, jnp.ndarray], Dict]:
    """Run NUTS and return (posterior samples, diagnostics).

    forward_mode_differentiation=True is MANDATORY: the IPE primitive defines a
    custom JVP and has no VJP, so reverse-mode AD cannot traverse it.
    """
    keys = key_tree(cfg.seed)
    qc = Quantum_Computer(n=cfg.n_qubits)

    model = make_model(
        qc=qc,
        num_hidden=cfg.num_hidden,
        classical=cfg.classical_inference,
        low_rank=cfg.low_rank,
        is_classifier=cfg.is_classifier,
        use_bias=cfg.use_bias,
    )

    kernel = NUTS(model=model, forward_mode_differentiation=True,
                  max_tree_depth=cfg.max_tree_depth)
    mcmc = MCMC(
        kernel,
        num_warmup=cfg.num_warmup,
        num_samples=cfg.num_samples,
        num_chains=cfg.num_chains,
        progress_bar=verbose,
    )

    # Convert at the boundary: raw numpy arrays become non-canonical jaxpr
    # constants inside the custom_jvp rule and trip an internal JAX assertion.
    X_train = jnp.asarray(X_train)
    Y_train = jnp.asarray(Y_train)

    start = time.time()
    mcmc.run(keys["inference"], X_train, Y_train, keys["model"],
             extra_fields=("diverging",))

    # JAX dispatches asynchronously: mcmc.run() returns as soon as the work is
    # QUEUED, so timing it directly reports dispatch latency, not compute time
    # (measured 47 s reported vs 235 s actual). Block on the results before
    # stopping the clock, otherwise every cost estimate is ~5x optimistic.
    samples = mcmc.get_samples()
    jax.block_until_ready(samples)
    elapsed = time.time() - start
    diags = _diagnostics(mcmc, elapsed)

    D_X = X_train.shape[1]
    diags["rank"] = rank_for(cfg.num_hidden)
    diags["compression_ratio"] = round(
        compression_ratio(D_X, cfg.num_hidden, 1, diags["rank"]), 4)
    diags["n_train"] = int(X_train.shape[0])

    if verbose:
        print(f"[inference] done in {elapsed:.1f}s  {diags}")

    return samples, diags


def save_samples(cfg: RunConfig, samples: Dict, diags: Dict) -> None:
    """Checkpoint the posterior BEFORE prediction starts (T5.5).

    A crash in the prediction stage must never destroy a completed sampling run.
    """
    ensure_dir(cfg.run_dir)
    np.savez_compressed(
        cfg.run_dir / "samples.npz",
        **{k: np.asarray(v) for k, v in samples.items()},
    )
    (cfg.run_dir / "diagnostics.json").write_text(json.dumps(diags, indent=2))


def load_samples(cfg: RunConfig) -> Dict[str, np.ndarray]:
    with np.load(cfg.run_dir / "samples.npz") as z:
        return {k: z[k] for k in z.files}
