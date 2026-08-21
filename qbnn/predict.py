"""L6: Prediction & uncertainty layer.

Rewrites the legacy Python for-loop over 2000 posterior samples (defect B5) as
a chunked vmap, and separates the three sources of spread that this project
uniquely can separate.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import jax
import jax.numpy as jnp
import jax.random as random

from .config import RunConfig, key_tree
from .model import forward_pass, weight_site_names, bias_site_names
from .quantum_computer import Quantum_Computer


def _stack_params(samples: Dict[str, np.ndarray], low_rank: bool,
                  thin: int = 1) -> Tuple[Dict[str, jnp.ndarray], int]:
    """Select the weight sites for this parameterization and thin them."""
    names = weight_site_names(low_rank)
    missing = [n for n in names if n not in samples]
    if missing:
        raise KeyError(
            f"posterior is missing sites {missing}; "
            f"available={sorted(samples.keys())}. "
            f"(low_rank={low_rank} -- does it match the run that produced these samples?)"
        )
    params = {n: jnp.asarray(samples[n][::thin]) for n in names}
    # biases are optional; include them only if the posterior actually has them
    for n in bias_site_names():
        if n in samples:
            params[n] = jnp.asarray(samples[n][::thin])
    S = params[names[0]].shape[0]
    return params, S


def predict_latent(cfg: RunConfig, samples: Dict[str, np.ndarray], X,
                   rng_key=None, verbose: bool = True) -> np.ndarray:
    """Latent network outputs f(X; W_s) for every posterior sample.

    Returns array of shape (S, N). Excludes observation noise -- this is the
    quantity to use for RMSE of the mean.
    """
    qc = Quantum_Computer(n=cfg.n_qubits)
    params, S = _stack_params(samples, cfg.low_rank, cfg.predict_thin)
    X = jnp.asarray(X)

    if rng_key is None:
        rng_key = key_tree(cfg.seed)["predict_model"]
    keys = random.split(rng_key, S)

    def one(p, k):
        return forward_pass(p, X, qc, cfg.classical_predict, cfg.low_rank,
                            cfg.is_classifier, k)[..., 0]

    batched = jax.vmap(one, in_axes=(0, 0))

    # Chunked so memory stays bounded regardless of S (4 GB VRAM / laptop RAM).
    outs = []
    chunk = max(1, cfg.chunk_size)
    for i in range(0, S, chunk):
        sl = slice(i, min(i + chunk, S))
        sub = {k: v[sl] for k, v in params.items()}
        outs.append(np.asarray(batched(sub, keys[sl])))
        if verbose and (i // chunk) % 10 == 0:
            print(f"[predict] {min(i + chunk, S)}/{S}", flush=True)

    return np.concatenate(outs, axis=0)


def predict(cfg: RunConfig, samples: Dict[str, np.ndarray], X,
            verbose: bool = True) -> Dict[str, np.ndarray]:
    """Full posterior predictive.

    Returns normalized-space quantities:
      latent   (S, N)  network outputs, no observation noise
      draws    (S, N)  posterior predictive draws, WITH observation noise
      sigma_obs (S,)   per-sample observation noise std (regression only)
    """
    keys = key_tree(cfg.seed)
    latent = predict_latent(cfg, samples, X, keys["predict_model"], verbose)

    out = {"latent": latent}

    if cfg.is_classifier:
        # latent is already a probability in [0,1]
        k = keys["predict"]
        out["draws"] = np.asarray(
            random.bernoulli(k, jnp.asarray(latent)).astype(jnp.float32))
        return out

    prec = np.asarray(samples["prec_obs"][::cfg.predict_thin])
    sigma_obs = 1.0 / np.sqrt(prec)
    noise = np.asarray(random.normal(keys["predict"], shape=latent.shape))
    out["draws"] = latent + sigma_obs[:, None] * noise
    out["sigma_obs"] = sigma_obs
    return out


def summarize(pred: Dict[str, np.ndarray], dataset, cfg: RunConfig
              ) -> Dict[str, np.ndarray]:
    """Denormalize and reduce to mean / std / 95% band, in ORIGINAL units."""
    Y_std = float(np.asarray(dataset.Y_std).reshape(-1)[0])
    Y_mean = float(np.asarray(dataset.Y_mean).reshape(-1)[0])

    latent = pred["latent"] * Y_std + Y_mean
    draws = pred["draws"] * Y_std + Y_mean

    mean = latent.mean(axis=0)
    epistemic = latent.std(axis=0)          # spread across posterior weights
    total = draws.std(axis=0)               # + observation noise

    return {
        "latent": latent,
        "draws": draws,
        "mean": mean,
        "std_epistemic": epistemic,
        "std_total": total,
        "lower95": mean - 1.96 * total,
        "upper95": mean + 1.96 * total,
    }


def decompose_uncertainty(cfg: RunConfig, samples: Dict[str, np.ndarray], X,
                          n_shot_repeats: int = 8, verbose: bool = False
                          ) -> Dict[str, float]:
    """Split predictive spread into epistemic / aleatoric / QUANTUM SHOT noise.

    The third term is specific to this project: hold the weights fixed and vary
    only the PRNG key, so the only thing changing is the measurement outcome of
    the simulated circuit. This isolates -- and quantifies -- exactly the noise
    the Bayesian posterior is claimed to absorb.

    NOTE: this is diagnostic-only and is skipped for classical prediction,
    where there is no shot noise by construction.
    """
    out: Dict[str, float] = {}

    latent = predict_latent(cfg, samples, X, verbose=verbose)
    out["epistemic"] = float(np.mean(np.std(latent, axis=0)))

    if not cfg.is_classifier and "prec_obs" in samples:
        out["aleatoric"] = float(np.mean(1.0 / np.sqrt(
            np.asarray(samples["prec_obs"][::cfg.predict_thin]))))

    if cfg.classical_predict:
        out["quantum_shot"] = 0.0
        return out

    # Freeze ONE posterior sample, vary only the measurement randomness.
    names = weight_site_names(cfg.low_rank)
    single = {n: np.asarray(samples[n])[:1] for n in names}

    per_key = []
    for i in range(n_shot_repeats):
        k = random.PRNGKey(10_000 + i)
        per_key.append(predict_latent(cfg, single, X, rng_key=k, verbose=False)[0])
    per_key = np.stack(per_key, axis=0)          # (repeats, N)
    out["quantum_shot"] = float(np.mean(np.std(per_key, axis=0)))
    return out
