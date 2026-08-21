"""L4: Model layer.

A two-hidden-layer Bayesian neural network whose matrix products are either
exact (classical) or estimated by single-shot quantum IPE.

The forward pass is factored out of the NumPyro model so that inference and
prediction share ONE implementation. The legacy code duplicated this logic via
handlers.trace, which is how defect B4 (low-rank prediction crashing with a
KeyError) went unnoticed.
"""
from __future__ import annotations

import math
from typing import Dict, List

import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
import jax.random as random


def rank_for(num_hidden: int) -> int:
    """r = floor(log2(2 * D_H)), the paper's low-rank dimension. Guarded at >= 1."""
    return max(1, int(math.log2(2 * num_hidden)))


def weight_site_names(low_rank: bool) -> List[str]:
    """The posterior sites this model defines.

    FIX (B4): the legacy predict() hardcoded ['w1','w2','w3'], so a low-rank
    posterior -- which contains w1_U/w1_V/... instead -- raised KeyError and the
    headline low-rank path could never complete end to end.
    """
    if low_rank:
        return [f"w{i}_{p}" for i in (1, 2, 3) for p in ("U", "V")]
    return [f"w{i}" for i in (1, 2, 3)]


def compression_ratio(D_X: int, D_H: int, D_Y: int, r: int) -> float:
    """Parameter count of the low-rank factorization vs the full matrices."""
    full = D_X * D_H + D_H * D_H + D_H * D_Y
    low = (D_X * r + r * D_H) + (D_H * r + r * D_H) + (D_H * r + r * D_Y)
    return low / full


# --------------------------------------------------------------- forward pass
def _matmul(qc, rng_key, A, B, classical):
    """One layer's linear map: exact matmul, or N x D_out single-shot IPE calls."""
    if classical:
        return jnp.matmul(A, B)
    return qc.matrix_matrix_product(rng_key, A, B)


def bias_site_names() -> List[str]:
    return ["b1", "b2", "b3"]


def forward_pass(params: Dict[str, jnp.ndarray], X, qc, classical: bool,
                 low_rank: bool, is_classifier: bool, rng_key):
    """Compute the network output z3 for one set of weights.

    Shared by the NumPyro model (inference) and the vmapped predictor, so the
    two can never drift apart.
    """
    k1, rest = random.split(rng_key)
    k2, k3 = random.split(rest)

    if low_rank:
        w1 = jnp.matmul(params["w1_U"], params["w1_V"])
        w2 = jnp.matmul(params["w2_U"], params["w2_V"])
        w3 = jnp.matmul(params["w3_U"], params["w3_V"])
    else:
        w1, w2, w3 = params["w1"], params["w2"], params["w3"]

    b1 = params.get("b1", 0.0)
    b2 = params.get("b2", 0.0)
    b3 = params.get("b3", 0.0)

    z1 = jnp.tanh(_matmul(qc, k1, X, w1, classical) + b1)   # N x D_H
    z2 = jnp.tanh(_matmul(qc, k2, z1, w2, classical) + b2)  # N x D_H
    z3 = _matmul(qc, k3, z2, w3, classical) + b3            # N x D_Y

    if is_classifier:
        z3 = 0.5 * (jnp.tanh(z3 / 2) + 1)                # sigmoid
    return z3


# --------------------------------------------------------------- numpyro model
def make_model(qc, num_hidden: int, classical: bool, low_rank: bool,
               is_classifier: bool, use_bias: bool = False):
    """Build the NumPyro model as a closure.

    qc is captured rather than passed as an argument: it is a Python object and
    would not survive NumPyro's argument tracing.
    """
    D_H = num_hidden
    r = rank_for(D_H)

    def model(X, Y, rng_key):
        D_X = X.shape[1]
        D_Y = 1
        params = {}

        if low_rank:
            shapes = {
                "w1_U": (D_X, r), "w1_V": (r, D_H),
                "w2_U": (D_H, r), "w2_V": (r, D_H),
                "w3_U": (D_H, r), "w3_V": (r, D_Y),
            }
        else:
            shapes = {"w1": (D_X, D_H), "w2": (D_H, D_H), "w3": (D_H, D_Y)}

        if use_bias:
            shapes["b1"] = (D_H,)
            shapes["b2"] = (D_H,)
            shapes["b3"] = (D_Y,)

        for name, shape in shapes.items():
            params[name] = numpyro.sample(
                name, dist.Normal(jnp.zeros(shape), jnp.ones(shape)))

        z3 = forward_pass(params, X, qc, classical, low_rank,
                          is_classifier, rng_key)

        if is_classifier:
            numpyro.sample("Y", dist.Bernoulli(probs=z3), obs=Y)
        else:
            prec_obs = numpyro.sample("prec_obs", dist.Gamma(3.0, 1.0))
            sigma_obs = 1.0 / jnp.sqrt(prec_obs)
            numpyro.sample("Y", dist.Normal(z3, sigma_obs), obs=Y)

    return model
