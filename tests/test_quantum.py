"""Phase 3: quantum substrate verification.

These tests are the scientific credibility of the whole project. They verify
empirically -- not by assertion in a doc -- that:
  * the QPE sampler reproduces the Nielsen & Chuang distribution,
  * IPE error is ZERO-MEAN (the premise of the Bayesian noise-absorption claim),
  * IPE error shrinks with more precision qubits,
  * the custom JVP is an unbiased estimate of the true derivative,
  * reverse-mode AD is genuinely unavailable (hence forward_mode is mandatory).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
import jax.numpy as jnp
import jax.random as random

from qbnn.quantum_computer import Quantum_Computer


def _keys(m, seed=0):
    return random.split(random.PRNGKey(seed), m)


# --------------------------------------------------------------- distribution
def test_phase_estimation_matches_nielsen_chuang():
    """Empirical QPE histogram must match the analytic N&C distribution."""
    n = 4
    qc = Quantum_Computer(n=n)
    two_n = 2 ** n
    omega = 0.3121  # deliberately off-grid

    draws = np.array([float(qc._phase_estimation(k, omega))
                      for k in _keys(20_000, seed=3)])

    iv = np.arange(two_n)
    pv = iv / two_n
    ci = int(np.argmin(np.abs(pv - omega)))
    delta = omega - pv[ci]
    numer = np.sin(np.pi * (two_n * delta - iv)) ** 2
    denom = np.sin(np.pi * (delta - iv / two_n)) ** 2
    analytic = np.roll(numer / (two_n ** 2 * denom), ci)
    analytic /= analytic.sum()

    empirical = np.array([np.mean(np.isclose(draws, v)) for v in pv])

    assert np.isclose(analytic.sum(), 1.0, atol=1e-6)
    # total variation distance between empirical and analytic
    assert 0.5 * np.abs(empirical - analytic).sum() < 0.02


def test_probabilities_are_finite_on_grid():
    """On-grid omega must not produce NaN probabilities (fix B11b)."""
    qc = Quantum_Computer(n=6)
    for amplitude in (0.0, 1.0, 0.5):
        vals = np.array([float(qc.amplitude_estimation(k, amplitude))
                         for k in _keys(64, seed=5)])
        assert np.all(np.isfinite(vals)), f"non-finite output at A={amplitude}"
    # exact amplitudes are on-grid and must be recovered exactly
    exact = np.array([float(qc.amplitude_estimation(k, 1.0)) for k in _keys(32)])
    assert np.allclose(exact, 1.0, atol=1e-5)


# --------------------------------------------------------------- zero mean
@pytest.mark.parametrize("n", [6, 8])
def test_ipe_error_is_zero_mean(n):
    """THE central empirical claim: shot noise has zero mean.

    If this fails, the Bayesian noise-absorption argument collapses.
    """
    qc = Quantum_Computer(n=n)
    u = jnp.array([0.7, -0.2, 0.5, 0.1])
    v = jnp.array([0.3, 0.9, -0.4, 0.2])
    exact = float(jnp.dot(u, v))

    est = np.array([float(qc.quantum_inner_product_estimation(k, u, v))
                    for k in _keys(3000, seed=7)])
    err = est - exact
    sem = err.std() / np.sqrt(err.size)

    # mean error must be within 4 standard errors of zero
    assert abs(err.mean()) < 4 * sem + 1e-6, f"bias={err.mean():.5f} sem={sem:.5f}"


def test_ipe_error_shrinks_with_qubits():
    """Error std must decrease as precision qubits increase.

    Pooled over several random vector pairs on purpose: QPE is EXACT when the
    phase lands on a grid point and noisiest halfway between two, so a single
    fixed pair gives a jagged, non-monotone curve that reflects that pair's
    phase alignment rather than the estimator. A single-pair version of this
    test passes only by luck.
    """
    rng = np.random.default_rng(0)
    pairs = []
    for _ in range(8):
        u = jnp.asarray(rng.normal(size=4), dtype=jnp.float32)
        v = jnp.asarray(rng.normal(size=4), dtype=jnp.float32)
        scale = float(jnp.linalg.norm(u) * jnp.linalg.norm(v))
        pairs.append((u, v, float(jnp.dot(u, v)), scale))

    stds = []
    for n in (4, 6, 8, 10):
        qc = Quantum_Computer(n=n)
        errs = []
        for i, (u, v, exact, scale) in enumerate(pairs):
            est = np.array([float(qc.quantum_inner_product_estimation(k, u, v))
                            for k in _keys(60, seed=11 + i)])
            errs.append((est - exact) / scale)
        stds.append(float(np.std(np.concatenate(errs))))

    assert stds[0] > stds[-1], f"noise did not shrink with n: {stds}"
    assert stds[-1] < 0.06, f"n=10 still too noisy: {stds[-1]}"


def test_high_precision_converges_to_exact_matmul():
    """At large n, quantum matmul must agree with jnp.matmul."""
    qc = Quantum_Computer(n=14)
    A = jnp.array(np.random.default_rng(0).normal(size=(4, 3)), dtype=jnp.float32)
    B = jnp.array(np.random.default_rng(1).normal(size=(3, 2)), dtype=jnp.float32)

    q = np.asarray(qc.matrix_matrix_product(random.PRNGKey(0), A, B))
    c = np.asarray(jnp.matmul(A, B))
    assert np.allclose(q, c, atol=0.02), f"max dev {np.max(np.abs(q - c))}"


# --------------------------------------------------------------- gradients
def test_custom_jvp_is_unbiased():
    """Forward-mode JVP must be an unbiased estimate of d<u,v> = <v,du> + <u,dv>."""
    qc = Quantum_Computer(n=10)
    u = jnp.array([0.7, -0.2, 0.5, 0.1])
    v = jnp.array([0.3, 0.9, -0.4, 0.2])
    du = jnp.array([0.1, 0.0, -0.3, 0.2])
    dv = jnp.array([-0.2, 0.4, 0.1, 0.0])
    truth = float(jnp.dot(v, du) + jnp.dot(u, dv))

    tangents = []
    for k in _keys(400, seed=13):
        f = lambda a, b: qc.quantum_inner_product_estimation(k, a, b)
        _, t = jax.jvp(f, (u, v), (du, dv))
        tangents.append(float(t))
    tangents = np.array(tangents)
    sem = tangents.std() / np.sqrt(tangents.size)

    assert abs(tangents.mean() - truth) < 4 * sem + 0.01, \
        f"JVP bias: got {tangents.mean():.4f} want {truth:.4f} (sem {sem:.4f})"


def test_reverse_mode_is_unavailable():
    """Documents WHY forward_mode_differentiation=True is mandatory in NUTS."""
    qc = Quantum_Computer(n=6)
    u = jnp.array([1.0, 2.0])
    v = jnp.array([0.5, -1.0])
    f = lambda a: qc.quantum_inner_product_estimation(random.PRNGKey(0), a, v)
    with pytest.raises(Exception):
        jax.grad(f)(u)


# --------------------------------------------------------------- edge cases
def test_zero_vector_gives_zero():
    qc = Quantum_Computer(n=6)
    out = float(qc.quantum_inner_product_estimation(
        random.PRNGKey(0), jnp.array([1.0, 2.0, 3.0]), jnp.zeros(3)))
    assert np.isfinite(out) and abs(out) < 1e-6


def test_single_element_vector():
    qc = Quantum_Computer(n=8)
    out = float(qc.quantum_inner_product_estimation(
        random.PRNGKey(0), jnp.array([2.0]), jnp.array([3.0])))
    assert np.isfinite(out) and abs(out - 6.0) < 0.5


def test_rejects_invalid_qubit_count():
    with pytest.raises(ValueError):
        Quantum_Computer(n=0)


def test_matvec_shape_contract():
    qc = Quantum_Computer(n=6)
    A = jnp.ones((5, 3))
    x = jnp.ones(3)
    assert qc.matrix_vector_product(random.PRNGKey(0), A, x).shape == (5,)
