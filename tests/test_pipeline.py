"""Phase 2/4/6/7 verification: data, model, prediction, metrics.

Deliberately classical-only so the suite stays fast. The quantum substrate has
its own suite in test_quantum.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax.numpy as jnp

from qbnn.config import RunConfig, DATASETS
from qbnn.data import load_uci, make_synthetic_regression, make_synthetic_classification
from qbnn.model import rank_for, weight_site_names, compression_ratio, forward_pass
from qbnn.quantum_computer import Quantum_Computer
from qbnn import metrics as M


# ------------------------------------------------------------------ config
def test_run_id_is_deterministic_and_config_sensitive():
    a = RunConfig(dataset="boston", num_hidden=5)
    b = RunConfig(dataset="boston", num_hidden=5)
    c = RunConfig(dataset="boston", num_hidden=6)
    assert a.run_id == b.run_id
    assert a.run_id != c.run_id


def test_label_encodes_configuration():
    assert RunConfig(classical_inference=True, classical_predict=True,
                     low_rank=True).label == "cicp_lr"
    assert RunConfig(classical_inference=False, classical_predict=False,
                     low_rank=False, n_qubits=8).label == "qiqp_n8_fr"


# ------------------------------------------------------------------ data
@pytest.mark.parametrize("name", DATASETS)
def test_all_uci_datasets_load(name):
    ds = load_uci(name, split=0)
    assert ds.N_train > 0 and ds.N_test > 0 and ds.D_X > 0
    assert np.all(np.isfinite(ds.X_train)) and np.all(np.isfinite(ds.X_test))
    assert ds.Y_test.shape[0] == ds.N_test


def test_normalization_uses_train_statistics_only():
    """Train set must be standardized; test set must NOT be forced to zero mean."""
    ds = load_uci("boston", split=0)
    assert np.allclose(ds.X_train.mean(0), 0, atol=1e-4)
    assert np.allclose(ds.X_train.std(0), 1, atol=1e-4)
    # If test statistics had leaked in, the test mean would also be ~0 exactly.
    assert not np.allclose(ds.X_test.mean(0), 0, atol=1e-6)


def test_denormalize_round_trips():
    ds = make_synthetic_regression(seed=0)
    y = np.array([[0.5], [-1.25]], dtype="float32")
    back = ds.denormalize(y)
    assert np.allclose((back - ds.Y_mean) / ds.Y_std, y, atol=1e-5)


# ------------------------------------------------------------------ model
def test_rank_formula():
    assert rank_for(5) == 3      # floor(log2(10))
    assert rank_for(50) == 6     # floor(log2(100))
    assert rank_for(1) >= 1      # guarded


def test_weight_site_names_track_parameterization():
    """Regression test for defect B4.

    Prediction used to hardcode w1/w2/w3, so a low-rank posterior raised
    KeyError and the headline configuration could never complete.
    """
    assert weight_site_names(False) == ["w1", "w2", "w3"]
    assert weight_site_names(True) == [
        "w1_U", "w1_V", "w2_U", "w2_V", "w3_U", "w3_V"]


def test_compression_ratio_is_reported_honestly():
    """Low rank does NOT compress at small D_H -- verify we report that."""
    small = compression_ratio(D_X=3, D_H=5, D_Y=1, r=rank_for(5))
    large = compression_ratio(D_X=13, D_H=200, D_Y=1, r=rank_for(200))
    assert small > 1.0, "expected low-rank to be LARGER at tiny D_H"
    assert large < 1.0, "expected genuine compression at large D_H"


def test_forward_pass_shapes_low_and_full_rank():
    qc = Quantum_Computer(n=8)
    X = jnp.ones((7, 3))
    D_H, r = 5, rank_for(5)

    lr_params = {
        "w1_U": jnp.ones((3, r)), "w1_V": jnp.ones((r, D_H)),
        "w2_U": jnp.ones((D_H, r)), "w2_V": jnp.ones((r, D_H)),
        "w3_U": jnp.ones((D_H, r)), "w3_V": jnp.ones((r, 1)),
    }
    out = forward_pass(lr_params, X, qc, True, True, False, jnp.zeros(2, dtype=jnp.uint32))
    assert out.shape == (7, 1)

    fr_params = {"w1": jnp.ones((3, D_H)), "w2": jnp.ones((D_H, D_H)),
                 "w3": jnp.ones((D_H, 1))}
    out = forward_pass(fr_params, X, qc, True, False, False, jnp.zeros(2, dtype=jnp.uint32))
    assert out.shape == (7, 1)


def test_classifier_output_is_a_probability():
    qc = Quantum_Computer(n=8)
    X = jnp.asarray(np.random.default_rng(0).normal(size=(6, 2)), dtype=jnp.float32)
    params = {"w1": jnp.ones((2, 4)), "w2": jnp.ones((4, 4)), "w3": jnp.ones((4, 1))}
    out = forward_pass(params, X, qc, True, False, True, jnp.zeros(2, dtype=jnp.uint32))
    assert np.all((np.asarray(out) >= 0) & (np.asarray(out) <= 1))


# ------------------------------------------------------------------ metrics
def test_rmse_is_zero_for_perfect_prediction():
    y = np.array([1.0, 2.0, 3.0])
    assert M.rmse(y, y) == pytest.approx(0.0)


def test_log_likelihood_prefers_the_correct_mean():
    y = np.zeros(50)
    good = M.test_log_likelihood(y, np.zeros((20, 50)), np.full(20, 1.0))
    bad = M.test_log_likelihood(y, np.full((20, 50), 3.0), np.full(20, 1.0))
    assert good > bad


def test_log_likelihood_matches_closed_form_single_sample():
    """One posterior sample reduces to a plain Gaussian log density."""
    y = np.array([0.5])
    latent = np.array([[0.0]])
    sigma = np.array([2.0])
    expected = -0.5 * np.log(2 * np.pi) - np.log(2.0) - 0.5 * (0.25 / 4.0)
    assert M.test_log_likelihood(y, latent, sigma) == pytest.approx(expected, rel=1e-6)


def test_coverage_counts_points_inside_the_band():
    y = np.array([0.0, 5.0, 1.0])
    lo = np.array([-1.0, -1.0, -1.0])
    hi = np.array([1.0, 1.0, 1.0])
    assert M.coverage(y, lo, hi) == pytest.approx(2 / 3)


def test_crps_rewards_a_sharp_correct_forecast():
    y = np.zeros(4)
    sharp = np.random.default_rng(0).normal(0, 0.1, size=(200, 4))
    diffuse = np.random.default_rng(1).normal(0, 3.0, size=(200, 4))
    assert M.crps(y, sharp) < M.crps(y, diffuse)


def test_classification_metrics_on_a_perfect_classifier():
    y = np.array([0.0, 0.0, 1.0, 1.0])
    probs = np.tile(np.array([0.01, 0.02, 0.98, 0.99]), (5, 1))
    m = M.classification_metrics(y, probs)
    assert m["accuracy"] == pytest.approx(1.0)
    assert m["roc_auc"] == pytest.approx(1.0)
    assert m["brier"] < 0.01


def test_synthetic_classification_is_balanced_enough_to_score():
    ds = make_synthetic_classification(seed=0)
    frac = float(np.mean(ds.Y_train))
    assert 0.15 < frac < 0.85, f"degenerate class balance: {frac}"
