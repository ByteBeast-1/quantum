"""L7: Evaluation metrics (defect B6 -- none of this existed before).

All metrics operate in ORIGINAL (denormalized) units so numbers are comparable
with the paper and interpretable in the problem's own scale.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.special import logsumexp


def rmse(y_true: np.ndarray, y_pred_mean: np.ndarray) -> float:
    y_true = np.asarray(y_true).reshape(-1)
    y_pred_mean = np.asarray(y_pred_mean).reshape(-1)
    return float(np.sqrt(np.mean((y_true - y_pred_mean) ** 2)))


def test_log_likelihood(y_true: np.ndarray, latent: np.ndarray,
                        sigma_obs: np.ndarray) -> float:
    """Mean per-point log p(y | x, D) under the posterior mixture.

    log (1/S) sum_s N(y | f_s(x), sigma_s), computed with logsumexp for
    stability. This is the standard UCI BNN metric the paper reports.
    """
    y = np.asarray(y_true).reshape(1, -1)          # (1, N)
    f = np.asarray(latent)                          # (S, N)
    s = np.asarray(sigma_obs).reshape(-1, 1)        # (S, 1)
    S = f.shape[0]

    ll = -0.5 * np.log(2 * np.pi) - np.log(s) - 0.5 * ((y - f) / s) ** 2
    return float(np.mean(logsumexp(ll, axis=0) - np.log(S)))


def coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """PICP: fraction of test points inside the interval. Target 0.95."""
    y = np.asarray(y_true).reshape(-1)
    return float(np.mean((y >= np.asarray(lower).reshape(-1)) &
                         (y <= np.asarray(upper).reshape(-1))))


def interval_width(lower: np.ndarray, upper: np.ndarray) -> float:
    return float(np.mean(np.asarray(upper).reshape(-1) -
                         np.asarray(lower).reshape(-1)))


def crps(y_true: np.ndarray, draws: np.ndarray) -> float:
    """Continuous Ranked Probability Score, sample-based estimator.

    CRPS = E|X - y| - 0.5 E|X - X'|  (lower is better; proper scoring rule).
    Uses the sorted-sample form so cost is O(S log S) rather than O(S^2).
    """
    y = np.asarray(y_true).reshape(-1)
    d = np.asarray(draws)
    S, N = d.shape
    out = np.empty(N)
    for i in range(N):
        x = np.sort(d[:, i])
        term1 = np.mean(np.abs(x - y[i]))
        # E|X - X'| via the order-statistics identity
        w = np.arange(1, S + 1)
        term2 = 2.0 * np.sum((2 * w - S - 1) * x) / (S * S)
        out[i] = term1 - 0.5 * term2
    return float(np.mean(out))


def regression_metrics(y_true, summary: Dict, sigma_obs: np.ndarray,
                       Y_std: float) -> Dict[str, float]:
    """Full regression metric bundle, in original units."""
    return {
        "rmse": rmse(y_true, summary["mean"]),
        "test_log_likelihood": test_log_likelihood(
            y_true, summary["latent"], np.asarray(sigma_obs) * Y_std),
        "coverage95": coverage(y_true, summary["lower95"], summary["upper95"]),
        "interval_width95": interval_width(summary["lower95"], summary["upper95"]),
        "crps": crps(y_true, summary["draws"]),
        "mean_std_epistemic": float(np.mean(summary["std_epistemic"])),
        "mean_std_total": float(np.mean(summary["std_total"])),
    }


def classification_metrics(y_true, probs: np.ndarray) -> Dict[str, float]:
    """Accuracy / AUC / Brier / NLL from posterior-mean probabilities."""
    y = np.asarray(y_true).reshape(-1)
    p = np.clip(np.asarray(probs).mean(axis=0).reshape(-1), 1e-7, 1 - 1e-7)

    acc = float(np.mean((p > 0.5) == (y > 0.5)))
    brier = float(np.mean((p - y) ** 2))
    nll = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    # AUC via rank statistic (no sklearn dependency).
    order = np.argsort(p)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(p) + 1)
    n_pos, n_neg = float(np.sum(y > 0.5)), float(np.sum(y <= 0.5))
    if n_pos == 0 or n_neg == 0:
        auc = float("nan")
    else:
        auc = float((np.sum(ranks[y > 0.5]) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))

    return {"accuracy": acc, "roc_auc": auc, "brier": brier, "nll": nll}
