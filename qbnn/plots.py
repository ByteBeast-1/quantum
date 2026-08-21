"""L7: Figure builders.

All figures are theme-neutral, publication-oriented, and saved as both PDF
(for LaTeX) and PNG (for slides).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import FIGS_DIR, ensure_dir

C_CLASSICAL = "#2b6cb0"
C_QUANTUM = "#c05621"
C_BAND = "#c05621"
C_TRUTH = "#22543d"


def _save(fig, out_dir: Path, name: str) -> Path:
    ensure_dir(out_dir)
    pdf = out_dir / f"{name}.pdf"
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return pdf


def plot_predictions_with_ci(x, y_true, mean, lower, upper, title: str,
                             out_dir: Path, name: str) -> Path:
    """Ground truth vs posterior mean with a 95% credible band."""
    order = np.argsort(np.asarray(x).reshape(-1))
    x = np.asarray(x).reshape(-1)[order]
    y_true = np.asarray(y_true).reshape(-1)[order]
    mean = np.asarray(mean).reshape(-1)[order]
    lower = np.asarray(lower).reshape(-1)[order]
    upper = np.asarray(upper).reshape(-1)[order]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.fill_between(x, lower, upper, color=C_BAND, alpha=0.22,
                    label="95% credible interval")
    ax.plot(x, mean, color=C_QUANTUM, lw=2, label="posterior mean")
    ax.scatter(x, y_true, s=16, color=C_TRUTH, zorder=3, label="ground truth")
    ax.set_xlabel("input")
    ax.set_ylabel("target")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.2)
    return _save(fig, out_dir, name)


def plot_noise_vs_qubits(ns: List[int], stds: List[float], bias: List[float],
                         out_dir: Path, name: str = "ipe_noise_vs_qubits") -> Path:
    """IPE error std and bias against precision qubits n.

    This is the figure that substantiates the two claims the method rests on:
    error shrinks with n, and the bias stays at zero.
    """
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.semilogy(ns, stds, "o-", color=C_QUANTUM, lw=2, label="error std")
    ref = stds[0] * (2.0 ** (np.array(ns[0]) - np.array(ns, dtype=float)))
    ax.semilogy(ns, ref, "--", color="gray", lw=1.2, label=r"$2^{-n}$ reference")
    ax.set_xlabel("precision qubits $n$")
    ax.set_ylabel("IPE error std (log scale)")
    ax.set_title("Quantum shot noise shrinks exponentially in $n$")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.2, which="both")

    ax2 = ax.twinx()
    ax2.plot(ns, bias, "s:", color=C_CLASSICAL, lw=1.4, ms=4, label="mean error (bias)")
    ax2.axhline(0.0, color=C_CLASSICAL, lw=0.8, alpha=0.5)
    ax2.set_ylabel("mean error (bias)", color=C_CLASSICAL)
    ax2.tick_params(axis="y", labelcolor=C_CLASSICAL)
    lim = max(1e-3, float(np.max(np.abs(bias))) * 3)
    ax2.set_ylim(-lim, lim)
    return _save(fig, out_dir, name)


def plot_metric_vs_qubits(ns: List[int], values: List[float], metric: str,
                          classical_ref: Optional[float], out_dir: Path,
                          name: str) -> Path:
    """A test metric against precision qubits, with the classical ceiling."""
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(ns, values, "o-", color=C_QUANTUM, lw=2, label="quantum")
    if classical_ref is not None:
        ax.axhline(classical_ref, color=C_CLASSICAL, ls="--", lw=1.6,
                   label="classical (exact) baseline")
    ax.set_xlabel("precision qubits $n$")
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} vs quantum precision")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.2)
    return _save(fig, out_dir, name)


def plot_baseline_bars(labels: List[str], values: List[float], metric: str,
                       out_dir: Path, name: str,
                       errors: Optional[List[float]] = None) -> Path:
    """Baseline-grid comparison bar chart."""
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    colors = [C_CLASSICAL if l.startswith("ci") else C_QUANTUM for l in labels]
    ax.bar(labels, values, yerr=errors, color=colors, alpha=0.85,
           capsize=4, edgecolor="black", linewidth=0.6)
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} across the baseline grid")
    ax.grid(alpha=0.2, axis="y")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    return _save(fig, out_dir, name)


def plot_uncertainty_decomposition(parts: Dict[str, float], out_dir: Path,
                                   name: str = "uncertainty_decomposition") -> Path:
    """Epistemic vs aleatoric vs quantum shot noise.

    The third bar is what makes this project's uncertainty story different from
    a classical BNN's.
    """
    order = ["epistemic", "aleatoric", "quantum_shot"]
    labels, values = [], []
    for k in order:
        if k in parts:
            labels.append(k.replace("_", " "))
            values.append(parts[k])

    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.bar(labels, values, color=[C_CLASSICAL, "#6b46c1", C_QUANTUM][:len(values)],
           alpha=0.85, edgecolor="black", linewidth=0.6)
    ax.set_ylabel("mean predictive std")
    ax.set_title("Where the predictive uncertainty comes from")
    ax.grid(alpha=0.2, axis="y")
    return _save(fig, out_dir, name)


def plot_calibration(y_true, mean, std, out_dir: Path,
                     name: str = "calibration") -> Path:
    """Reliability diagram: nominal vs empirical credible-interval coverage."""
    y = np.asarray(y_true).reshape(-1)
    m = np.asarray(mean).reshape(-1)
    s = np.maximum(np.asarray(std).reshape(-1), 1e-9)

    from scipy.stats import norm
    nominal = np.linspace(0.05, 0.95, 19)
    empirical = []
    for q in nominal:
        z = norm.ppf(0.5 + q / 2)
        empirical.append(np.mean(np.abs(y - m) <= z * s))

    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1.2, label="perfect calibration")
    ax.plot(nominal, empirical, "o-", color=C_QUANTUM, lw=2, label="observed")
    ax.set_xlabel("nominal coverage")
    ax.set_ylabel("empirical coverage")
    ax.set_title("Calibration of the posterior predictive")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.2)
    ax.set_aspect("equal")
    return _save(fig, out_dir, name)


def plot_runtime_comparison(labels: List[str], seconds: List[float],
                            out_dir: Path, name: str = "runtime") -> Path:
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    colors = [C_CLASSICAL if l.startswith("ci") else C_QUANTUM for l in labels]
    ax.bar(labels, seconds, color=colors, alpha=0.85, edgecolor="black", linewidth=0.6)
    ax.set_ylabel("wall-clock seconds")
    ax.set_title("Cost of each configuration")
    ax.grid(alpha=0.2, axis="y")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    return _save(fig, out_dir, name)
