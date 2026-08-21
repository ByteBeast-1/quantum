"""Phase 3/7 study: how IPE error behaves as a function of precision qubits n.

Produces the two figures that substantiate the method's core premises:
  1. error std shrinks exponentially in n
  2. the error is ZERO-MEAN at every n  (the Bayesian absorption premise)

This is pure substrate characterization -- no MCMC -- so it is cheap and is the
right thing to run when the compute budget is short.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax.numpy as jnp
import jax.random as random

from qbnn.config import FIGS_DIR, RESULTS_DIR, ensure_dir
from qbnn.quantum_computer import Quantum_Computer
from qbnn.plots import plot_noise_vs_qubits


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ns", type=int, nargs="+", default=[4, 5, 6, 7, 8, 9, 10, 11, 12])
    p.add_argument("--trials", type=int, default=1500,
                   help="total IPE calls per n, pooled across pairs")
    p.add_argument("--pairs", type=int, default=32,
                   help="number of random vector pairs to average over")
    p.add_argument("--dim", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    rng = np.random.default_rng(a.seed)

    # IMPORTANT: average over MANY random vector pairs, not one.
    # QPE is exact when the phase omega lands on a grid point and noisiest
    # halfway between two, so any single fixed pair produces a wildly jagged,
    # non-monotone curve in n that says more about that pair's phase alignment
    # than about the estimator. Pooling over pairs measures the estimator.
    pairs = []
    for _ in range(a.pairs):
        u = jnp.asarray(rng.normal(size=a.dim), dtype=jnp.float32)
        v = jnp.asarray(rng.normal(size=a.dim), dtype=jnp.float32)
        pairs.append((u, v, float(jnp.dot(u, v))))

    per_pair_trials = max(1, a.trials // a.pairs)

    stds, biases, rows = [], [], []
    for n in a.ns:
        qc = Quantum_Computer(n=n)
        errs = []
        for i, (u, v, exact) in enumerate(pairs):
            keys = random.split(random.PRNGKey(1234 + 97 * n + i), per_pair_trials)
            est = np.array([float(qc.quantum_inner_product_estimation(k, u, v))
                            for k in keys])
            # normalize by |u||v| so pairs of different magnitude pool fairly
            scale = float(jnp.linalg.norm(u) * jnp.linalg.norm(v))
            errs.append((est - exact) / scale)
        err = np.concatenate(errs)
        std = float(err.std())
        bias = float(err.mean())
        sem = std / np.sqrt(err.size)

        stds.append(std)
        biases.append(bias)
        rows.append({
            "n": n, "std": std, "bias": bias, "sem": sem, "pairs": a.pairs,
            "bias_within_2sem": bool(abs(bias) <= 2 * sem),
            "trials": int(err.size),
        })
        print(f"n={n:2d}  std={std:.5f}  bias={bias:+.5f}  sem={sem:.5f}  "
              f"zero-mean={'YES' if abs(bias) <= 2 * sem else 'no'}")

    ensure_dir(RESULTS_DIR)
    (RESULTS_DIR / "ipe_noise_study.json").write_text(json.dumps(rows, indent=2))

    out = ensure_dir(FIGS_DIR / "study")
    fig = plot_noise_vs_qubits(a.ns, stds, biases, out)
    print(f"\nwrote {fig}")
    print(f"wrote {RESULTS_DIR / 'ipe_noise_study.json'}")

    ratio = stds[0] / stds[-1]
    ideal = 2.0 ** (a.ns[-1] - a.ns[0])
    print(f"\nnoise reduction from n={a.ns[0]} to n={a.ns[-1]}: {ratio:.1f}x "
          f"(ideal 2^dn = {ideal:.0f}x)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
