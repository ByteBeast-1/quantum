"""Build, draw, and validate the gate-level IPE circuit.

Two jobs:
  1. Draw the actual circuit (full + decomposed) for the report and slides.
  2. Cross-validate: show that the fast statistical simulator used everywhere
     else in this project reproduces the REAL circuit's output distribution.

Job 2 is the important one. Everything in this repo rests on the claim that
sampling the Nielsen-Chuang distribution is equivalent to running the circuit.
Until now that was an assumption; this makes it a measurement.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import jax.random as random

from qbnn.config import FIGS_DIR, RESULTS_DIR, ensure_dir
from qbnn.circuit import (build_ipe_circuit, build_A, run_ipe_circuit,
                          exact_amplitude, n_data_qubits)
from qbnn.quantum_computer import Quantum_Computer


def draw_circuits(u, v, n_precision: int, out: Path) -> None:
    """Save circuit diagrams: top-level structure and the A operator."""
    qc = build_ipe_circuit(u, v, n_precision=n_precision, measure=True)

    fig = qc.draw(output="mpl", fold=28, style={"name": "bw"})
    fig.savefig(out / "ipe_circuit.pdf", bbox_inches="tight")
    fig.savefig(out / "ipe_circuit.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    A, m = build_A(u, v)
    figA = A.decompose().draw(output="mpl", fold=28, style={"name": "bw"})
    figA.savefig(out / "ipe_operator_A.pdf", bbox_inches="tight")
    figA.savefig(out / "ipe_operator_A.png", dpi=170, bbox_inches="tight")
    plt.close(figA)

    # explicit UTF-8: the box-drawing characters in the text diagram are not
    # representable in the Windows default cp1252 codepage
    (out / "ipe_circuit.txt").write_text(
        str(qc.draw(output="text", fold=110)), encoding="utf-8")

    print(f"circuit: {qc.num_qubits} qubits "
          f"({n_precision} precision + 1 ancilla + {m} data), depth {qc.depth()}")
    print(f"wrote {out / 'ipe_circuit.pdf'}")
    print(f"wrote {out / 'ipe_operator_A.pdf'}")


def validate(u, v, ns, shots: int, out: Path) -> list:
    """Compare the gate-level circuit against the statistical simulator."""
    a_true = exact_amplitude(u, v)
    rows = []

    print(f"\ntarget amplitude a = (1 + <u,v>)/2 = {a_true:.5f}")
    print(f"{'n':>2} {'E[a] circuit':>13} {'E[a] sim':>10} "
          f"{'sd circ':>9} {'sd sim':>8} {'TV dist':>9} {'depth':>7}")
    print("-" * 64)

    for n in ns:
        r = run_ipe_circuit(u, v, n_precision=n, shots=shots, seed=11)
        grid = np.arange(2 ** n) / 2 ** n
        amps = np.sin(np.pi * grid) ** 2

        circ_a = np.concatenate(
            [np.full(c, amps[y]) for y, c in r["counts"].items()])

        qc = Quantum_Computer(n=n)
        keys = random.split(random.PRNGKey(3), shots)
        sim_a = np.array([float(qc.amplitude_estimation(k, a_true)) for k in keys])

        # bin by the OBSERVABLE amplitude: QAE returns both y and 2^n - y,
        # which decode to the same a_hat, so binning on y would create a
        # spurious mismatch that says nothing about the physics.
        levels = np.unique(np.round(amps, 10))

        def hist(x):
            h = np.zeros(len(levels))
            for val in x:
                h[np.argmin(np.abs(levels - val))] += 1
            return h / h.sum()

        hc, hs = hist(circ_a), hist(sim_a)
        tv = float(0.5 * np.abs(hc - hs).sum())

        rows.append({
            "n": n, "a_true": a_true,
            "circuit_mean": float(circ_a.mean()), "sim_mean": float(sim_a.mean()),
            "circuit_std": float(circ_a.std()), "sim_std": float(sim_a.std()),
            "tv_distance": tv, "depth": int(r["depth"]),
            "num_qubits": int(r["num_qubits"]), "shots": shots,
        })
        print(f"{n:>2} {circ_a.mean():>13.4f} {sim_a.mean():>10.4f} "
              f"{circ_a.std():>9.4f} {sim_a.std():>8.4f} {tv:>9.4f} "
              f"{r['depth']:>7}")

    # figure: distributions side by side at the largest n
    n = ns[-1]
    r = run_ipe_circuit(u, v, n_precision=n, shots=shots, seed=11)
    grid = np.arange(2 ** n) / 2 ** n
    amps = np.sin(np.pi * grid) ** 2
    circ_a = np.concatenate([np.full(c, amps[y]) for y, c in r["counts"].items()])
    qcs = Quantum_Computer(n=n)
    keys = random.split(random.PRNGKey(3), shots)
    sim_a = np.array([float(qcs.amplitude_estimation(k, a_true)) for k in keys])

    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    bins = np.linspace(0, 1, 2 ** n + 1)
    ax.hist(circ_a, bins=bins, alpha=0.55, label="gate-level circuit (Qiskit Aer)",
            color="#0F7A87", density=True)
    ax.hist(sim_a, bins=bins, alpha=0.55, label="statistical simulator (this project)",
            color="#A85A11", density=True)
    ax.axvline(a_true, color="black", ls="--", lw=1.4, label=f"exact a = {a_true:.3f}")
    ax.set_xlabel(r"estimated amplitude $\hat{a}$")
    ax.set_ylabel("density")
    ax.set_title(f"Circuit vs simulator output distribution (n = {n})")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.2)
    fig.savefig(out / "circuit_vs_simulator.pdf", bbox_inches="tight")
    fig.savefig(out / "circuit_vs_simulator.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nwrote {out / 'circuit_vs_simulator.pdf'}")
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ns", type=int, nargs="+", default=[3, 4, 5, 6])
    p.add_argument("--shots", type=int, default=4000)
    p.add_argument("--draw_n", type=int, default=4)
    p.add_argument("--dim", type=int, default=4)
    a = p.parse_args(argv)

    rng = np.random.default_rng(0)
    u = rng.normal(size=a.dim)
    v = rng.normal(size=a.dim)

    out = ensure_dir(FIGS_DIR / "circuit")
    print(f"vector dimension D = {a.dim}  ->  {n_data_qubits(a.dim)} data qubits "
          f"(depends on FEATURES, not dataset rows)")
    draw_circuits(u, v, a.draw_n, out)

    rows = validate(u, v, a.ns, a.shots, out)
    ensure_dir(RESULTS_DIR)
    (RESULTS_DIR / "circuit_validation.json").write_text(json.dumps(rows, indent=2))
    print(f"wrote {RESULTS_DIR / 'circuit_validation.json'}")

    worst = max(r["tv_distance"] for r in rows)
    print(f"\nworst total-variation distance across n: {worst:.4f}")
    print("-> the statistical simulator reproduces the real circuit's distribution"
          if worst < 0.05 else "-> MISMATCH: investigate before trusting the simulator")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
