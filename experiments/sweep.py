"""Phase 7: baseline grid and ablation sweeps.

The baseline grid is the defense table -- it isolates where quantum noise enters
(training vs prediction) and what low-rank factorization costs on its own.

Every run is resumable, and results are aggregated into results/results.csv plus
a LaTeX table for the deck.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qbnn.config import RunConfig, RESULTS_DIR, ensure_dir
from qbnn.runner import run, disk_free_gb


BASELINE_GRID = [
    # (classical_inference, classical_predict, low_rank, note)
    (True,  True,  False, "classical BNN, full rank -- exactness ceiling"),
    (True,  True,  True,  "classical BNN, low rank -- cost of factorization alone"),
    (True,  False, True,  "classical train, quantum predict -- noise at inference only"),
    (False, True,  True,  "quantum train, classical predict -- noise in training only"),
    (False, False, True,  "FULL QUANTUM -- the proposed system"),
]


def run_baseline_grid(base: RunConfig, verbose: bool = True) -> List[Dict]:
    results = []
    for ci, cp, lr, note in BASELINE_GRID:
        cfg = RunConfig(**{**base.__dict__,
                           "classical_inference": ci,
                           "classical_predict": cp,
                           "low_rank": lr})
        print(f"\n{'=' * 72}\n{cfg.label}  --  {note}\n{'=' * 72}")
        try:
            r = run(cfg, verbose=verbose)
            r["note"] = note
            results.append(r)
        except Exception as e:
            print(f"[FAILED] {cfg.label}: {e}")
            traceback.print_exc()
            results.append({"run_id": cfg.run_id, "label": cfg.label,
                            "note": note, "error": str(e)})
    return results


def run_qubit_sweep(base: RunConfig, ns: List[int], verbose: bool = True) -> List[Dict]:
    """Ablation over precision qubits, holding everything else fixed."""
    results = []
    for n in ns:
        cfg = RunConfig(**{**base.__dict__, "n_qubits": n,
                           "classical_inference": base.classical_inference,
                           "classical_predict": False})
        print(f"\n--- n_qubits = {n} ---")
        try:
            results.append(run(cfg, verbose=verbose))
        except Exception as e:
            print(f"[FAILED] n={n}: {e}")
            results.append({"n_qubits": n, "error": str(e)})
    return results


def write_outputs(results: List[Dict], name: str) -> None:
    ensure_dir(RESULTS_DIR)
    (RESULTS_DIR / f"{name}.json").write_text(json.dumps(results, indent=2, default=str))

    ok = [r for r in results if "error" not in r]
    if not ok:
        print("no successful runs to tabulate")
        return

    cols = ["label", "dataset", "num_hidden", "n_qubits", "low_rank",
            "rmse", "test_log_likelihood", "coverage95", "interval_width95",
            "crps", "total_time_s", "diag_divergences", "note"]
    csv_path = RESULTS_DIR / f"{name}.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in ok:
            w.writerow(r)

    # LaTeX table for the deck
    tex = [r"\begin{tabular}{lrrrrr}", r"\toprule",
           r"Configuration & RMSE & Test LL & Cov.95 & Width & Time (s) \\",
           r"\midrule"]
    for r in ok:
        tex.append(
            f"{r.get('label','?').replace('_', r'\_')} & "
            f"{r.get('rmse', float('nan')):.3f} & "
            f"{r.get('test_log_likelihood', float('nan')):.3f} & "
            f"{r.get('coverage95', float('nan')):.2f} & "
            f"{r.get('interval_width95', float('nan')):.3f} & "
            f"{r.get('total_time_s', float('nan')):.0f} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (RESULTS_DIR / f"{name}.tex").write_text("\n".join(tex))

    print(f"\nwrote {csv_path}")
    print(f"wrote {RESULTS_DIR / f'{name}.tex'}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["baseline", "qubits"], default="baseline")
    p.add_argument("--dataset", default="synthetic_reg")
    p.add_argument("-s", "--split", type=int, default=0)
    p.add_argument("--num_hidden", type=int, default=5)
    p.add_argument("-n", "--n_qubits", type=int, default=8)
    p.add_argument("--ns", type=int, nargs="+", default=[4, 6, 8, 10])
    p.add_argument("--num_warmup", type=int, default=50)
    p.add_argument("--num_samples", type=int, default=100)
    p.add_argument("--max_train", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default=None)
    a = p.parse_args(argv)

    print(f"disk free: {disk_free_gb():.1f} GB")

    base = RunConfig(
        dataset=a.dataset, split=a.split, num_hidden=a.num_hidden,
        n_qubits=a.n_qubits, num_warmup=a.num_warmup,
        num_samples=a.num_samples, max_train=a.max_train, seed=a.seed,
        classical_inference=True, classical_predict=True, low_rank=True,
    )

    t0 = time.time()
    if a.mode == "baseline":
        results = run_baseline_grid(base)
        name = a.name or f"baseline_{a.dataset}_h{a.num_hidden}_n{a.n_qubits}"
    else:
        base.classical_inference = True   # qubit sweep varies prediction noise
        results = run_qubit_sweep(base, a.ns)
        name = a.name or f"qubits_{a.dataset}_h{a.num_hidden}"

    write_outputs(results, name)
    print(f"\ntotal sweep time: {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
