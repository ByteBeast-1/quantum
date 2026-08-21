"""Phase 8: collect every completed run into tables and figures.

Scans runs/ for metrics.json files, aggregates them, and emits:
  results/all_runs.csv        one row per run
  results/summary.tex         LaTeX table for the deck
  figs/report/*.pdf|.png      comparison figures
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qbnn.config import RUNS_DIR, RESULTS_DIR, FIGS_DIR, RunConfig, ensure_dir
from qbnn.slides import write_slides
from qbnn.plots import (plot_baseline_bars, plot_predictions_with_ci,
                        plot_calibration, plot_runtime_comparison,
                        plot_uncertainty_decomposition)


def collect() -> List[Dict]:
    rows = []
    if not RUNS_DIR.exists():
        return rows
    for d in sorted(RUNS_DIR.iterdir()):
        f = d / "metrics.json"
        if not f.is_dir() and f.exists():
            try:
                r = json.loads(f.read_text())
                r["_dir"] = d.name
                rows.append(r)
            except Exception as e:
                print(f"[skip] {d.name}: {e}")
    return rows


COLS = ["label", "dataset", "num_hidden", "n_qubits", "low_rank",
        "rmse", "test_log_likelihood", "coverage95", "interval_width95",
        "crps", "mean_std_epistemic", "accuracy", "roc_auc",
        "diag_wall_time_s", "total_time_s", "diag_divergences",
        "diag_compression_ratio", "num_warmup", "num_samples", "seed", "_dir"]


def write_csv(rows: List[Dict]) -> Path:
    ensure_dir(RESULTS_DIR)
    p = RESULTS_DIR / "all_runs.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return p


def write_tex(rows: List[Dict]) -> Path:
    reg = [r for r in rows if "rmse" in r]
    reg.sort(key=lambda r: (r.get("dataset", ""), r.get("label", "")))
    lines = [r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"Dataset & Config & RMSE & Test LL & Cov.95 & $\sigma_{ep}$ & Time (s) \\",
             r"\midrule"]
    eol = r" \\"
    for r in reg:
        label = str(r.get("label", "?")).replace("_", r"\_")
        dsname = str(r.get("dataset", "?")).replace("_", r"\_")
        lines.append(
            f"{dsname} & {label} & "
            f"{r.get('rmse', float('nan')):.4f} & "
            f"{r.get('test_log_likelihood', float('nan')):.3f} & "
            f"{r.get('coverage95', float('nan')):.2f} & "
            f"{r.get('mean_std_epistemic', float('nan')):.4f} & "
            f"{r.get('total_time_s', float('nan')):.0f}" + eol)
    lines += [r"\bottomrule", r"\end{tabular}"]
    ensure_dir(RESULTS_DIR)
    p = RESULTS_DIR / "summary.tex"
    p.write_text("\n".join(lines))
    return p


def make_figures(rows: List[Dict]) -> List[Path]:
    out = ensure_dir(FIGS_DIR / "report")
    made = []

    reg = [r for r in rows if "rmse" in r and np.isfinite(r.get("rmse", np.nan))]
    if not reg:
        return made

    # group by dataset so we compare like with like
    datasets = sorted({r["dataset"] for r in reg})
    for dsname in datasets:
        grp = [r for r in reg if r["dataset"] == dsname]
        if len(grp) < 2:
            continue
        grp.sort(key=lambda r: r["label"])
        labels = [r["label"] for r in grp]

        made.append(plot_baseline_bars(
            labels, [r["rmse"] for r in grp], "RMSE", out, f"rmse_{dsname}"))
        made.append(plot_baseline_bars(
            labels, [r["mean_std_epistemic"] for r in grp],
            "mean epistemic std", out, f"epistemic_{dsname}"))
        made.append(plot_runtime_comparison(
            labels, [r.get("total_time_s", 0.0) for r in grp], out,
            f"runtime_{dsname}"))

    # per-run prediction + calibration plots where the arrays are on disk
    for r in reg:
        d = RUNS_DIR / r["_dir"]
        mean_f, std_f = d / "pred_mean.npy", d / "pred_std.npy"
        if not (mean_f.exists() and std_f.exists()):
            continue
        try:
            cfg = RunConfig.load(d)
            from qbnn.runner import get_dataset
            ds = get_dataset(cfg)
            mean = np.load(mean_f)
            std = np.load(std_f)
            y = np.asarray(ds.Y_test).reshape(-1)
            if y.shape[0] != mean.shape[0]:
                continue

            made.append(plot_calibration(y, mean, std, out, f"calibration_{r['_dir'][:40]}"))

            if ds.D_X <= 3:      # 1-D style problems can show the classic CI plot
                x = np.asarray(ds.X_test)[:, 1] if ds.D_X > 1 else np.asarray(ds.X_test)[:, 0]
                made.append(plot_predictions_with_ci(
                    x, y, mean, mean - 1.96 * std, mean + 1.96 * std,
                    f"{r['dataset']}  ·  {r['label']}", out,
                    f"ci_{r['_dir'][:40]}"))
        except Exception as e:
            print(f"[fig skip] {r['_dir']}: {e}")

    # uncertainty decomposition, where it was computed
    for r in rows:
        if isinstance(r.get("uncertainty"), dict):
            made.append(plot_uncertainty_decomposition(
                r["uncertainty"], out, f"uncertainty_{r['_dir'][:40]}"))

    return [m for m in made if m]


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--no-figures", action="store_true")
    a = p.parse_args(argv)

    rows = collect()
    print(f"collected {len(rows)} completed runs")
    if not rows:
        print("nothing to report yet")
        return 0

    print(f"wrote {write_csv(rows)}")
    print(f"wrote {write_tex(rows)}")
    print(f"wrote {write_slides(rows)}")

    if not a.no_figures:
        figs = make_figures(rows)
        for f in figs:
            print(f"wrote {f}")

    print("\n--- summary ---")
    hdr = f"{'dataset':<16}{'config':<16}{'RMSE':>9}{'testLL':>9}{'cov95':>8}{'time(s)':>9}"
    print(hdr)
    print("-" * len(hdr))
    for r in sorted(rows, key=lambda x: (x.get("dataset", ""), x.get("label", ""))):
        if "rmse" not in r:
            continue
        print(f"{r.get('dataset','?'):<16}{r.get('label','?'):<16}"
              f"{r.get('rmse', float('nan')):>9.4f}"
              f"{r.get('test_log_likelihood', float('nan')):>9.3f}"
              f"{r.get('coverage95', float('nan')):>8.2f}"
              f"{r.get('total_time_s', 0):>9.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
