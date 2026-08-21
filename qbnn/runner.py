"""End-to-end run orchestration: data -> inference -> predict -> metrics -> disk.

One function, one run_id, one directory of artifacts. Resumable: if a run
directory already has samples.npz, sampling is skipped (required by the
no-overnight compute budget, decision D5).
"""
from __future__ import annotations

import json
import time
import traceback
from typing import Dict, Optional

import numpy as np

from .config import RunConfig, ensure_dir, setup_jax
from .data import Dataset, load_uci, make_synthetic_regression, make_synthetic_classification
from .inference import run_inference, save_samples, load_samples
from .predict import predict, summarize, decompose_uncertainty
from . import metrics as M


def get_dataset(cfg: RunConfig) -> Dataset:
    if cfg.dataset == "synthetic_reg":
        n_train = cfg.max_train or 40
        return make_synthetic_regression(n_train=n_train, seed=cfg.seed)
    if cfg.dataset == "synthetic_clf":
        return make_synthetic_classification(seed=cfg.seed)
    return load_uci(cfg.dataset, cfg.split, max_train=cfg.max_train, seed=cfg.seed)


def disk_free_gb() -> float:
    import shutil
    from .config import ROOT
    return shutil.disk_usage(ROOT).free / 1e9


def run(cfg: RunConfig, verbose: bool = True, resume: bool = True,
        uncertainty_decomposition: bool = False) -> Dict:
    """Execute one full QBNN experiment and write every artifact to cfg.run_dir."""
    ensure_dir(cfg.run_dir)
    setup_jax(cfg)
    cfg.save()

    free = disk_free_gb()
    if free < 0.5:
        raise RuntimeError(
            f"Only {free:.2f} GB free on disk. Refusing to start -- a mid-run "
            f"disk-full failure surfaces as a misleading permission/network "
            f"error and would waste the whole session. Free some space first.")

    t0 = time.time()
    ds = get_dataset(cfg)
    if verbose:
        print(f"[data] {ds.summary()}")

    # ---- inference (or resume) -----------------------------------------
    samples_path = cfg.run_dir / "samples.npz"
    if resume and samples_path.exists():
        if verbose:
            print(f"[inference] resuming from existing {samples_path.name}")
        samples = load_samples(cfg)
        diags = json.loads((cfg.run_dir / "diagnostics.json").read_text())
    else:
        samples, diags = run_inference(cfg, ds.X_train, ds.Y_train, verbose=verbose)
        save_samples(cfg, samples, diags)

    # ---- prediction ------------------------------------------------------
    t_pred = time.time()
    pred = predict(cfg, samples, ds.X_test, verbose=verbose)
    summ = summarize(pred, ds, cfg)
    pred_time = time.time() - t_pred

    np.save(cfg.run_dir / "pred_mean.npy", summ["mean"])
    np.save(cfg.run_dir / "pred_std.npy", summ["std_total"])
    np.save(cfg.run_dir / "preds.npy", summ["draws"])

    # ---- metrics ---------------------------------------------------------
    y_true = np.asarray(ds.Y_test).reshape(-1)
    Y_std = float(np.asarray(ds.Y_std).reshape(-1)[0])

    if cfg.is_classifier:
        results = M.classification_metrics(y_true, pred["latent"])
    else:
        results = M.regression_metrics(y_true, summ, pred["sigma_obs"], Y_std)

    results.update({
        "run_id": cfg.run_id,
        "label": cfg.label,
        "dataset": cfg.dataset,
        "split": cfg.split,
        "num_hidden": cfg.num_hidden,
        "n_qubits": cfg.n_qubits,
        "low_rank": cfg.low_rank,
        "classical_inference": cfg.classical_inference,
        "classical_predict": cfg.classical_predict,
        "num_samples": cfg.num_samples,
        "num_warmup": cfg.num_warmup,
        "seed": cfg.seed,
        "predict_time_s": round(pred_time, 2),
        "total_time_s": round(time.time() - t0, 2),
        **{f"diag_{k}": v for k, v in diags.items()},
    })

    if uncertainty_decomposition:
        try:
            results["uncertainty"] = decompose_uncertainty(cfg, samples, ds.X_test)
        except Exception as e:
            results["uncertainty_error"] = str(e)

    (cfg.run_dir / "metrics.json").write_text(json.dumps(results, indent=2))

    if verbose:
        keys = ["rmse", "test_log_likelihood", "coverage95"] if not cfg.is_classifier \
            else ["accuracy", "roc_auc", "nll"]
        head = "  ".join(f"{k}={results[k]:.4f}" for k in keys if k in results)
        print(f"[done] {cfg.run_id}\n       {head}  ({results['total_time_s']}s)")

    return results
