"""Single QBNN experiment entry point (replaces scripts/uci/data_generator.py).

Examples
--------
  # rung R0: fully classical smoke test on synthetic data
  python experiments/run_qbnn.py --dataset synthetic_reg -ci -cp --num_hidden 5 \
      --num_warmup 100 --num_samples 200

  # rung R2: full quantum loop on synthetic data
  python experiments/run_qbnn.py --dataset synthetic_reg --num_hidden 5 -n 8 \
      --num_warmup 100 --num_samples 200

  # rung R3: first real dataset, low rank, quantum prediction only
  python experiments/run_qbnn.py --dataset boston -ci --num_hidden 5 -n 8
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qbnn.config import RunConfig, DATASETS
from qbnn.runner import run


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Run one QBNN experiment.")
    p.add_argument("--dataset", default="boston",
                   help=f"one of {DATASETS} or synthetic_reg / synthetic_clf")
    p.add_argument("-s", "--split", type=int, default=0)
    p.add_argument("--task", default="regression",
                   choices=["regression", "classification"])

    p.add_argument("--num_hidden", type=int, default=5)
    p.add_argument("-fr", "--full_rank", action="store_true",
                   help="use full-rank weights instead of low-rank U*V")

    p.add_argument("-n", "--n_qubits", type=int, default=8)
    p.add_argument("-ci", "--classical_inference", action="store_true",
                   help="use exact matmul during NUTS (cheap; default is quantum)")
    p.add_argument("-cp", "--classical_predict", action="store_true",
                   help="use exact matmul during prediction")

    p.add_argument("--num_warmup", type=int, default=100)
    p.add_argument("--num_samples", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)

    p.add_argument("--max_train", type=int, default=None,
                   help="subsample training rows (cost lever)")
    p.add_argument("--predict_thin", type=int, default=1)
    p.add_argument("--chunk_size", type=int, default=25)
    p.add_argument("--max_tree_depth", type=int, default=10,
                   help="cap NUTS leapfrog doublings (2^d steps/iteration)")
    p.add_argument("--bias", action="store_true",
                   help="add bias terms (extension; the paper's model has none)")
    p.add_argument("--x64", action="store_true")
    p.add_argument("--tag", default="")
    p.add_argument("--no_resume", action="store_true")
    p.add_argument("--uncertainty", action="store_true",
                   help="also compute the 3-way uncertainty decomposition")
    p.add_argument("-q", "--quiet", action="store_true")

    a = p.parse_args(argv)

    if a.dataset == "synthetic_clf":
        a.task = "classification"

    cfg = RunConfig(
        dataset=a.dataset, split=a.split, task=a.task,
        num_hidden=a.num_hidden, low_rank=not a.full_rank, use_bias=a.bias,
        n_qubits=a.n_qubits,
        classical_inference=a.classical_inference,
        classical_predict=a.classical_predict,
        num_warmup=a.num_warmup, num_samples=a.num_samples, seed=a.seed,
        max_train=a.max_train, predict_thin=a.predict_thin,
        chunk_size=a.chunk_size, max_tree_depth=a.max_tree_depth,
        x64=a.x64, tag=a.tag,
    )

    print(f"[config] {cfg.run_id}")
    run(cfg, verbose=not a.quiet, resume=not a.no_resume,
        uncertainty_decomposition=a.uncertainty)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
