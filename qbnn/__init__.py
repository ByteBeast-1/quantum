"""Quantum Bayesian Neural Networks (QBNN).

Reproduction and extension of arXiv:2107.09599.
See docs/10_execution_architecture_and_phase_plan.md for the layer map.
"""
from .config import RunConfig, ROOT, RUNS_DIR, DATASETS, key_tree, setup_jax

__all__ = ["RunConfig", "ROOT", "RUNS_DIR", "DATASETS", "key_tree", "setup_jax"]
__version__ = "0.1.0"
