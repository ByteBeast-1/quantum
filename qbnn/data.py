"""L2: Data layer.

Loads UCI regression datasets using the paper's fixed index splits, applies
Z-score normalization computed on the TRAINING SET ONLY (invariant 3), and
returns the test targets -- which the legacy loader never did, making metrics
impossible (defect B6).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .config import DATA_DIR, DATASETS


@dataclass
class Dataset:
    X_train: np.ndarray
    Y_train: np.ndarray
    X_test: np.ndarray
    Y_test: np.ndarray          # denormalized, original units
    Y_mean: np.ndarray
    Y_std: np.ndarray
    D_X: int
    D_Y: int
    name: str = "custom"

    @property
    def N_train(self) -> int:
        return self.X_train.shape[0]

    @property
    def N_test(self) -> int:
        return self.X_test.shape[0]

    def denormalize(self, Y: np.ndarray) -> np.ndarray:
        """Map normalized targets back to original units. Single source of truth."""
        return self.Y_std * Y + self.Y_mean

    def summary(self) -> str:
        return (f"{self.name}: N_train={self.N_train} N_test={self.N_test} "
                f"D_X={self.D_X} D_Y={self.D_Y}")


def load_uci(dataset: str, split: int, dtype: str = "float32",
             max_train: Optional[int] = None, seed: int = 0) -> Dataset:
    """Load one UCI dataset at one of the paper's fixed train/test splits."""
    if dataset not in DATASETS:
        raise ValueError(f"dataset {dataset!r} not in {DATASETS}")

    d = DATA_DIR / dataset
    if not d.exists():
        raise FileNotFoundError(f"missing dataset directory: {d}")

    data = np.loadtxt(d / "data.txt").astype(getattr(np, dtype))
    index_features = np.loadtxt(d / "index_features.txt").astype(int)
    index_target = int(np.loadtxt(d / "index_target.txt"))

    X_unnorm = data[:, index_features]
    Y_unnorm = data[:, index_target:index_target + 1]

    index_train = np.loadtxt(d / f"index_train_{split}.txt").astype(int)
    index_test = np.loadtxt(d / f"index_test_{split}.txt").astype(int)

    # Invariant: train and test must not overlap.
    overlap = np.intersect1d(index_train, index_test)
    assert overlap.size == 0, f"train/test overlap in {dataset} split {split}: {overlap[:5]}"

    X_train = X_unnorm[index_train, :]
    Y_train = Y_unnorm[index_train, :]
    X_test = X_unnorm[index_test, :]
    Y_test = Y_unnorm[index_test, :]      # kept in ORIGINAL units for metrics

    # Cost lever 2 (docs/10 4.3): subsample training rows.
    if max_train is not None and max_train < X_train.shape[0]:
        rng = np.random.default_rng(seed)
        sel = rng.choice(X_train.shape[0], size=max_train, replace=False)
        X_train, Y_train = X_train[sel], Y_train[sel]

    # --- normalization constants from TRAINING SET ONLY -------------------
    X_std = np.std(X_train, 0)
    X_std[X_std == 0] = 1.0
    X_mean = np.mean(X_train, 0)
    Y_std = np.std(Y_train, 0)
    Y_std[Y_std == 0] = 1.0
    Y_mean = np.mean(Y_train, 0)

    X_train = (X_train - X_mean) / X_std
    Y_train_n = (Y_train - Y_mean) / Y_std
    X_test = (X_test - X_mean) / X_std

    for name, arr in (("X_train", X_train), ("Y_train", Y_train_n), ("X_test", X_test)):
        assert np.all(np.isfinite(arr)), f"non-finite values in {name}"

    D_X = int(index_features.size)
    assert X_train.shape == (Y_train_n.shape[0], D_X)
    assert X_test.shape == (Y_test.shape[0], D_X)

    return Dataset(
        X_train=X_train.astype(dtype), Y_train=Y_train_n.astype(dtype),
        X_test=X_test.astype(dtype), Y_test=Y_test.astype(dtype),
        Y_mean=Y_mean.astype(dtype), Y_std=Y_std.astype(dtype),
        D_X=D_X, D_Y=1, name=f"{dataset}[s{split}]",
    )


# ------------------------------------------------------------------ synthetic
def make_synthetic_regression(n_train: int = 40, n_test: int = 60,
                              D_X: int = 3, seed: int = 0,
                              noise: float = 0.05) -> Dataset:
    """Cheap 1-D polynomial-feature regression, mirroring the paper's toy setup.

    Used for smoke-ladder rungs R0-R2 where a real dataset is too expensive.
    """
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(D_X,)) / np.sqrt(D_X)

    def build(n):
        x = rng.uniform(-1.0, 1.0, size=n)
        X = np.power(x[:, None], np.arange(D_X)[None, :])
        y = np.tanh(X @ W) + noise * rng.normal(size=n)
        return X.astype("float32"), y[:, None].astype("float32")

    X_train, Y_train = build(n_train)
    X_test, Y_test = build(n_test)

    Y_mean, Y_std = Y_train.mean(0), Y_train.std(0)
    Y_std[Y_std == 0] = 1.0
    Y_train_n = (Y_train - Y_mean) / Y_std

    return Dataset(
        X_train=X_train, Y_train=Y_train_n.astype("float32"),
        X_test=X_test, Y_test=Y_test,
        Y_mean=Y_mean.astype("float32"), Y_std=Y_std.astype("float32"),
        D_X=D_X, D_Y=1, name="synthetic_reg",
    )


def make_synthetic_classification(n_train: int = 40, n_test: int = 60,
                                  seed: int = 0) -> Dataset:
    """Two-moon-ish 2-D binary classification for the classifier path (B10)."""
    rng = np.random.default_rng(seed)

    def build(n):
        X = rng.uniform(-2.0, 2.0, size=(n, 2))
        logits = X[:, 0] ** 2 - X[:, 1]
        y = (logits > 0).astype("float32")
        return X.astype("float32"), y[:, None]

    X_train, Y_train = build(n_train)
    X_test, Y_test = build(n_test)
    one = np.array([1.0], dtype="float32")
    zero = np.array([0.0], dtype="float32")

    return Dataset(
        X_train=X_train, Y_train=Y_train, X_test=X_test, Y_test=Y_test,
        Y_mean=zero, Y_std=one, D_X=2, D_Y=1, name="synthetic_clf",
    )
