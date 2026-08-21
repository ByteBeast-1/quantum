"""L1: Config & path layer.

Single source of truth for filesystem locations and run identity.
No module in this project may contain a hardcoded absolute path.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "uci_data"
RUNS_DIR = ROOT / "runs"
FIGS_DIR = ROOT / "figs"
DOCS_DIR = ROOT / "docs"
RESULTS_DIR = ROOT / "results"

DATASETS = [
    "boston", "concrete", "energy", "kin8nm", "naval",
    "power", "protein", "wine", "yacht",
]


def ensure_dir(p: Path) -> Path:
    """Create a directory (and parents) if missing. Fixes defect B3."""
    p.mkdir(parents=True, exist_ok=True)
    return p


def git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT, capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip() or "nogit"
    except Exception:
        return "nogit"


# ---------------------------------------------------------------- config
@dataclass
class RunConfig:
    """Every knob that can change a number this project produces.

    The run_id is a deterministic hash of these fields, so config -> output
    is reproducible and traceable (fixes defect B8).
    """

    # problem
    dataset: str = "boston"
    split: int = 0
    task: str = "regression"          # "regression" | "classification"

    # model
    num_hidden: int = 5
    low_rank: bool = True
    use_bias: bool = False     # paper omits biases; opt-in extension (see docs/11)

    # quantum
    n_qubits: int = 8
    classical_inference: bool = True   # True -> exact matmul during NUTS
    classical_predict: bool = True     # True -> exact matmul during prediction

    # inference
    num_warmup: int = 100
    num_samples: int = 200
    num_chains: int = 1
    seed: int = 0

    # cost levers (see docs/10 section 4.3)
    max_train: Optional[int] = None    # subsample N training rows
    predict_thin: int = 1              # use every k-th posterior sample
    chunk_size: int = 25               # vmap chunk for prediction
    max_tree_depth: int = 10           # NUTS doubles up to 2^depth leapfrog steps
                                       # per iteration; each step costs a full
                                       # quantum forward pass + JVP, so this is
                                       # the single largest cost lever there is

    # numerics
    x64: bool = False
    tag: str = ""

    # ------------------------------------------------------------ derived
    @property
    def label(self) -> str:
        """Short human-readable config label, matching the paper's convention."""
        s = "ci" if self.classical_inference else "qi"
        s += "cp" if self.classical_predict else "qp"
        if not (self.classical_inference and self.classical_predict):
            s += f"_n{self.n_qubits}"
        s += "_lr" if self.low_rank else "_fr"
        if self.use_bias:
            s += "_b"
        return s

    @property
    def is_classifier(self) -> bool:
        return self.task == "classification"

    @property
    def fully_classical(self) -> bool:
        return self.classical_inference and self.classical_predict

    def hash8(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True).encode()
        return hashlib.sha1(blob).hexdigest()[:8]

    @property
    def run_id(self) -> str:
        t = f"_{self.tag}" if self.tag else ""
        return (
            f"{self.label}_{self.dataset}_s{self.split}"
            f"_h{self.num_hidden}_seed{self.seed}{t}_{self.hash8()}"
        )

    @property
    def run_dir(self) -> Path:
        return RUNS_DIR / self.run_id

    # ------------------------------------------------------------ io
    def to_dict(self) -> dict:
        d = asdict(self)
        d["_run_id"] = self.run_id
        d["_label"] = self.label
        d["_git_sha"] = git_sha()
        d["_python"] = sys.version.split()[0]
        d["_platform"] = platform.platform()
        return d

    def save(self) -> Path:
        ensure_dir(self.run_dir)
        p = self.run_dir / "config.json"
        p.write_text(json.dumps(self.to_dict(), indent=2))
        return p

    @staticmethod
    def load(run_dir: Path) -> "RunConfig":
        d = json.loads((Path(run_dir) / "config.json").read_text())
        d = {k: v for k, v in d.items() if not k.startswith("_")}
        return RunConfig(**d)


# ---------------------------------------------------------------- prng
def key_tree(seed: int):
    """One master seed -> a named, explicit PRNG split tree.

    Returns dict with independent keys so that changing (say) the prediction
    stage can never perturb the inference stage. Invariant 4 in docs/10.
    """
    import jax.random as random

    master = random.PRNGKey(seed)
    k_inf, k_model, k_pred, k_predmodel = random.split(master, 4)
    return {
        "inference": k_inf,       # NUTS internal randomness
        "model": k_model,         # quantum shot noise during inference
        "predict": k_pred,        # posterior-predictive sampling
        "predict_model": k_predmodel,  # quantum shot noise during prediction
    }


def setup_jax(cfg: RunConfig) -> None:
    """Apply global JAX settings implied by the config. Call before array work."""
    import jax

    if cfg.x64:
        jax.config.update("jax_enable_x64", True)
