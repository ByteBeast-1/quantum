"""The complete end-to-end QBNN architecture diagram.

Design decisions that matter for correctness:

  * Training is a CYCLE, not a pipeline. NUTS proposes weights, the forward
    pass runs, the likelihood is evaluated, a gradient comes back, and NUTS
    proposes again. Drawing this as a one-way flow is the single most common
    error in QBNN diagrams.
  * Amplitude encoding is NOT a stage the dataset passes through once. It
    happens inside every single IPE call, once per dot product. It is drawn
    inside the substrate, where it belongs.
  * The JVP does not merely "provide gradients" to NUTS -- it calls back into
    the quantum substrate, firing two more circuits per estimate. That return
    edge is drawn explicitly because it is 2/3 of the compute cost.
  * Real tensor shapes and real measured call counts are printed on the flow,
    for boston split 0 with D_H = 5.

Every number on this figure comes from the code or from results/.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch

from qbnn.config import FIGS_DIR, ensure_dir

# ------------------------------------------------------------------ palette
INK = "#11151C"
MUTED = "#5A6472"
FAINT = "#8B95A3"
QUANTUM = "#0E6F7C"
CLASSIC = "#33459B"
ACCENT = "#A85A11"
GOOD = "#2E7D4F"
PAPER = "#FFFFFF"

BAND = {
    "cfg":  "#F2F4F7",
    "data": "#EAF0F7",
    "model": "#EFEAF7",
    "loop": "#E7F0FA",
    "quant": "#E4F1F2",
    "pred": "#E9F4EC",
    "eval": "#F6EFE7",
}

FS_BAND = 13.5      # band title
FS_BOX = 13         # box label
FS_SUB = 10.5       # box sub-label
FS_NOTE = 10.5      # annotations
FS_EDGE = 10        # edge labels


# ------------------------------------------------------------------ helpers
def band(ax, y0, y1, tag, title, fill, color=INK, title_x=64.0):
    """One band. Header is a SINGLE line (tag then subtitle) so that content
    boxes can start immediately below it without colliding."""
    ax.add_patch(Rectangle((3, y0), 194, y1 - y0, facecolor=fill,
                           edgecolor="#D3DAE3", lw=1.0, zorder=0))
    ax.text(5.5, y1 - 3.4, tag, ha="left", va="center", fontsize=FS_BAND,
            color=color, fontweight="bold")
    ax.text(title_x, y1 - 3.4, title, ha="left", va="center", fontsize=FS_SUB,
            color=MUTED, zorder=6,
            bbox=dict(boxstyle="round,pad=0.25", fc=fill, ec="none", alpha=0.97))


def box(ax, x, y, w, h, label, sub=None, sub2=None, color=INK, fc=PAPER,
        fs=FS_BOX, lw=1.7, dashed=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.25,rounding_size=0.9",
                                facecolor=fc, edgecolor=color, lw=lw,
                                linestyle="--" if dashed else "-", zorder=3))
    dy = 0.0
    if sub and sub2:
        dy = 2.4
    elif sub:
        dy = 1.5
    ax.text(x, y + dy, label, ha="center", va="center", fontsize=fs,
            color=color, zorder=4, fontweight="bold")
    if sub:
        ax.text(x, y + dy - 3.4, sub, ha="center", va="center",
                fontsize=FS_SUB, color=MUTED, zorder=4)
    if sub2:
        ax.text(x, y + dy - 6.2, sub2, ha="center", va="center",
                fontsize=FS_SUB, color=MUTED, zorder=4)


def arr(ax, p0, p1, color=INK, lw=1.7, ls="-", label=None, lx=None, ly=None,
        lcolor=None, fs=FS_EDGE, ha="center"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=15,
                                 color=color, lw=lw, linestyle=ls, zorder=2,
                                 shrinkA=0, shrinkB=0))
    if label:
        ax.text(lx if lx is not None else (p0[0] + p1[0]) / 2,
                ly if ly is not None else (p0[1] + p1[1]) / 2,
                label, ha=ha, va="center", fontsize=fs,
                color=lcolor or MUTED, zorder=5,
                bbox=dict(boxstyle="round,pad=0.18", fc=PAPER, ec="none", alpha=0.9))


def poly(ax, pts, color=INK, lw=1.7, ls="-"):
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, zorder=2)
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>",
                                 mutation_scale=15, color=color, lw=lw,
                                 linestyle=ls, zorder=2, shrinkA=0, shrinkB=0))


# ------------------------------------------------------------------ figure
def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dpi", type=int, default=200)
    a = p.parse_args(argv)

    fig = plt.figure(figsize=(20.0, 16.5), facecolor=PAPER)
    ax = fig.add_axes([0.004, 0.0, 0.992, 1.0])
    ax.set_xlim(0, 200)
    ax.set_ylim(0, 166)
    ax.axis("off")

    ax.text(100, 164, "Quantum Bayesian Neural Network - Complete System Architecture",
            ha="center", va="top", fontsize=26, color=INK, fontweight="bold")
    ax.text(100, 159.4,
            "End-to-end data flow   |   shapes for Boston split 0:  N = 455 train / 51 test,  "
            "D = 13 features,  D_H = 5 hidden units,  n = 8 precision qubits",
            ha="center", va="top", fontsize=13, color=MUTED)

    # =========================================== L0-L1  platform / run control
    band(ax, 143.0, 155.0, "LAYERS 0-1   PLATFORM & RUN CONTROL",
         "the reproducibility spine - every number in this diagram traces back to one run_id",
         BAND["cfg"], FAINT)
    yb = 146.0
    box(ax, 30, yb, 40, 8.0, "Python 3.11 - JAX / XLA",
        sub="NumPyro - pinned lockfile", color=FAINT, fs=12)
    arr(ax, (50.5, yb), (60.5, yb), color=FAINT)
    box(ax, 84, yb, 44, 8.0, "RunConfig (dataclass)",
        sub="dataset, split, n, D_H, low_rank, seed, ...", color=FAINT, fs=12)
    arr(ax, (106.5, yb), (117.5, yb), color=FAINT, label="SHA1 hash", ly=yb + 3.0)
    box(ax, 141, yb, 42, 8.0, "run_id",
        sub="config + git SHA -> directory name", color=FAINT, fs=12)
    arr(ax, (162.5, yb), (170.5, yb), color=FAINT)
    box(ax, 183, yb, 24, 8.0, "runs/<id>/", sub="5 artefacts", color=FAINT, fs=12)

    # =========================================== L2  data
    band(ax, 103.0, 141.0, "LAYER 2   DATA",
         "leak-free preparation - normalisation statistics come from the training split only",
         BAND["data"], CLASSIC)

    y1 = 129.5
    box(ax, 26, y1, 36, 11.0, "data.txt", sub="506 x 14 raw",
        sub2="real-world units", color=CLASSIC)
    arr(ax, (44.5, y1), (54.5, y1), color=CLASSIC, label="select columns", ly=y1 + 3.6)
    box(ax, 76, y1, 38, 11.0, "X_unnorm  /  Y_unnorm", sub="506 x 13   /   506 x 1",
        sub2="index_features.txt", color=CLASSIC)
    arr(ax, (95.5, y1), (105.5, y1), color=CLASSIC, label="fixed index files", ly=y1 + 3.6)
    box(ax, 130, y1, 44, 11.0, "TRAIN / TEST SPLIT",
        sub="index_train_0.txt  -  index_test_0.txt",
        sub2="455 train / 51 test  -  disjointness asserted", color=CLASSIC)
    arr(ax, (152.5, y1), (162.5, y1), color=GOOD, label="never normalised",
        ly=y1 + 3.6, lcolor=GOOD)
    box(ax, 181, y1, 30, 11.0, "Y_test", sub="51 x 1",
        sub2="ORIGINAL units, for metrics", color=GOOD)

    y2 = 112.5
    box(ax, 130, y2, 44, 10.0, "Z-SCORE NORMALISATION",
        sub="mu, sigma computed on TRAIN ONLY", color=CLASSIC)
    poly(ax, [(130, y1 - 5.5), (130, y2 + 5.2)], color=CLASSIC)

    box(ax, 62, y2, 40, 10.0, "X_train   455 x 13",
        sub="mean 0, std 1 per feature", color=CLASSIC)
    box(ax, 183, y2, 30, 10.0, "X_test   51 x 13",
        sub="train mu, sigma applied", color=CLASSIC)
    poly(ax, [(107.5, y2), (82.5, y2)], color=CLASSIC)
    poly(ax, [(152.5, y2), (167.5, y2)], color=CLASSIC)

    ax.text(100, 105.5,
            "WHY THIS STEP EXISTS:  amplitude encoding needs unit-length vectors. In the raw row, "
            "feature 12 is 396.9 while feature 4 is 0.472 - an 800:1 ratio that would swamp the quantum state.",
            ha="center", va="center", fontsize=FS_NOTE, color=ACCENT, style="italic")

    # =========================================== L4  priors
    band(ax, 86.0, 101.0, "LAYER 4   MODEL - LOW-RANK BAYESIAN PRIORS",
         "the dense weight matrix W is never instantiated", BAND["model"], "#5B3E9B")
    y3 = 91.0
    box(ax, 34, y3, 42, 9.0, "rank  r = floor(log2(2 x D_H)) = 3",
        sub="D_H = 5 hidden units", color="#5B3E9B", fs=12)
    arr(ax, (55.5, y3), (63.5, y3), color="#5B3E9B")
    box(ax, 89, y3, 48, 9.0, "U ~ N(0, I),   V ~ N(0, I)",
        sub="U1 13x3 - V1 3x5     U2 5x3 - V2 3x5     U3 5x3 - V3 3x1",
        color="#5B3E9B", fs=12)
    arr(ax, (113.5, y3), (121.5, y3), color="#5B3E9B")
    box(ax, 148, y3, 46, 9.0, "W_i  =  U_i . V_i",
        sub="54 stored parameters vs 65 dense   (ratio 0.83)", color="#5B3E9B", fs=12)
    box(ax, 186, y3, 22, 9.0, "prec_obs", sub="~ Gamma(3, 1)", color="#5B3E9B", fs=12)

    # =========================================== L5  the loop
    band(ax, 40.0, 84.0, "LAYER 5   INFERENCE - THE NUTS MCMC LOOP",
         "repeats (warmup + samples) times - 50 + 100 for the completed full-quantum run.   "
         "This is a CYCLE, not a pipeline.", BAND["loop"], CLASSIC)

    ly = 61.0
    box(ax, 27, ly, 32, 15.0, "NUTS", sub="forward-mode differentiation only",
        sub2="proposes U, V, prec_obs", color=CLASSIC, lw=2.4)
    arr(ax, (43.5, ly), (52.5, ly), color=CLASSIC, label="U, V", ly=ly + 3.4)
    box(ax, 67, ly, 24, 13.0, "W = U . V", sub="low rank", color=CLASSIC)
    arr(ax, (79.5, ly), (86.5, ly), color=CLASSIC)
    box(ax, 101, ly, 28, 13.0, "z1 = tanh(X (x) W1)", sub="455 x 5", color=QUANTUM)
    arr(ax, (115.5, ly), (122.5, ly), color=CLASSIC)
    box(ax, 137, ly, 28, 13.0, "z2 = tanh(z1 (x) W2)", sub="455 x 5", color=QUANTUM)
    arr(ax, (151.5, ly), (158.5, ly), color=CLASSIC)
    box(ax, 173, ly, 26, 13.0, "z3 = z2 (x) W3", sub="455 x 1", color=QUANTUM)

    box(ax, 173, 74.5, 42, 9.0, "LIKELIHOOD   Y ~ N(z3, 1/sqrt(prec))",
        sub="Bernoulli(sigmoid(z3)) for classification", color=CLASSIC)
    poly(ax, [(173, ly + 7.5), (173, 69.7)], color=CLASSIC)

    poly(ax, [(152, 74.5), (27, 74.5), (27, ly + 7.7)], color=ACCENT, lw=2.4)
    ax.text(92, 74.5,
            "log-density + gradient   ->   ACCEPT / REJECT   ->   propose again",
            ha="center", va="center", fontsize=FS_NOTE + 0.5, color=ACCENT,
            fontweight="bold", zorder=6,
            bbox=dict(boxstyle="round,pad=0.3", fc=PAPER, ec=ACCENT, lw=1.0, alpha=0.96))

    ax.text(100, 50.0,
            "(x)  =  exact matmul in classical mode,  OR  N x D_out independent "
            "single-shot IPE circuits in quantum mode",
            ha="center", va="center", fontsize=FS_NOTE + 0.5, color=QUANTUM, style="italic")

    # =========================================== L3  substrate
    band(ax, 11.0, 38.0,
         "LAYER 3   QUANTUM SUBSTRATE - invoked once per dot product",
         "amplitude encoding happens HERE, inside every IPE call - not once over the dataset",
         BAND["quant"], QUANTUM, title_x=88.0)

    sy = 26.0
    box(ax, 25, sy, 32, 12.0, "normalise", sub="u_hat = u / ||u||,   v_hat = v / ||v||",
        sub2="zero-pad to 2^m slots", color=QUANTUM, fs=12)
    arr(ax, (41.5, sy), (46.5, sy), color=QUANTUM)
    box(ax, 62, sy, 29, 12.0, "amplitude encode", sub="m = ceil(log2 13) = 4 qubits",
        sub2="13 features + 3 zero pads", color=QUANTUM, fs=12)
    arr(ax, (77, sy), (82, sy), color=QUANTUM)
    box(ax, 98, sy, 30, 12.0, "Hadamard test", sub="a = (<u_hat, v_hat> + 1) / 2",
        sub2="omega = arcsin(sqrt(a)) / pi", color=QUANTUM, fs=12)
    arr(ax, (113.5, sy), (118.5, sy), color=QUANTUM)
    box(ax, 136, sy, 32, 12.0, "QPE  +  MEASURE", sub="n = 8  ->  256-point grid",
        sub2="SHOT NOISE ENTERS HERE", color=ACCENT, lw=2.4, fs=12)
    arr(ax, (152.5, sy), (157.5, sy), color=QUANTUM)
    box(ax, 176, sy, 34, 12.0, "decode", sub="a_hat = sin^2(pi omega_hat)",
        sub2="<u,v> = (2 a_hat - 1) ||u|| ||v||", color=QUANTUM, fs=12)

    # every layer's (x) delegates down into the substrate and gets a value back
    for xf in (101, 137, 173):
        poly(ax, [(xf - 5, ly - 7.5), (xf - 5, 31.5)], color=QUANTUM,
             ls=(0, (5, 3)), lw=1.6)
    poly(ax, [(112, 31.5), (112, ly - 7.5)], color=QUANTUM, ls=(0, (5, 3)), lw=1.6)
    ax.text(100, 44.0,
            "each (x) delegates EVERY dot product down to Layer 3   ->   "
            "2,275  +  2,275  +  455 calls per forward pass,   each returning one noisy value",
            ha="center", va="center", fontsize=FS_NOTE + 0.5, color=QUANTUM,
            zorder=6, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.32", fc=PAPER, ec=QUANTUM, lw=1.0, alpha=0.97))

    box(ax, 52, 15.5, 74, 8.5,
        "CUSTOM JAX JVP BRIDGE       d<u,v>  =  IPE(v, du)  +  IPE(u, dv)",
        sub="fires 2 MORE circuits per estimate, so one gradient costs about 3x a forward pass",
        color=ACCENT, fs=12)
    poly(ax, [(89, 15.5), (136, 15.5), (136, 19.8)], color=ACCENT, lw=1.8)
    ax.text(150, 15.5,
            "approx 15,000 circuit executions per gradient\nx 150 MCMC iterations",
            ha="left", va="center", fontsize=FS_NOTE, color=ACCENT, fontweight="bold")

    # =========================================== L6-L7
    band(ax, 0.0, 10.5, "LAYERS 6-7   PREDICTION & EVALUATION",
         "posterior -> calibrated predictions in real-world units -> metrics and figures",
         BAND["pred"], GOOD)
    py = 3.0
    box(ax, 25, py, 34, 5.6, "posterior {U,V} 1..S", color=GOOD, fs=11.5)
    arr(ax, (42.5, py), (48.5, py), color=GOOD)
    box(ax, 66, py, 30, 5.6, "chunked vmap over S", color=GOOD, fs=11.5)
    arr(ax, (81.5, py), (87.5, py), color=GOOD)
    box(ax, 104, py, 32, 5.6, "denormalise: y.sigma_Y + mu_Y", color=GOOD, fs=11.5)
    arr(ax, (120.5, py), (126.5, py), color=GOOD)
    box(ax, 144, py, 34, 5.6, "mean  +/-  95% credible band", color=GOOD, fs=11.5)
    arr(ax, (161.5, py), (167.5, py), color=GOOD)
    box(ax, 184, py, 30, 5.6, "RMSE - test LL - coverage", color=GOOD, fs=11.5)

    out = ensure_dir(FIGS_DIR / "report")
    png = out / "qbnn_architecture_full.png"
    pdf = out / "qbnn_architecture_full.pdf"
    fig.savefig(png, dpi=a.dpi, facecolor=PAPER, bbox_inches="tight")
    fig.savefig(pdf, facecolor=PAPER, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {png}")
    print(f"wrote {pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
