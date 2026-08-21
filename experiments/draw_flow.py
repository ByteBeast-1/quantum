"""Clean end-to-end QBNN flow diagram.

Follows the natural reading order the project is usually described in, with two
corrections and the missing stages restored:

  ORDERING FIX  IPE is not a step after QPE. IPE is the whole procedure that
                CONTAINS QPE, and the inverse QFT sits inside QPE. Drawn as
                nested brackets rather than a flat sequence.

  RESTORED      tanh activation, the three-layer structure, the JVP gradient
                bridge and its call back into IPE, the MCMC loop, prediction
                over the posterior, denormalisation, and metrics.

Deliberately spare: no platform layer, no config plumbing, no file names.
Twelve numbered stages, one loop, one callback.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle

from qbnn.config import FIGS_DIR, ensure_dir

INK = "#141821"
MUTED = "#68727F"
QUANTUM = "#0E6F7C"
LOOP = "#B4571A"
PAPER = "#FFFFFF"
SOFT = "#F4F7F9"
QSOFT = "#EAF4F5"

FS_N = 14.5     # box title
FS_S = 11.0     # box subtitle
FS_TAG = 11.5   # edge / bracket labels


def step(ax, n, x, y, w, h, title, sub=None, color=INK, fill=PAPER, fs=FS_N):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.3,rounding_size=1.0",
                                facecolor=fill, edgecolor=color, lw=1.9, zorder=3))
    ax.text(x, y + (1.5 if sub else 0), title, ha="center", va="center",
            fontsize=fs, color=color, fontweight="bold", zorder=4)
    if sub:
        ax.text(x, y - 2.4, sub, ha="center", va="center", fontsize=FS_S,
                color=MUTED, zorder=4)
    # numbered badge
    ax.add_patch(Circle((x - w / 2, y + h / 2), 2.3, facecolor=color,
                        edgecolor=PAPER, lw=1.6, zorder=6))
    ax.text(x - w / 2, y + h / 2, str(n), ha="center", va="center",
            fontsize=10.5, color=PAPER, fontweight="bold", zorder=7)


def flow(ax, p0, p1, color=INK, lw=2.0):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=17,
                                 color=color, lw=lw, zorder=2,
                                 shrinkA=0, shrinkB=0))


def elbow(ax, pts, color=INK, lw=2.0, ls="-"):
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, zorder=2,
            solid_capstyle="round")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>",
                                 mutation_scale=17, color=color, lw=lw,
                                 linestyle=ls, zorder=2, shrinkA=0, shrinkB=0))


def bracket(ax, x0, x1, y, label, color=QUANTUM, depth=2.2, fs=FS_TAG, above=True):
    s = 1 if above else -1
    ax.plot([x0, x0, x1, x1], [y, y + s * depth, y + s * depth, y],
            color=color, lw=1.6, zorder=2)
    ax.text((x0 + x1) / 2, y + s * (depth + 2.4), label, ha="center",
            va="center", fontsize=fs, color=color, fontweight="bold", zorder=5,
            bbox=dict(boxstyle="round,pad=0.3", fc=PAPER, ec=color, lw=1.1))


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dpi", type=int, default=210)
    a = p.parse_args(argv)

    fig = plt.figure(figsize=(19.0, 11.5), facecolor=PAPER)
    ax = fig.add_axes([0.005, 0.0, 0.99, 1.0])
    ax.set_xlim(0, 200)
    ax.set_ylim(0, 118)
    ax.axis("off")

    ax.text(100, 116.0, "QBNN — End-to-End Flow", ha="center", va="top",
            fontsize=25, color=INK, fontweight="bold")
    ax.text(100, 111.2,
            "sixteen stages   ·   one training loop   ·   one gradient callback",
            ha="center", va="top", fontsize=13.5, color=MUTED)

    # =================================================== ROW 1  (left -> right)
    r1 = 92.0
    step(ax, 1, 26, r1, 32, 13, "INPUT", "x  —  13 features, raw units")
    flow(ax, (42.5, r1), (52.5, r1))
    step(ax, 2, 70, r1, 34, 13, "NORMALISE", "z-score, train μ and σ")
    flow(ax, (87.5, r1), (97.5, r1))
    step(ax, 3, 116, r1, 36, 13, "LOW-RANK WEIGHTS", "W = U · V     rank r = 3")
    flow(ax, (134.5, r1), (144.5, r1))
    step(ax, 4, 165, r1, 38, 13, "AMPLITUDE ENCODE", "m = ⌈log₂13⌉ = 4 qubits",
         color=QUANTUM, fill=QSOFT)

    # stage 4 -> stage 5 : drop into the IPE band on the right
    elbow(ax, [(184, r1), (189, r1), (189, 70.0), (185, 70.0)], color=QUANTUM)

    # =================================================== ROW 2  (right -> left)
    r2 = 70.0
    ax.add_patch(Rectangle((12, 54.0), 176, 30.0, facecolor=QSOFT,
                           edgecolor="#B4D5D9", lw=1.4, zorder=0))
    ax.text(15.5, 57.5, "IPE  —  ONE circuit, ONE shot, per dot product",
            ha="left", va="center", fontsize=12.5, color=QUANTUM,
            fontweight="bold", zorder=5)

    step(ax, 5, 165, r2, 36, 13, "HADAMARD TEST", "a = (⟨û,v̂⟩ + 1) / 2", color=QUANTUM)
    flow(ax, (147, r2), (137, r2), color=QUANTUM)
    step(ax, 6, 115, r2, 40, 13, "CONTROLLED Q^(2ʲ)", "Grover operator, 2ⁿ−1 = 255",
         color=QUANTUM)
    flow(ax, (95, r2), (85, r2), color=QUANTUM)
    step(ax, 7, 63, r2, 36, 13, "INVERSE QFT", "phase → integer y", color=QUANTUM)
    flow(ax, (45, r2), (37, r2), color=QUANTUM)
    step(ax, 8, 24, r2, 30, 13, "MEASURE + DECODE", "⟨u,v⟩ = (2â−1)‖u‖‖v‖",
         color=QUANTUM, fs=12.5)

    # QPE sits INSIDE IPE and contains the controlled-Q and the inverse QFT
    bracket(ax, 45, 135, 77.0, "QPE  —  quantum phase estimation",
            color=QUANTUM, depth=2.0, fs=11.0)

    # stage 8 -> stage 9 : drop out of the band on the left
    elbow(ax, [(24, 63.5), (24, 41.0), (30, 41.0)], color=QUANTUM)

    # =================================================== ROW 3  (left -> right)
    r3 = 41.0
    step(ax, 9, 48, r3, 34, 13, "tanh  ACTIVATION", "non-linearity")
    flow(ax, (65, r3), (75, r3))
    step(ax, 10, 100, r3, 42, 13, "REPEAT ×3 LAYERS", "z₁ → z₂ → z₃  (2 hidden + output)")
    flow(ax, (121, r3), (131, r3))
    step(ax, 11, 156, r3, 42, 13, "LIKELIHOOD", "Y ~ N(z₃, 1/√prec)")

    # =================================================== NUTS
    r4 = 19.0
    flow(ax, (156, 34.5), (156, 25.5), color=LOOP)
    step(ax, 12, 156, r4, 42, 13, "NUTS  MCMC", "accept / reject, propose again",
         color=LOOP)

    # the training loop, routed around the OUTSIDE so it crosses nothing
    elbow(ax, [(135, r4), (6, r4), (6, 105.0), (116, 105.0), (116, 98.8)],
          color=LOOP, lw=2.4)
    ax.text(61, 107.0, "TRAINING LOOP   —   propose new U, V   ×150 iterations",
            ha="center", va="center", fontsize=12.0, color=LOOP,
            fontweight="bold", zorder=6,
            bbox=dict(boxstyle="round,pad=0.35", fc=PAPER, ec=LOOP, lw=1.3))

    # the JVP callback, also routed outside, into the IPE band
    elbow(ax, [(177, r4), (195, r4), (195, 62.0), (189, 62.0)],
          color=LOOP, lw=2.0, ls=(0, (6, 3)))
    ax.text(193, 34.0, "JVP gradient bridge\n2 MORE IPE calls\nper estimate",
            ha="right", va="center", fontsize=11.0, color=LOOP,
            fontweight="bold", zorder=6,
            bbox=dict(boxstyle="round,pad=0.3", fc=PAPER, ec=LOOP, lw=1.1))

    # =================================================== output chain
    ax.plot([10, 190], [10.5, 10.5], color="#D8DEE6", lw=1.2)
    oy = 5.0
    step(ax, 13, 26, oy, 32, 8.6, "POSTERIOR", "S weight samples", fs=12)
    flow(ax, (42.5, oy), (49.5, oy))
    step(ax, 14, 68, oy, 32, 8.6, "PREDICT", "test data × all S", fs=12)
    flow(ax, (84.5, oy), (91.5, oy))
    step(ax, 15, 112, oy, 36, 8.6, "DENORMALISE", "ŷ·σ_Y + μ_Y  → dollars", fs=12)
    flow(ax, (130.5, oy), (137.5, oy))
    step(ax, 16, 160, oy, 40, 8.6, "MEAN ± 95% BAND", "RMSE · test LL · coverage", fs=12)

    ax.text(8, oy, "after the\nloop ends", ha="left", va="center",
            fontsize=10.5, color=MUTED, style="italic")

    out = ensure_dir(FIGS_DIR / "report")
    png = out / "qbnn_flow_clean.png"
    pdf = out / "qbnn_flow_clean.pdf"
    fig.savefig(png, dpi=a.dpi, facecolor=PAPER, bbox_inches="tight")
    fig.savefig(pdf, facecolor=PAPER, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {png}")
    print(f"wrote {pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
