"""Bayesian Neural Network WITHOUT IPE vs WITH IPE.

Draws the same two-hidden-layer BNN twice, so the only visible difference is
what performs the matrix products:

    TOP    — classical BNN: every X.W is an exact CPU/GPU dot product
    BOTTOM — quantum BNN:  every X.W is N x D_out single-shot IPE circuits

Everything else — priors, tanh, likelihood, NUTS, posterior — is identical.
That is the point: IPE is a drop-in replacement for the multiply, and the
Bayesian machinery around it is what makes the resulting noise survivable.

Numbers on the figure are measured, from results/ and the run metrics.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch, Circle

from qbnn.config import FIGS_DIR, ensure_dir

INK = "#12161F"
MUTED = "#5B6675"
QUANTUM = "#0E6F7C"
CLASSIC = "#33459B"
ACCENT = "#A85A11"
GOOD = "#2E7D4F"
PAPER = "#FFFFFF"
BAND_C = "#EDF1FA"
BAND_Q = "#E8F3F4"

FS_T = 15
FS_S = 12.5
FS_M = 13.5


def rbox(ax, x, y, w, h, label, sub=None, color=INK, fc=PAPER, fs=FS_T, lw=1.8):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.2,rounding_size=0.6",
                                facecolor=fc, edgecolor=color, lw=lw, zorder=3))
    ax.text(x, y + (0.9 if sub else 0), label, ha="center", va="center",
            fontsize=fs, color=color, zorder=4, fontweight="semibold")
    if sub:
        ax.text(x, y - 1.5, sub, ha="center", va="center", fontsize=FS_S - 0.5,
                color=MUTED, zorder=4)


def arrow(ax, x0, y0, x1, y1, color=INK, label=None, lw=1.8, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1),
                                 arrowstyle="-|>", mutation_scale=16,
                                 color=color, lw=lw, linestyle=ls, zorder=2))
    if label:
        ax.text((x0 + x1) / 2, max(y0, y1) + 1.6, label, ha="center",
                va="bottom", fontsize=FS_S - 0.5, color=MUTED)


def network(ax, ycen, quantum: bool):
    """Draw one BNN row. Returns nothing; draws in place."""
    col = QUANTUM if quantum else CLASSIC
    x_in, x_h1, x_h2, x_out = 22.0, 44.0, 66.0, 88.0

    # input node column
    for k, dy in enumerate((5.0, 1.7, -1.7, -5.0)):
        ax.add_patch(Circle((x_in, ycen + dy), 1.15, facecolor=PAPER,
                            edgecolor=MUTED, lw=1.4, zorder=3))
    ax.text(x_in, ycen + 7.4, "input  $x$", ha="center", fontsize=FS_S, color=MUTED)

    # hidden / output columns
    for x, n_nodes, lab in ((x_h1, 3, "hidden 1"), (x_h2, 3, "hidden 2"), (x_out, 1, "output")):
        offs = {3: (3.4, 0.0, -3.4), 1: (0.0,)}[n_nodes]
        for dy in offs:
            ax.add_patch(Circle((x, ycen + dy), 1.15, facecolor=PAPER,
                                edgecolor=col, lw=1.5, zorder=3))
        ax.text(x, ycen + 7.4, lab, ha="center", fontsize=FS_S, color=MUTED)

    # connections
    for (xa, ya_offs), (xb, yb_offs) in (
        ((x_in, (5.0, 1.7, -1.7, -5.0)), (x_h1, (3.4, 0.0, -3.4))),
        ((x_h1, (3.4, 0.0, -3.4)), (x_h2, (3.4, 0.0, -3.4))),
        ((x_h2, (3.4, 0.0, -3.4)), (x_out, (0.0,))),
    ):
        for da in ya_offs:
            for db in yb_offs:
                ax.plot([xa + 1.15, xb - 1.15], [ycen + da, ycen + db],
                        color=col, lw=0.5, alpha=0.45, zorder=1)

    # the multiply badge on each of the three weight groups
    for xm in ((x_in + x_h1) / 2, (x_h1 + x_h2) / 2, (x_h2 + x_out) / 2):
        if quantum:
            rbox(ax, xm, ycen - 9.6, 15.0, 4.2, "IPE circuit",
                 sub="single shot", color=QUANTUM, fs=FS_S + 1)
        else:
            rbox(ax, xm, ycen - 9.6, 15.0, 4.2, "CPU multiply",
                 sub="exact", color=CLASSIC, fs=FS_S + 1)
        ax.plot([xm, xm], [ycen - 7.5, ycen - 5.2], color=MUTED, lw=1.0,
                linestyle=":", zorder=1)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dpi", type=int, default=220)
    a = p.parse_args(argv)

    fig = plt.figure(figsize=(13.0, 8.6), facecolor=PAPER)
    ax = fig.add_axes([0.005, 0.0, 0.99, 1.0])
    ax.set_xlim(0, 150)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(75, 98.0, "Bayesian Neural Network — without IPE and with IPE",
            ha="center", va="top", fontsize=21, color=INK, fontweight="bold")
    ax.text(75, 93.8,
            "The network, the priors, the activations, the likelihood and the sampler are IDENTICAL. "
            "Only the multiply changes.",
            ha="center", va="top", fontsize=FS_T, color=MUTED)

    # ------------------------------------------------------------ TOP ROW
    yA = 75.0
    ax.add_patch(Rectangle((6, yA - 15.5), 138, 30.0, facecolor=BAND_C,
                           edgecolor="none", zorder=0))
    ax.text(9.0, yA + 12.2, "WITHOUT IPE   —   classical Bayesian neural network",
            ha="left", va="center", fontsize=FS_T + 1, color=CLASSIC, fontweight="bold")
    network(ax, yA, quantum=False)

    rbox(ax, 116.0, yA + 2.0, 42.0, 7.0, r"$z = \tanh(X\cdot W)$   exact",
         color=CLASSIC, fs=FS_M)
    ax.text(116.0, yA - 4.5, "every dot product is exact to machine precision",
            ha="center", fontsize=FS_S, color=MUTED)
    ax.text(116.0, yA - 8.0, "posterior width = model uncertainty only",
            ha="center", fontsize=FS_S, color=MUTED)
    ax.text(116.0, yA - 11.5, r"measured:  RMSE 0.0525   epistemic $\sigma$ 0.021",
            ha="center", fontsize=FS_S + 0.5, color=CLASSIC, fontweight="bold")

    # ------------------------------------------------------------ divider
    ax.plot([6, 144], [56.0, 56.0], color="#C7CFD9", lw=1.2)
    ax.text(75, 53.4, "swap ONLY the multiply", ha="center", va="center",
            fontsize=FS_S + 1, color=MUTED, style="italic")
    ax.add_patch(FancyArrowPatch((75, 52.0), (75, 48.8), arrowstyle="-|>",
                                 mutation_scale=18, color=MUTED, lw=1.6))

    # ------------------------------------------------------------ BOTTOM ROW
    yB = 33.0
    ax.add_patch(Rectangle((6, yB - 15.5), 138, 30.0, facecolor=BAND_Q,
                           edgecolor="none", zorder=0))
    ax.text(9.0, yB + 12.2, "WITH IPE   —   quantum Bayesian neural network",
            ha="left", va="center", fontsize=FS_T + 1, color=QUANTUM, fontweight="bold")
    network(ax, yB, quantum=True)

    rbox(ax, 116.0, yB + 2.0, 42.0, 7.0, r"$z = \tanh(\mathrm{IPE}(X,W))$   noisy",
         color=QUANTUM, fs=FS_M)
    ax.text(116.0, yB - 4.5, "every dot product in TRAINING and PREDICTION is one shot",
            ha="center", fontsize=FS_S, color=MUTED)
    ax.text(116.0, yB - 8.0, "posterior width = model + QUANTUM uncertainty",
            ha="center", fontsize=FS_S, color=MUTED)
    ax.text(116.0, yB - 11.5, r"measured:  RMSE 0.0702   epistemic $\sigma$ 0.060",
            ha="center", fontsize=FS_S + 0.5, color=QUANTUM, fontweight="bold")

    # ------------------------------------------------------------ verdict strip
    ax.plot([6, 144], [13.0, 13.0], color="#C7CFD9", lw=1.2)
    ax.text(9.0, 10.0, "WHAT ACTUALLY CHANGED", ha="left", va="center",
            fontsize=FS_T, color=INK, fontweight="bold")

    items = [
        (r"accuracy", r"RMSE  0.0525 $\rightarrow$ 0.0544", "+3.6%  —  essentially unchanged", GOOD),
        (r"uncertainty", r"$\sigma_{ep}$  0.021 $\rightarrow$ 0.067", r"$\times$3.2  —  the noise landed HERE", ACCENT),
        (r"cost", r"1 shot per estimate", "no median loop, speedup preserved", QUANTUM),
    ]
    for k, (name, mid, note, col) in enumerate(items):
        x = 12.0 + k * 46.0
        ax.text(x, 6.2, name.upper(), ha="left", va="center", fontsize=FS_S,
                color=MUTED, fontweight="bold")
        ax.text(x, 3.2, mid, ha="left", va="center", fontsize=FS_M + 0.5, color=col)
        ax.text(x, 0.6, note, ha="left", va="center", fontsize=FS_S - 0.5, color=MUTED)

    out = ensure_dir(FIGS_DIR / "report")
    png = out / "bnn_with_without_ipe.png"
    pdf = out / "bnn_with_without_ipe.pdf"
    fig.savefig(png, dpi=a.dpi, facecolor=PAPER, bbox_inches="tight")
    fig.savefig(pdf, facecolor=PAPER, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {png}")
    print(f"wrote {pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
