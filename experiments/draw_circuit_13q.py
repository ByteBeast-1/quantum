"""The actual QBNN circuit at the project's default configuration.

Boston Housing, D = 13 features, n = 8 precision qubits:

    q0 - q7    precision / counting register   (8 qubits, measured)
    q8         ancilla                          (1 qubit, the "good" flag)
    q9 - q12   data register                    (4 qubits, holds u_hat OR v_hat)
    c          classical register               (8 bits)
    ----------------------------------------------------------------
    TOTAL      13 qubits,  depth 258,  273 operations   [measured]

One point this diagram makes explicit because it is the most commonly
misunderstood part: there is NO separate "input register" and "weight
register". The SAME four data qubits hold the input row u_hat in one branch of
the superposition and the weight column v_hat in the other. The ancilla is what
selects between them, and the interference between those two branches is what
produces the inner product.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch

from qbnn.config import FIGS_DIR, ensure_dir

INK = "#141821"
MUTED = "#68727F"
PREC = "#33459B"
ANC = "#B4571A"
DATA = "#0E6F7C"
PAPER = "#FFFFFF"
BANDC = "#EEF2F7"

FS_W = 12.5     # wire label
FS_G = 13       # gate glyph
FS_S = 10.5     # small note
FS_ST = 12.5    # stage caption


def wire(ax, y, x0, x1, color, lw=1.5, double=False):
    if double:
        ax.plot([x0, x1], [y + 0.5, y + 0.5], color=color, lw=1.0, zorder=1)
        ax.plot([x0, x1], [y - 0.5, y - 0.5], color=color, lw=1.0, zorder=1)
    else:
        ax.plot([x0, x1], [y, y], color=color, lw=lw, zorder=1)


def gate(ax, x, y, txt, w=5.0, h=5.0, color=INK, fs=FS_G):
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, facecolor=PAPER,
                           edgecolor=color, lw=1.8, zorder=4))
    ax.text(x, y, txt, ha="center", va="center", fontsize=fs, color=color,
            fontweight="bold", zorder=5)


def blk(ax, x, ytop, ybot, txt, w=8.0, color=DATA, fs=FS_G, sub=None):
    ax.add_patch(FancyBboxPatch((x - w / 2, ybot), w, ytop - ybot,
                                boxstyle="round,pad=0.2,rounding_size=0.6",
                                facecolor=PAPER, edgecolor=color, lw=2.0, zorder=4))
    ax.text(x, (ytop + ybot) / 2 + (1.6 if sub else 0), txt, ha="center",
            va="center", fontsize=fs, color=color, fontweight="bold", zorder=5)
    if sub:
        ax.text(x, (ytop + ybot) / 2 - 2.2, sub, ha="center", va="center",
                fontsize=FS_S - 0.5, color=MUTED, zorder=5)


def ctrl(ax, x, yc, yt, color=INK, open_c=False, ms=8):
    ax.plot([x, x], [yc, yt], color=color, lw=1.5, zorder=3)
    ax.plot([x], [yc], marker="o", ms=ms, zorder=5,
            markerfacecolor=PAPER if open_c else color,
            markeredgecolor=color, markeredgewidth=1.7)


def meter(ax, x, y, w=5.4, h=5.0, color=ANC):
    import math
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, facecolor=PAPER,
                           edgecolor=color, lw=1.8, zorder=4))
    th = [i * math.pi / 30 for i in range(31)]
    ax.plot([x + 1.6 * math.cos(t) for t in th],
            [y - 1.0 + 1.9 * math.sin(t) for t in th], color=color, lw=1.3, zorder=5)
    ax.plot([x, x + 1.2], [y - 1.0, y + 1.4], color=color, lw=1.3, zorder=5)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dpi", type=int, default=210)
    a = p.parse_args(argv)

    fig = plt.figure(figsize=(18.0, 12.5), facecolor=PAPER)
    ax = fig.add_axes([0.004, 0.0, 0.992, 1.0])
    ax.set_xlim(0, 212)
    ax.set_ylim(-1, 122)
    ax.axis("off")

    ax.text(104, 121, "The QBNN Circuit — 13 Qubits", ha="center", va="top",
            fontsize=25, color=INK, fontweight="bold")
    ax.text(104, 116.4,
            "Boston, D = 13 features, n = 8 precision qubits   |   "
            "measured: depth 258, 273 operations, ONE execution per dot product",
            ha="center", va="top", fontsize=13, color=MUTED)

    # ---------------------------------------------------------- geometry
    yp = [100 - 5.4 * i for i in range(8)]      # q0..q7  precision
    ya = 50.0                                   # q8      ancilla
    yd = [39.0, 33.5, 28.0, 22.5]               # q9..q12 data
    yc = 12.5                                   # classical
    x0, x1 = 52.0, 176.0

    # register bands
    ax.add_patch(Rectangle((8, yp[-1] - 5), 190, (yp[0] - yp[-1]) + 11,
                           facecolor=BANDC, edgecolor="#C9D4E2", lw=1.0, zorder=0))
    ax.add_patch(Rectangle((8, yd[-1] - 5), 190, (ya - yd[-1]) + 11,
                           facecolor="#E6F2F3", edgecolor="#B4D5D9", lw=1.0, zorder=0))

    # wires + labels
    for i, y in enumerate(yp):
        wire(ax, y, x0, x1, PREC)
        ax.text(x0 - 2.0, y, f"q{i}", ha="right", va="center", fontsize=FS_W,
                color=PREC, fontweight="bold")
        ax.text(x0 - 8.5, y, r"$|0\rangle$", ha="right", va="center",
                fontsize=FS_S, color=MUTED)
    wire(ax, ya, x0, x1, ANC, lw=1.8)
    ax.text(x0 - 2.0, ya, "q8", ha="right", va="center", fontsize=FS_W,
            color=ANC, fontweight="bold")
    ax.text(x0 - 8.5, ya, r"$|0\rangle$", ha="right", va="center",
            fontsize=FS_S, color=MUTED)
    for i, y in enumerate(yd):
        wire(ax, y, x0, x1, DATA, lw=1.8)
        ax.text(x0 - 2.0, y, f"q{9+i}", ha="right", va="center", fontsize=FS_W,
                color=DATA, fontweight="bold")
        ax.text(x0 - 8.5, y, r"$|0\rangle$", ha="right", va="center",
                fontsize=FS_S, color=MUTED)
    wire(ax, yc, x0, x1, PREC, double=True)
    ax.text(x0 - 2.0, yc, "c", ha="right", va="center", fontsize=FS_W,
            color=PREC, fontweight="bold")
    ax.text(x0 + 2.0, yc + 2.2, "8", fontsize=FS_S - 1, color=PREC)

    # register names sit INSIDE their band, so a crop cannot orphan them
    ax.text(11, yp[0] + 4.0, "PRECISION REGISTER   —   8 qubits   (the only ones measured)",
            ha="left", va="center", fontsize=FS_S + 1.5, color=PREC, fontweight="bold")
    ax.text(11, ya + 4.5, "ANCILLA   —   1 qubit   (selects which vector is loaded)",
            ha="left", va="center", fontsize=FS_S + 1.5, color=ANC, fontweight="bold")
    ax.text(11, yd[0] + 4.0, "DATA REGISTER   —   4 qubits   (holds u-hat OR v-hat)",
            ha="left", va="center", fontsize=FS_S + 1.5, color=DATA, fontweight="bold")

    # ---------------------------------------------------------- stage 1
    for y in yp:
        gate(ax, 59, y, "H", w=4.6, h=4.6, color=PREC)

    # ---------------------------------------------------------- stage 2 : A
    gate(ax, 69, ya, "H", w=4.6, h=4.6, color=ANC)
    blk(ax, 78, yd[0] + 3.0, yd[-1] - 3.0, r"$U_{\hat u}$", w=8.6, color=DATA)
    ctrl(ax, 78, ya, yd[0] + 3.0, color=DATA, open_c=True)
    blk(ax, 89, yd[0] + 3.0, yd[-1] - 3.0, r"$U_{\hat v}$", w=8.6, color=DATA)
    ctrl(ax, 89, ya, yd[0] + 3.0, color=DATA)
    gate(ax, 97, ya, "H", w=4.6, h=4.6, color=ANC)
    gate(ax, 103, ya, "X", w=4.6, h=4.6, color=ANC)

    # ---------------------------------------------------------- stage 3 : Q powers
    qx = [112 + 6.6 * i for i in range(8)]
    pw = ["1", "2", "4", "8", "16", "32", "64", "128"]
    for j, (x, e) in enumerate(zip(qx, pw)):
        blk(ax, x, ya + 3.2, yd[-1] - 3.0, f"$Q^{{{e}}}$", w=5.6, color=DATA, fs=11)
        ctrl(ax, x, yp[j], ya + 3.2, color=DATA, ms=6.5)

    # ---------------------------------------------------------- stage 4 : IQFT
    blk(ax, 163, yp[0] + 3.4, yp[-1] - 3.4, r"$QFT^{\dagger}$", w=9.0, color=PREC)

    # ---------------------------------------------------------- stage 5 : measure
    for y in yp:
        meter(ax, 174, y)
        ax.annotate("", xy=(174, yc + 1.2), xytext=(174, y - 2.8),
                    arrowprops=dict(arrowstyle="-|>", color=ANC, lw=1.0,
                                    shrinkA=0, shrinkB=0), zorder=2)

    # ---------------------------------------------------------- stage captions
    caps = [
        (59, "1  superposition", r"$2^8 = 256$ phase values"),
        (86, "2  load BOTH vectors", "same 4 qubits, two branches"),
        (135, "3  amplitude estimation", r"$2^8-1 = 255$ controlled-$Q$"),
        (170, "4-5  decode + measure", "inverse QFT, then 8 bits"),
    ]
    for x, t, s in caps:
        ax.text(x, 112.0, t, ha="center", va="center", fontsize=FS_ST,
                color=INK, fontweight="bold")
        ax.text(x, 108.4, s, ha="center", va="center", fontsize=FS_S, color=MUTED)

    # ---------------------------------------------------------- right column
    ax.text(182, 98, "OUTPUT", ha="left", va="center", fontsize=13,
            color=INK, fontweight="bold")
    for k, (t, c) in enumerate([
            (r"$y \in \{0 \ldots 255\}$", PREC),
            (r"$\omega = y / 256$", PREC),
            (r"$\hat a = \sin^{2}(\pi\omega)$", PREC),
            (r"$\langle\hat u,\hat v\rangle = 2\hat a - 1$", DATA),
            (r"$\langle u,v\rangle = (2\hat a{-}1)\|u\|\|v\|$", INK)]):
        ax.text(182, 92.5 - 5.0 * k, t, ha="left", va="center", fontsize=11.5, color=c)

    # ---------------------------------------------------------- the key point
    ax.text(104, 6.0,
            "THE DATA REGISTER IS NOT AN \"INPUT REGISTER\".  The same 4 qubits hold the input row "
            r"$\hat u$ in one branch and the weight column $\hat v$ in the other —",
            ha="center", va="center", fontsize=12.5, color=DATA, fontweight="bold")
    ax.text(104, 2.2,
            "the ancilla q8 selects which. Their interference is what produces the inner product. "
            "13 features are zero-padded to 16 amplitude slots.",
            ha="center", va="center", fontsize=12.5, color=MUTED)

    out = ensure_dir(FIGS_DIR / "circuit")
    png = out / "qbnn_circuit_13qubit.png"
    pdf = out / "qbnn_circuit_13qubit.pdf"
    fig.savefig(png, dpi=a.dpi, facecolor=PAPER, bbox_inches="tight", pad_inches=0.35)
    fig.savefig(pdf, facecolor=PAPER, bbox_inches="tight", pad_inches=0.35)
    plt.close(fig)
    print(f"wrote {png}")
    print(f"wrote {pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
