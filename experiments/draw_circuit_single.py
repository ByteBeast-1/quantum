"""The single, self-contained QBNN Inner-Product-Estimation circuit diagram.

One diagram, not four panels. The A operator is expanded inline because that is
where the inner product actually enters the quantum state; Q and the inverse QFT
are shown as labelled blocks with their definitions given in the strip below,
which keeps the main circuit readable at page width.

Sized and typeset so it stays legible when scaled to 6.5 inches in a document.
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

INK = "#12161F"
MUTED = "#5B6675"
QUANTUM = "#0E6F7C"
CLASSIC = "#33459B"
ACCENT = "#A85A11"
PAPER = "#FFFFFF"
BAND = "#EEF2F6"

# type sizes chosen for legibility after ~0.5x downscale into a document
FS_WIRE = 15
FS_GATE = 17
FS_SMALL = 12.5
FS_STAGE = 14
FS_MATH = 13.5


def wire(ax, y, x0, x1, color=INK, lw=1.6, double=False):
    if double:
        ax.plot([x0, x1], [y + 0.30, y + 0.30], color=color, lw=1.1, zorder=1)
        ax.plot([x0, x1], [y - 0.30, y - 0.30], color=color, lw=1.1, zorder=1)
    else:
        ax.plot([x0, x1], [y, y], color=color, lw=lw, zorder=1)


def gate(ax, x, y, label, w=4.0, h=3.4, color=INK, fs=FS_GATE, lw=1.8):
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, facecolor=PAPER,
                           edgecolor=color, lw=lw, zorder=3))
    ax.text(x, y, label, ha="center", va="center", fontsize=fs, color=color,
            zorder=4, fontweight="medium")


def block(ax, x, ytop, ybot, label, w=8.0, color=INK, fs=FS_GATE, sub=None, lw=2.0):
    ax.add_patch(FancyBboxPatch((x - w / 2, ybot), w, ytop - ybot,
                                boxstyle="round,pad=0.15,rounding_size=0.5",
                                facecolor=PAPER, edgecolor=color, lw=lw, zorder=3))
    ax.text(x, (ytop + ybot) / 2 + (1.0 if sub else 0), label, ha="center",
            va="center", fontsize=fs, color=color, zorder=4, fontweight="semibold")
    if sub:
        ax.text(x, (ytop + ybot) / 2 - 1.6, sub, ha="center", va="center",
                fontsize=FS_SMALL - 1, color=MUTED, zorder=4)


def ctrl(ax, x, y_ctrl, y_target, color=INK, open_circle=False, ms=11):
    ax.plot([x, x], [y_ctrl, y_target], color=color, lw=1.7, zorder=2)
    ax.plot([x], [y_ctrl], marker="o", ms=ms, zorder=4,
            markerfacecolor=PAPER if open_circle else color,
            markeredgecolor=color, markeredgewidth=1.8)


def meter(ax, x, y, w=4.2, h=3.4, color=ACCENT):
    import math
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, facecolor=PAPER,
                           edgecolor=color, lw=1.8, zorder=3))
    th = [i * math.pi / 40 for i in range(41)]
    ax.plot([x + 1.25 * math.cos(t) for t in th],
            [y - 0.75 + 1.5 * math.sin(t) for t in th],
            color=color, lw=1.5, zorder=4)
    ax.plot([x, x + 0.95], [y - 0.75, y + 1.05], color=color, lw=1.5, zorder=4)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dpi", type=int, default=220)
    a = p.parse_args(argv)

    fig = plt.figure(figsize=(13.0, 8.0), facecolor=PAPER)
    ax = fig.add_axes([0.005, 0.0, 0.99, 1.0])
    ax.set_xlim(0, 150)
    ax.set_ylim(0, 98)
    ax.axis("off")

    # ---------------------------------------------------------------- title
    ax.text(75, 96.0, "QBNN — Inner Product Estimation Circuit",
            ha="center", va="top", fontsize=22, color=INK, fontweight="bold")
    ax.text(75, 91.5,
            r"One execution estimates one dot product $\langle u,v\rangle$ — "
            r"the operation a classical layer computes as $X\cdot W$",
            ha="center", va="top", fontsize=FS_STAGE, color=MUTED)

    # ---------------------------------------------------------------- geometry
    yp = [76.0, 71.0, 66.0, 61.0]     # precision qubits
    ya = 51.0                          # ancilla
    yd = [45.0, 40.0]                  # data qubits
    yc = 29.5                          # classical wire
    x0, x1 = 21.0, 133.0

    # stage bands
    bands = [
        (24.5, 31.5, "1", "superposition"),
        (33.0, 62.0, "2", "encode + Hadamard test"),
        (63.5, 99.0, "3", "amplitude estimation"),
        (100.5, 113.5, "4", "phase decode"),
        (115.0, 126.0, "5", "measure"),
    ]
    for bx0, bx1, nlab, note in bands:
        ax.add_patch(Rectangle((bx0, 38.5), bx1 - bx0, 42.0, facecolor=BAND,
                               edgecolor="none", zorder=0))
        ax.text((bx0 + bx1) / 2, 85.0, f"STAGE {nlab}", ha="center", va="bottom",
                fontsize=12.5, color=MUTED, fontweight="bold")
        ax.text((bx0 + bx1) / 2, 82.4, note, ha="center", va="bottom",
                fontsize=11.5, color=MUTED)

    # ---------------------------------------------------------------- wires
    for i, y in enumerate(yp):
        wire(ax, y, x0, x1)
        ax.text(x0 - 1.6, y, f"$q_{i}$  prec$_{i}$", ha="right", va="center",
                fontsize=FS_WIRE, color=INK)
        ax.text(x0 - 1.6, y + 2.4, r"$|0\rangle$", ha="right", va="center",
                fontsize=FS_SMALL, color=MUTED, style="italic")
    wire(ax, ya, x0, x1, color=QUANTUM, lw=1.9)
    ax.text(x0 - 1.6, ya, r"$q_4$  anc", ha="right", va="center",
            fontsize=FS_WIRE, color=QUANTUM)
    ax.text(x0 - 1.6, ya + 2.4, r"$|0\rangle$", ha="right", va="center",
            fontsize=FS_SMALL, color=QUANTUM, style="italic")
    for i, y in enumerate(yd):
        wire(ax, y, x0, x1, color=QUANTUM, lw=1.9)
        ax.text(x0 - 1.6, y, f"$q_{5+i}$  data$_{i}$", ha="right", va="center",
                fontsize=FS_WIRE, color=QUANTUM)
        ax.text(x0 - 1.6, y + 2.4, r"$|0\rangle$", ha="right", va="center",
                fontsize=FS_SMALL, color=QUANTUM, style="italic")
    wire(ax, yc, x0, x1, color=CLASSIC, double=True)
    ax.text(x0 - 1.6, yc, "$c$   bits", ha="right", va="center",
            fontsize=FS_WIRE, color=CLASSIC)
    ax.text(x0 + 1.4, yc + 1.7, "4", fontsize=FS_SMALL - 1, color=CLASSIC)

    # ---------------------------------------------------------------- stage 1
    for y in yp:
        gate(ax, 28.0, y, "$H$", w=3.6)

    # ---------------------------------------------------------------- stage 2 : A expanded
    gate(ax, 36.5, ya, "$H$", w=3.6, color=QUANTUM)

    block(ax, 44.5, yd[0] + 2.6, yd[1] - 2.6, r"$U_{\hat u}$", w=7.0,
          color=QUANTUM)
    ctrl(ax, 44.5, ya, yd[0] + 2.6, color=QUANTUM, open_circle=True)

    block(ax, 53.0, yd[0] + 2.6, yd[1] - 2.6, r"$U_{\hat v}$", w=7.0,
          color=QUANTUM)
    ax.text(48.75, 53.6, "amplitude-encode both vectors", ha="center",
            va="bottom", fontsize=11.5, color=MUTED)
    ctrl(ax, 53.0, ya, yd[0] + 2.6, color=QUANTUM)

    gate(ax, 57.3, ya, "$H$", w=3.4, color=QUANTUM)
    gate(ax, 61.2, ya, "$X$", w=3.4, color=QUANTUM)

    # ---------------------------------------------------------------- stage 3 : controlled Q^(2^j)
    qx = [69.0, 77.5, 86.0, 94.5]
    for j, (x, lab) in enumerate(zip(qx, ["$Q^{1}$", "$Q^{2}$", "$Q^{4}$", "$Q^{8}$"])):
        block(ax, x, ya + 2.8, yd[1] - 2.6, lab, w=7.2, color=QUANTUM)
        ctrl(ax, x, yp[j], ya + 2.8, color=QUANTUM)

    ax.text(81.75, 35.0, r"$2^{n}-1 = 15$ coherent repetitions inside ONE execution",
            ha="center", va="center", fontsize=12.5, color=QUANTUM)

    # ---------------------------------------------------------------- stage 4 : IQFT
    block(ax, 107.0, yp[0] + 2.6, yp[3] - 2.6, r"$QFT^{\dagger}$", w=8.4,
          color=CLASSIC)

    # ---------------------------------------------------------------- stage 5 : measure
    for y in yp:
        meter(ax, 120.5, y)
        ax.annotate("", xy=(120.5, yc + 0.9), xytext=(120.5, y - 1.9),
                    arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=1.2,
                                    shrinkA=0, shrinkB=0), zorder=2)

    # ---------------------------------------------------------------- output
    ax.annotate("", xy=(139.5, yc), xytext=(133.0, yc),
                arrowprops=dict(arrowstyle="-|>", color=CLASSIC, lw=1.8))
    ax.text(136.0, 76.5, "OUTPUT", ha="left", va="center", fontsize=FS_STAGE,
            color=INK, fontweight="bold")
    out_lines = [
        (r"$y \in \{0,\dots,2^{n}-1\}$", CLASSIC),
        (r"$\omega = y/2^{n}$", CLASSIC),
        (r"$\hat a = \sin^{2}(\pi\omega)$", CLASSIC),
        (r"$\langle\hat u,\hat v\rangle = 2\hat a - 1$", CLASSIC),
        (r"$\langle u,v\rangle = (2\hat a{-}1)\|u\|\|v\|$", INK),
    ]
    for k, (t, c) in enumerate(out_lines):
        ax.text(136.0, 71.5 - 4.6 * k, t, ha="left", va="center",
                fontsize=FS_MATH, color=c)

    # ---------------------------------------------------------------- definitions strip
    ax.plot([6, 144], [25.0, 25.0], color="#C7CFD9", lw=1.0)

    # box 1 : what A achieves
    ax.text(6.0, 22.5, r"WHAT $\mathcal{A}$ ACHIEVES", ha="left", va="top",
            fontsize=FS_STAGE, color=QUANTUM, fontweight="bold")
    ax.text(6.0, 18.3,
            r"$\frac{1}{\sqrt{2}}\left(|0\rangle|\hat u\rangle+|1\rangle|\hat v\rangle\right)"
            r"\;\rightarrow\;$  interfere",
            ha="left", va="center", fontsize=FS_MATH, color=INK)
    ax.text(6.0, 13.8,
            r"$P(\mathrm{anc}=0)=\frac{1+\langle\hat u,\hat v\rangle}{2}=a$",
            ha="left", va="center", fontsize=FS_MATH + 1, color=QUANTUM)
    ax.text(6.0, 9.6,
            "the inner product is now an amplitude",
            ha="left", va="center", fontsize=FS_SMALL, color=MUTED)
    ax.text(6.0, 5.8,
            r"$\circ$ control on $|0\rangle$    $\bullet$ control on $|1\rangle$",
            ha="left", va="center", fontsize=FS_SMALL, color=MUTED)

    # box 2 : Q definition
    ax.text(52.0, 22.5, r"THE GROVER OPERATOR  $Q$", ha="left", va="top",
            fontsize=FS_STAGE, color=QUANTUM, fontweight="bold")
    ax.text(52.0, 18.3,
            r"$Q=\mathcal{A}\,S_{0}\,\mathcal{A}^{\dagger}S_{\chi}$",
            ha="left", va="center", fontsize=FS_MATH + 2, color=INK)
    qdefs = [
        (r"$S_{\chi}$", "$Z$ on ancilla — marks the good state"),
        (r"$\mathcal{A}^{\dagger}$", "un-prepare"),
        (r"$S_{0}$", r"$X$ all $\rightarrow H \rightarrow$ MCX $\rightarrow H \rightarrow X$ all"),
        (r"$\mathcal{A}$", "re-prepare"),
    ]
    for k, (sym, txt) in enumerate(qdefs):
        ax.text(52.0, 14.2 - 3.0 * k, sym, ha="left", va="center",
                fontsize=FS_MATH, color=QUANTUM)
        ax.text(57.8, 14.2 - 3.0 * k, txt, ha="left", va="center",
                fontsize=FS_SMALL, color=MUTED)

    # box 3 : why this beats the median loop
    ax.text(103.0, 22.5, "WHY NOT JUST REPEAT?", ha="left", va="top",
            fontsize=FS_STAGE, color=ACCENT, fontweight="bold")
    lines3 = [
        (r"Measuring the ancilla repeatedly also gives $a$,", INK),
        (r"but needs $O(1/\epsilon^{2})$ executions.", INK),
        (r"That repetition IS the median loop.", INK),
        (r"Amplitude estimation spends it as coherent", ACCENT),
        (r"DEPTH inside one execution instead:", ACCENT),
        (r"depth $10\rightarrow18\rightarrow34\rightarrow66$ for $n=3,4,5,6$.", ACCENT),
    ]
    for k, (t, c) in enumerate(lines3):
        ax.text(103.0, 18.3 - 2.6 * k, t, ha="left", va="center",
                fontsize=FS_SMALL + 0.5, color=c)

    # footer
    ax.text(75, 1.2,
            "Every gate runs ONCE per estimate. No repetition, no median loop — "
            "the shot noise is absorbed by the Bayesian posterior.",
            ha="center", va="center", fontsize=FS_STAGE, color=QUANTUM,
            fontstyle="italic")

    out = ensure_dir(FIGS_DIR / "circuit")
    png = out / "qbnn_circuit_single.png"
    pdf = out / "qbnn_circuit_single.pdf"
    fig.savefig(png, dpi=a.dpi, facecolor=PAPER, bbox_inches="tight")
    fig.savefig(pdf, facecolor=PAPER, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {png}")
    print(f"wrote {pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
