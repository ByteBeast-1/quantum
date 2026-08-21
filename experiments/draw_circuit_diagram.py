"""Generate the fully annotated QBNN Inner-Product-Estimation circuit diagram.

Draws every qubit from input to output, every gate with standard notation, and
the quantum state after each stage. Four panels:

    Panel 1  top-level circuit, stage by stage, with state kets
    Panel 2  the A operator expanded  (amplitude encoding + Hadamard test)
    Panel 3  the Grover operator Q expanded  (Q = A S_0 A^dag S_chi)
    Panel 4  the inverse QFT expanded, plus the classical decode chain

Configuration drawn: n = 4 precision qubits, D = 4 features -> m = 2 data
qubits, giving a 7-qubit register. Regenerate with different sizes via --n/--m.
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

# ----------------------------------------------------------------- palette
INK = "#12161F"
MUTED = "#5B6675"
QUANTUM = "#0E6F7C"      # the parts that inject / carry shot noise
CLASSIC = "#33459B"      # classical / decoding
ACCENT = "#A85A11"       # measurement, collapse
PAPER = "#FFFFFF"
FAINT = "#EDF1F5"

FS_WIRE = 11.5
FS_GATE = 12
FS_NOTE = 10
FS_STAGE = 11.5
FS_TITLE = 15


# ----------------------------------------------------------------- helpers
def wire(ax, y, x0, x1, color=INK, lw=1.3, double=False):
    if double:
        ax.plot([x0, x1], [y + 0.06, y + 0.06], color=color, lw=0.9, zorder=1)
        ax.plot([x0, x1], [y - 0.06, y - 0.06], color=color, lw=0.9, zorder=1)
    else:
        ax.plot([x0, x1], [y, y], color=color, lw=lw, zorder=1)


def gate(ax, x, y, label, w=2.6, h=0.62, color=INK, fc=PAPER, fs=FS_GATE,
         lw=1.4, sub=None):
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, facecolor=fc,
                           edgecolor=color, lw=lw, zorder=3))
    ax.text(x, y + (0.09 if sub else 0), label, ha="center", va="center",
            fontsize=fs, color=color, zorder=4, fontweight="medium")
    if sub:
        ax.text(x, y - 0.16, sub, ha="center", va="center", fontsize=FS_NOTE - 1.2,
                color=MUTED, zorder=4)


def multigate(ax, x, y0, y1, label, w=3.2, color=INK, fc=PAPER, fs=FS_GATE,
              sub=None, lw=1.6):
    """A box spanning several wires."""
    top, bot = max(y0, y1) + 0.45, min(y0, y1) - 0.45
    ax.add_patch(FancyBboxPatch((x - w / 2, bot), w, top - bot,
                                boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=fc, edgecolor=color, lw=lw, zorder=3))
    ax.text(x, (top + bot) / 2 + (0.14 if sub else 0), label, ha="center",
            va="center", fontsize=fs, color=color, zorder=4, fontweight="semibold")
    if sub:
        ax.text(x, (top + bot) / 2 - 0.22, sub, ha="center", va="center",
                fontsize=FS_NOTE - 1, color=MUTED, zorder=4)


def ctrl(ax, x, y_ctrl, y_target, color=INK, open_circle=False, r=0.09, ms=7.5):
    """Control dot + vertical link. Marker is drawn in SCREEN space (plot marker)
    rather than as a data-space Circle, which would render as an ellipse
    whenever the axes x/y scales differ."""
    ax.plot([x, x], [y_ctrl, y_target], color=color, lw=1.3, zorder=2)
    ax.plot([x], [y_ctrl], marker="o", ms=ms, zorder=4,
            markerfacecolor=PAPER if open_circle else color,
            markeredgecolor=color, markeredgewidth=1.3)


def meter(ax, x, y, color=ACCENT, w=1.6, h=0.62):
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, facecolor=PAPER,
                           edgecolor=color, lw=1.5, zorder=3))
    th = [i * 3.14159 / 40 for i in range(41)]
    import math
    xs = [x + 0.42 * math.cos(t) for t in th]
    ys = [y - 0.13 + 0.30 * math.sin(t) for t in th]
    ax.plot(xs, ys, color=color, lw=1.2, zorder=4)
    ax.plot([x, x + 0.30], [y - 0.13, y + 0.22], color=color, lw=1.2, zorder=4)


def stage_band(ax, x0, x1, ytop, ybot, title, note, color=MUTED):
    ax.add_patch(Rectangle((x0, ybot), x1 - x0, ytop - ybot, facecolor=FAINT,
                           edgecolor="none", zorder=0, alpha=0.75))
    ax.text((x0 + x1) / 2, ytop + 0.30, title, ha="center", va="bottom",
            fontsize=FS_STAGE, color=color, fontweight="semibold")
    if note:
        ax.text((x0 + x1) / 2, ytop + 0.06, note, ha="center", va="bottom",
                fontsize=FS_NOTE - 0.5, color=MUTED)


def ket(ax, x, y, text, color=MUTED, fs=FS_NOTE, ha="center"):
    ax.text(x, y, text, ha=ha, va="center", fontsize=fs, color=color,
            zorder=5, style="italic")


def clean(ax, xlim, ylim, title=None):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    if title:
        ax.text(xlim[0], ylim[1] - 0.15, title, ha="left", va="top",
                fontsize=FS_TITLE, color=INK, fontweight="bold")


# ----------------------------------------------------------------- panel 1
def panel_main(ax, n=4, m=2):
    """Top-level circuit with stage annotations and state kets."""
    yp = [9.0 - 0.85 * i for i in range(n)]     # precision wires
    ya = 4.6                                     # ancilla
    yd = [3.4, 2.6]                              # data wires
    yc = 1.5                                     # classical wire
    x0, x1 = 7.0, 62.0

    clean(ax, (-1, 68), (0.6, 11.6),
          "PANEL 1 — Inner Product Estimation: top-level circuit")
    ax.text(-1, 10.75,
            "Estimates  ⟨u,v⟩  for two feature/weight vectors in ONE circuit execution. "
            "Register: n=4 precision + 1 ancilla + m=2 data  =  7 qubits.",
            ha="left", va="top", fontsize=FS_NOTE + 0.5, color=MUTED)

    # stage bands
    stage_band(ax, 9.5, 15.5, 9.8, 1.9, "STAGE 1", "superposition")
    stage_band(ax, 16.5, 23.5, 9.8, 1.9, "STAGE 2", "encode + Hadamard test")
    stage_band(ax, 24.5, 45.5, 9.8, 1.9, "STAGE 3", "amplitude estimation")
    stage_band(ax, 46.5, 53.5, 9.8, 1.9, "STAGE 4", "phase decode")
    stage_band(ax, 54.5, 60.5, 9.8, 1.9, "STAGE 5", "measurement")

    # wires + labels + input kets
    for i, y in enumerate(yp):
        wire(ax, y, x0, x1)
        ax.text(x0 - 0.5, y, f"$q_{i}$  prec$_{i}$", ha="right", va="center",
                fontsize=FS_WIRE, color=INK)
        ket(ax, x0 - 0.2, y + 0.30, r"$|0\rangle$", ha="right")
    wire(ax, ya, x0, x1, color=QUANTUM, lw=1.5)
    ax.text(x0 - 0.5, ya, f"$q_{n}$  anc", ha="right", va="center",
            fontsize=FS_WIRE, color=QUANTUM)
    ket(ax, x0 - 0.2, ya + 0.30, r"$|0\rangle$", ha="right", color=QUANTUM)
    for i, y in enumerate(yd):
        wire(ax, y, x0, x1, color=QUANTUM, lw=1.5)
        ax.text(x0 - 0.5, y, f"$q_{n+1+i}$  data$_{i}$", ha="right", va="center",
                fontsize=FS_WIRE, color=QUANTUM)
        ket(ax, x0 - 0.2, y + 0.30, r"$|0\rangle$", ha="right", color=QUANTUM)
    wire(ax, yc, x0, x1, color=CLASSIC, double=True)
    ax.text(x0 - 0.5, yc, "$c$  bits", ha="right", va="center",
            fontsize=FS_WIRE, color=CLASSIC)
    ax.text(x0 + 0.55, yc + 0.33, f"{n}", fontsize=FS_NOTE - 1, color=CLASSIC)

    # STAGE 1 : Hadamards
    for y in yp:
        gate(ax, 12.5, y, "$H$", w=1.5)
    ax.text(12.5, 1.05, r"$\frac{1}{\sqrt{2^n}}\sum_{y=0}^{15}|y\rangle$",
            ha="center", va="center", fontsize=FS_NOTE + 1, color=MUTED)

    # STAGE 2 : A operator
    multigate(ax, 20.0, ya, yd[1], "$\\mathcal{A}$", w=3.6, color=QUANTUM,
              sub="see Panel 2")
    ax.text(20.0, 1.05,
            r"$\sqrt{a}\,|good\rangle+\sqrt{1-a}\,|bad\rangle$",
            ha="center", va="center", fontsize=FS_NOTE + 1, color=QUANTUM)
    ax.text(20.0, 0.62, r"$a=\frac{1+\langle \hat u,\hat v\rangle}{2}$",
            ha="center", va="center", fontsize=FS_NOTE + 1, color=QUANTUM)

    # STAGE 3 : controlled Grover powers
    xs = [28.0, 33.5, 39.0, 44.0]
    powers = ["$Q^{1}$", "$Q^{2}$", "$Q^{4}$", "$Q^{8}$"]
    for j, (x, p) in enumerate(zip(xs, powers)):
        multigate(ax, x, ya, yd[1], p, w=3.0, color=QUANTUM, sub=None)
        ctrl(ax, x, yp[j], ya + 0.45, color=QUANTUM)
    ax.text(35.0, 1.05,
            r"controlled $Q^{2^j}$ — $2^n-1=15$ coherent repetitions",
            ha="center", va="center", fontsize=FS_NOTE + 0.5, color=QUANTUM)
    ax.text(35.0, 0.62,
            "this replaces the classical median loop — see Panel 3",
            ha="center", va="center", fontsize=FS_NOTE - 0.5, color=MUTED)

    # STAGE 4 : IQFT
    multigate(ax, 50.0, yp[0], yp[-1], "$QFT^{\\dagger}$", w=3.6, color=CLASSIC,
              sub="see Panel 4")
    ax.text(50.0, 1.05, r"phase $\to$ binary integer $y$", ha="center",
            va="center", fontsize=FS_NOTE + 0.5, color=CLASSIC)

    # STAGE 5 : measurement
    for i, y in enumerate(yp):
        meter(ax, 57.5, y)
        ax.annotate("", xy=(57.5, yc + 0.18), xytext=(57.5, y - 0.32),
                    arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=1.0,
                                    shrinkA=0, shrinkB=0), zorder=2)
    ax.text(57.5, 1.05, "collapse", ha="center", va="center",
            fontsize=FS_NOTE, color=ACCENT)
    ax.text(57.5, 0.62, "THE noise source", ha="center", va="center",
            fontsize=FS_NOTE - 1.0, color=ACCENT, fontweight="bold")

    # output decode
    ax.annotate("", xy=(66.5, yc), xytext=(62.5, yc),
                arrowprops=dict(arrowstyle="-|>", color=CLASSIC, lw=1.4))
    ax.text(63.0, 5.6, "OUTPUT", ha="left", va="center", fontsize=FS_STAGE,
            color=INK, fontweight="semibold")
    for k, line in enumerate([
            r"$y \in \{0,\dots,2^n-1\}$",
            r"$\omega = y/2^{n}$",
            r"$\hat a = \sin^{2}(\pi\omega)$",
            r"$\langle \hat u,\hat v\rangle = 2\hat a - 1$",
            r"$\langle u,v\rangle = (2\hat a{-}1)\,\|u\|\|v\|$"]):
        ax.text(63.0, 4.9 - 0.62 * k, line, ha="left", va="center",
                fontsize=FS_NOTE + 1, color=CLASSIC if k < 4 else INK)


# ----------------------------------------------------------------- panel 2
def panel_A(ax):
    """The A operator: amplitude encoding + Hadamard test."""
    ya, yd0, yd1 = 3.2, 2.1, 1.2
    x0, x1 = 8.0, 47.0
    clean(ax, (-1, 68), (0.2, 5.4),
          r"PANEL 2 — the $\mathcal{A}$ operator: amplitude encoding + Hadamard test")

    wire(ax, ya, x0, x1, color=QUANTUM, lw=1.5)
    wire(ax, yd0, x0, x1, color=QUANTUM, lw=1.5)
    wire(ax, yd1, x0, x1, color=QUANTUM, lw=1.5)
    ax.text(x0 - 0.5, ya, "anc", ha="right", va="center", fontsize=FS_WIRE, color=QUANTUM)
    ax.text(x0 - 0.5, yd0, "data$_0$", ha="right", va="center", fontsize=FS_WIRE, color=QUANTUM)
    ax.text(x0 - 0.5, yd1, "data$_1$", ha="right", va="center", fontsize=FS_WIRE, color=QUANTUM)

    gate(ax, 11.0, ya, "$H$", w=1.5, color=QUANTUM)

    # controlled state preparations
    multigate(ax, 18.0, yd0, yd1, r"$U_{\hat u}$", w=3.6, color=QUANTUM,
              sub="encode $\\hat u$")
    ctrl(ax, 18.0, ya, yd0 + 0.45, color=QUANTUM, open_circle=True)
    multigate(ax, 26.0, yd0, yd1, r"$U_{\hat v}$", w=3.6, color=QUANTUM,
              sub="encode $\\hat v$")
    ctrl(ax, 26.0, ya, yd0 + 0.45, color=QUANTUM)

    gate(ax, 33.0, ya, "$H$", w=1.5, color=QUANTUM)
    gate(ax, 38.0, ya, "$X$", w=1.5, color=QUANTUM)

    ax.text(11.0, 4.35, "1. split", ha="center", fontsize=FS_NOTE, color=MUTED)
    ax.text(22.0, 4.35, "2. branch-encode both vectors", ha="center",
            fontsize=FS_NOTE, color=MUTED)
    ax.text(33.0, 4.35, "3. interfere", ha="center", fontsize=FS_NOTE, color=MUTED)
    ax.text(38.5, 4.35, "4. relabel", ha="center", fontsize=FS_NOTE, color=MUTED)

    ax.text(48.5, 3.55,
            r"$\circ$ = control on $|0\rangle$   $\bullet$ = control on $|1\rangle$",
            ha="left", va="center", fontsize=FS_NOTE, color=MUTED)
    ax.text(48.5, 3.00,
            r"$\frac{1}{\sqrt{2}}(|0\rangle|\hat u\rangle+|1\rangle|\hat v\rangle)$"
            r"   $\rightarrow$   "
            r"$\frac{1}{2}[\,|0\rangle(|\hat u\rangle+|\hat v\rangle)"
            r"+|1\rangle(|\hat u\rangle-|\hat v\rangle)\,]$",
            ha="left", va="center", fontsize=FS_NOTE + 0.5, color=INK)
    ax.text(48.5, 2.05,
            r"$P(\mathrm{anc}=0)=\frac{1+\langle\hat u,\hat v\rangle}{2}=a$   "
            r"($X$ moves this onto $|1\rangle$ = 'good')",
            ha="left", va="center", fontsize=FS_NOTE + 0.5, color=QUANTUM)
    ax.text(48.5, 1.30,
            r"$m=\lceil\log_2 D\rceil$ qubits hold $D$ features — qubit count"
            "\nscales with FEATURES, not with dataset rows.",
            ha="left", va="center", fontsize=FS_NOTE, color=MUTED)


# ----------------------------------------------------------------- panel 3
def panel_Q(ax):
    """The Grover operator Q."""
    ya, yd0, yd1 = 3.2, 2.1, 1.2
    x0, x1 = 8.0, 47.0
    clean(ax, (-1, 68), (0.2, 5.4),
          r"PANEL 3 — the Grover operator $Q=\mathcal{A}\,S_0\,\mathcal{A}^{\dagger}S_{\chi}$")

    for y in (ya, yd0, yd1):
        wire(ax, y, x0, x1, color=QUANTUM, lw=1.5)
    ax.text(x0 - 0.5, ya, "anc", ha="right", va="center", fontsize=FS_WIRE, color=QUANTUM)
    ax.text(x0 - 0.5, yd0, "data$_0$", ha="right", va="center", fontsize=FS_WIRE, color=QUANTUM)
    ax.text(x0 - 0.5, yd1, "data$_1$", ha="right", va="center", fontsize=FS_WIRE, color=QUANTUM)

    gate(ax, 11.0, ya, "$Z$", w=1.5, color=ACCENT)
    ax.text(11.0, 4.30, r"$S_\chi$: mark good", ha="center", fontsize=FS_NOTE, color=ACCENT)

    multigate(ax, 17.0, ya, yd1, r"$\mathcal{A}^{\dagger}$", w=3.0, color=QUANTUM)
    ax.text(17.0, 4.30, "un-prepare", ha="center", fontsize=FS_NOTE, color=MUTED)

    # S_0 reflection
    for y in (ya, yd0, yd1):
        gate(ax, 22.0, y, "$X$", w=1.4, color=CLASSIC)
    gate(ax, 26.0, yd1, "$H$", w=1.4, color=CLASSIC)
    ctrl(ax, 29.5, ya, yd1 + 0.32, color=CLASSIC)
    ctrl(ax, 29.5, yd0, yd1 + 0.32, color=CLASSIC)
    ax.plot([29.5], [yd1], marker="o", ms=15, markerfacecolor=PAPER,
            markeredgecolor=CLASSIC, markeredgewidth=1.5, zorder=4)
    ax.plot([29.5], [yd1], marker="P", ms=8, color=CLASSIC, zorder=5)
    gate(ax, 33.0, yd1, "$H$", w=1.4, color=CLASSIC)
    for y in (ya, yd0, yd1):
        gate(ax, 37.0, y, "$X$", w=1.4, color=CLASSIC)
    ax.text(29.5, 4.30, r"$S_0$: reflect about $|00\ldots0\rangle$", ha="center",
            fontsize=FS_NOTE, color=CLASSIC)

    multigate(ax, 42.0, ya, yd1, r"$\mathcal{A}$", w=3.0, color=QUANTUM)
    ax.text(42.0, 4.30, "re-prepare", ha="center", fontsize=FS_NOTE, color=MUTED)

    ax.text(48.5, 3.55,
            r"$Q$ rotates the state by $2\theta$ in the good/bad plane,",
            ha="left", va="center", fontsize=FS_NOTE + 0.5, color=INK)
    ax.text(48.5, 2.95, r"where $a=\sin^{2}\theta$.  Its eigenvalues are "
                        r"$e^{\pm 2i\theta}$,",
            ha="left", va="center", fontsize=FS_NOTE + 0.5, color=INK)
    ax.text(48.5, 2.35, r"so phase-estimating $Q$ estimates $a$ itself.",
            ha="left", va="center", fontsize=FS_NOTE + 0.5, color=INK)
    ax.text(48.5, 1.55,
            "Both $y$ and $2^n-y$ occur (the $\\pm$ branches) and\n"
            "decode to the SAME amplitude — expected, not an error.",
            ha="left", va="center", fontsize=FS_NOTE, color=MUTED)


# ----------------------------------------------------------------- panel 4
def panel_iqft(ax, n=4):
    """Inverse QFT expanded + the classical decode chain."""
    ys = [3.6 - 0.62 * i for i in range(n)]
    x0, x1 = 8.0, 44.0
    clean(ax, (-1, 68), (0.2, 5.0),
          r"PANEL 4 — inverse QFT $QFT^{\dagger}$ on the precision register")

    for i, y in enumerate(ys):
        wire(ax, y, x0, x1, color=CLASSIC, lw=1.3)
        ax.text(x0 - 0.5, y, f"prec$_{i}$", ha="right", va="center",
                fontsize=FS_WIRE, color=CLASSIC)

    # swaps
    for k in range(n // 2):
        x = 11.0 + 2.2 * k
        a, b = ys[k], ys[n - 1 - k]
        ax.plot([x, x], [a, b], color=CLASSIC, lw=1.2, zorder=2)
        for yy in (a, b):
            ax.plot([x - 0.22, x + 0.22], [yy - 0.16, yy + 0.16], color=CLASSIC, lw=1.5, zorder=4)
            ax.plot([x - 0.22, x + 0.22], [yy + 0.16, yy - 0.16], color=CLASSIC, lw=1.5, zorder=4)
    ax.text(12.0, 4.35, "bit-order reversal (SWAP)", ha="center",
            fontsize=FS_NOTE, color=MUTED)

    # H + controlled phase rotations
    x = 18.0
    for j in range(n):
        gate(ax, x, ys[j], "$H$", w=1.4, color=CLASSIC)
        x += 2.4
        for k in range(j + 1, n):
            ctrl(ax, x, ys[k], ys[j], color=CLASSIC, r=0.075)
            gate(ax, x, ys[j], r"$R^{\dagger}$", w=1.5, color=CLASSIC, fs=FS_NOTE)
            x += 2.4
    ax.text(29.0, 4.35, r"controlled $R_k^{\dagger}=e^{-i\pi/2^{k}}$",
            ha="center", fontsize=FS_NOTE, color=MUTED)

    ax.text(46.0, 3.75, "CLASSICAL DECODE CHAIN", ha="left", va="center",
            fontsize=FS_STAGE, color=INK, fontweight="semibold")
    steps = [
        (r"measure $\to$ integer $y$", ACCENT),
        (r"$\omega=y/2^{n}$   (estimated phase)", CLASSIC),
        (r"$\hat a=\sin^{2}(\pi\omega)$   (amplitude)", CLASSIC),
        (r"$\langle\hat u,\hat v\rangle=2\hat a-1$", CLASSIC),
        (r"$\langle u,v\rangle=(2\hat a-1)\|u\|\,\|v\|$", INK),
    ]
    for k, (t, c) in enumerate(steps):
        ax.text(46.0, 3.15 - 0.60 * k, f"{k+1}.  {t}", ha="left", va="center",
                fontsize=FS_NOTE + 1, color=c)


# ----------------------------------------------------------------- main
def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=4, help="precision qubits")
    p.add_argument("--m", type=int, default=2, help="data qubits")
    p.add_argument("--dpi", type=int, default=160)
    a = p.parse_args(argv)

    fig = plt.figure(figsize=(17.5, 19.0), facecolor=PAPER)

    fig.text(0.5, 0.982,
             "Quantum Bayesian Neural Network — Inner Product Estimation Circuit",
             ha="center", va="top", fontsize=20, color=INK, fontweight="bold")
    fig.text(0.5, 0.963,
             r"One circuit execution estimates one dot product  $\langle u,v\rangle$ "
             r"— the operation a classical layer computes as $X\cdot W$",
             ha="center", va="top", fontsize=12.5, color=MUTED)

    ax1 = fig.add_axes([0.03, 0.615, 0.94, 0.325]); panel_main(ax1, a.n, a.m)
    ax2 = fig.add_axes([0.03, 0.425, 0.94, 0.165]); panel_A(ax2)
    ax3 = fig.add_axes([0.03, 0.235, 0.94, 0.165]); panel_Q(ax3)
    ax4 = fig.add_axes([0.03, 0.045, 0.94, 0.165]); panel_iqft(ax4, a.n)

    fig.text(0.5, 0.020,
             "Every gate above is executed ONCE per estimate. No repetition, no median loop — "
             "the resulting shot noise is absorbed by the Bayesian posterior.",
             ha="center", va="bottom", fontsize=11.5, color=QUANTUM,
             fontstyle="italic")

    out = ensure_dir(FIGS_DIR / "circuit")
    png = out / "qbnn_ipe_circuit_annotated.png"
    pdf = out / "qbnn_ipe_circuit_annotated.pdf"
    fig.savefig(png, dpi=a.dpi, facecolor=PAPER, bbox_inches="tight")
    fig.savefig(pdf, facecolor=PAPER, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {png}")
    print(f"wrote {pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
