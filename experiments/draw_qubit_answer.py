"""How many qubits? — the direct answer, BNN vs QBNN.

Clears up a common confusion: the "4 qubits" figure is the DATA REGISTER inside
the QBNN circuit, not "the number of qubits a BNN needs". A classical Bayesian
neural network needs zero qubits and has no circuit at all -- verified in
qbnn/model.py, where classical mode calls jnp.matmul directly.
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

INK = "#141821"
MUTED = "#68727F"
PREC = "#33459B"
ANC = "#B4571A"
DATA = "#0E6F7C"
GREY = "#8A94A2"
PAPER = "#FFFFFF"


def rbox(ax, x, y, w, h, color, fill=PAPER, lw=2.0):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.3,rounding_size=1.0",
                                facecolor=fill, edgecolor=color, lw=lw, zorder=2))


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dpi", type=int, default=210)
    a = p.parse_args(argv)

    fig = plt.figure(figsize=(17.0, 10.0), facecolor=PAPER)
    ax = fig.add_axes([0.005, 0.0, 0.99, 1.0])
    ax.set_xlim(0, 170)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(85, 98, "How Many Qubits?", ha="center", va="top",
            fontsize=27, color=INK, fontweight="bold")
    ax.text(85, 92.6,
            "the answer is different for the two things, and one of them is zero",
            ha="center", va="top", fontsize=13.5, color=MUTED)

    # ================================================== LEFT : classical BNN
    rbox(ax, 42, 55, 68, 56, GREY, fill="#F5F6F8", lw=2.2)
    ax.text(42, 78.5, "BNN", ha="center", va="center", fontsize=22,
            color=GREY, fontweight="bold")
    ax.text(42, 74.0, "classical Bayesian neural network",
            ha="center", va="center", fontsize=12, color=MUTED)

    ax.text(42, 65.0, "0", ha="center", va="center", fontsize=52,
            color=GREY, fontweight="bold")
    ax.text(42, 57.0, "QUBITS", ha="center", va="center", fontsize=15,
            color=GREY, fontweight="bold")

    ax.text(42, 50.0, "There is NO circuit.", ha="center", va="center",
            fontsize=14, color=INK, fontweight="bold")
    ax.text(42, 45.0, "The dot product is a CPU instruction:", ha="center",
            va="center", fontsize=11.5, color=MUTED)
    ax.add_patch(Rectangle((20, 39.0), 44, 4.6, facecolor="#EDEFF2",
                           edgecolor="none", zorder=2))
    ax.text(42, 41.3, "jnp.matmul(A, B)", ha="center", va="center",
            fontsize=13, color=INK, family="monospace", zorder=3)
    ax.text(42, 34.0,
            "Bayesian ≠ quantum.  A BNN is a\nclassical network that learns a\ndistribution over weights.",
            ha="center", va="center", fontsize=11.5, color=MUTED, linespacing=1.6)

    # ================================================== RIGHT : QBNN
    rbox(ax, 122, 55, 76, 56, DATA, fill="#EAF4F5", lw=2.4)
    ax.text(122, 78.5, "QBNN", ha="center", va="center", fontsize=22,
            color=DATA, fontweight="bold")
    ax.text(122, 74.0, "quantum Bayesian neural network",
            ha="center", va="center", fontsize=12, color=MUTED)

    ax.text(122, 65.0, "13", ha="center", va="center", fontsize=52,
            color=DATA, fontweight="bold")
    ax.text(122, 57.0, "QUBITS", ha="center", va="center", fontsize=15,
            color=DATA, fontweight="bold")
    ax.text(122, 52.5, "(Boston, n = 8)", ha="center", va="center",
            fontsize=11, color=MUTED)

    # the breakdown
    rows = [
        ("q0 – q7", "precision register", "8", PREC),
        ("q8", "ancilla", "1", ANC),
        ("q9 – q12", "data register  ⌈log₂13⌉", "4", DATA),
    ]
    for k, (q, role, cnt, col) in enumerate(rows):
        yy = 45.0 - 5.0 * k
        ax.text(90, yy, q, ha="left", va="center", fontsize=12, color=col,
                fontweight="bold")
        ax.text(106, yy, role, ha="left", va="center", fontsize=11.5, color=MUTED)
        ax.text(152, yy, cnt, ha="right", va="center", fontsize=13, color=col,
                fontweight="bold")
    ax.plot([90, 152], [32.5, 32.5], color="#B9C3CE", lw=1.2)
    ax.text(106, 29.0, "TOTAL", ha="left", va="center", fontsize=12.5,
            color=INK, fontweight="bold")
    ax.text(152, 29.0, "13", ha="right", va="center", fontsize=15, color=DATA,
            fontweight="bold")

    # ================================================== the "4 qubits" note
    ax.add_patch(FancyBboxPatch((10, 16.5), 150, 8.5,
                                boxstyle="round,pad=0.4,rounding_size=1.0",
                                facecolor="#FFF6EC", edgecolor=ANC, lw=1.8, zorder=2))
    ax.text(85, 20.8,
            "WHERE THE \"4 QUBITS\" CAME FROM:  that is only the DATA REGISTER inside the QBNN circuit — one of its three registers, "
            "not a BNN qubit count.",
            ha="center", va="center", fontsize=12.5, color=ANC, fontweight="bold")

    # ================================================== formula + table
    ax.text(85, 12.0,
            "qubits  =  n (precision, you choose)   +   1 (ancilla)   +   ⌈log₂ D⌉ (data, set by feature count)",
            ha="center", va="center", fontsize=13, color=INK, fontweight="bold")

    hdr = ["dataset", "D features", "data q", "n=4", "n=6", "n=8"]
    xs = [22, 50, 76, 100, 122, 144]
    for x, h in zip(xs, hdr):
        ax.text(x, 6.8, h, ha="center", va="center", fontsize=11,
                color=MUTED, fontweight="bold")
    ax.plot([14, 156], [5.2, 5.2], color="#C9D2DC", lw=1.0)
    data = [("boston", 13, 4, 9, 11, 13), ("concrete", 8, 3, 8, 10, 12),
            ("synthetic", 3, 2, 7, 9, 11)]
    for k, row in enumerate(data):
        yy = 2.9 - 2.6 * k
        for x, val in zip(xs, row):
            bold = (x == 144)
            ax.text(x, yy, str(val), ha="center", va="center", fontsize=11.5,
                    color=DATA if bold else INK, fontweight="bold" if bold else "normal")

    out = ensure_dir(FIGS_DIR / "circuit")
    png = out / "qubit_count_answer.png"
    pdf = out / "qubit_count_answer.pdf"
    fig.savefig(png, dpi=a.dpi, facecolor=PAPER, bbox_inches="tight")
    fig.savefig(pdf, facecolor=PAPER, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {png}")
    print(f"wrote {pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
