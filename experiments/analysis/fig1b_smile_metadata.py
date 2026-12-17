# -*- coding: utf-8 -*-
"""Standalone corrected panel (b) of Fig. 1.

Plots the committed EnMAP O2-A metadata smile curve used throughout the paper
(EnMAP band 62, 763.7 nm).  The curve is taken from ``xtrack_curves.npz`` so the
plotted peak-to-peak range always equals the value reported in the caption
(0.380 nm on the Nevada L1B scene).
"""

import os
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
OUT = os.path.join(EXP, "figs")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "axes.linewidth": 0.8,
    "legend.framealpha": 1.0,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def main():
    z = np.load(os.path.join(EXP, "out", "xtrack_curves.npz"))
    ref = np.asarray(z["Nevada_ref"], float)
    x = np.arange(len(ref), dtype=float)
    dl = ref - ref.min()
    p2p = float(dl.max() - dl.min())

    fig, ax = plt.subplots(figsize=(3.6, 2.75))
    ax.plot(x, dl, "r-", lw=2.2, label="EnMAP O$_2$-A reference")
    ax.axhline(0.0, color="k", lw=0.6)
    ax.annotate("", xy=(550.0, p2p), xytext=(550.0, 0.0),
                arrowprops=dict(arrowstyle="<->", color="red", lw=1.0))
    ax.text(550.0, -0.018, "p2p $\\approx$ %.2f nm" % p2p,
            color="red", fontsize=8.5, ha="center", va="top")
    ax.set_xlim(-25, 1025)
    ax.set_ylim(-0.055, max(p2p * 1.13, 0.42))
    ax.set_xlabel("cross-track detector pixel $x$")
    ax.set_ylabel(r"$\Delta\lambda$ (nm)")
    ax.set_title("Smile as cross-track wavelength shift", fontsize=9)
    ax.legend(loc="upper left")
    fig.tight_layout(pad=0.5)
    for ext in ("png", "pdf", "eps"):
        fig.savefig(os.path.join(OUT, "fig1b_smile_metadata." + ext))
    plt.close(fig)
    print("[fig] fig1b_smile_metadata  p2p=%.4f nm" % p2p)


if __name__ == "__main__":
    main()
