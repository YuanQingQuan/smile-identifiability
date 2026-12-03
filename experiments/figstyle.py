# -*- coding: utf-8 -*-

import matplotlib.pyplot as plt

C_BLUE = "#1f77b4"
C_VERM = "#d62728"
C_GREEN = "#2ca02c"
C_ORANGE = "#ff7f0e"
C_PURPLE = "#9467bd"
C_SKY = "#17becf"
C_GRAY = "#666666"
COL1 = 3.5
COL2 = 7.0


def apply():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.7,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def label_panels(axes, start=0):
    import string
    import numpy as np

    flat = np.asarray(axes).ravel()
    for i, ax in enumerate(flat):
        ax.text(0.0, 1.02, string.ascii_lowercase[start + i], transform=ax.transAxes,
                fontsize=8, fontweight="bold", va="bottom", ha="left")
