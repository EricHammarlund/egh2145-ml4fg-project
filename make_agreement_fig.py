#!/usr/bin/env python3
"""
make_agreement_fig.py
-> how the three similarity definitions agree, from the cached maxima

compare_measures_full.py drew this inline at a 13 inch canvas, which is
unreadable once it is scaled into a two-column report. Redrawn here at the
size it is actually printed, reading the same numbers out of the npz so
nothing is recomputed.

    python make_agreement_fig.py
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

NPZ = sys.argv[1] if len(sys.argv) > 1 else "out_full/max_similarities_full.npz"
FIGDIR = "figs"
SW_THRESHOLD = 60

INK, QUIET, GRID = "#1a1a1a", "#6b6b6b", "#d2d6da"
C_POINT, C_WARN = "#6b7280", "#b8622a"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5,
                     "pdf.fonttype": 42, "ps.fonttype": 42})

if not os.path.exists(NPZ):
    sys.exit(f"{NPZ} not found. Run: python compare_measures_full.py")

d = np.load(NPZ)
sw = d["SW"]
panels = [("Jaccard", "max 8-mer Jaccard"),
          ("MotifCos", "max motif cosine"),
          ("MotifCosCentred", "max centred motif cosine")]

fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.05))
for ax, (key, ylab) in zip(axes, panels):
    y = d[key]
    rho = stats.spearmanr(sw, y).correlation
    ax.scatter(sw, y, s=2.5, alpha=0.22, color=C_POINT,
               linewidths=0, rasterized=True, zorder=2)
    ax.axvline(SW_THRESHOLD, color=C_WARN, lw=1.0, zorder=3)
    ax.axhline(np.median(y), color=GRID, lw=0.9, ls="--", zorder=3)
    ax.set_xlabel("max alignment score", fontsize=7.2)
    ax.set_ylabel(ylab, fontsize=7.2)
    ax.set_title(f"$\\rho$ = {rho:+.3f}", fontsize=7.8, fontweight="bold",
                 color=INK, pad=4, loc="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(QUIET)
    ax.tick_params(colors=QUIET, labelsize=6.6, length=3, width=0.8)
    for t in ax.get_yticklabels() + ax.get_xticklabels():
        t.set_color(INK)
    print(f"  {key:18s} rho = {rho:+.3f}   median = {np.median(y):.3f}")

fig.tight_layout(w_pad=1.6)
os.makedirs(FIGDIR, exist_ok=True)
fig.savefig(f"{FIGDIR}/fig3_measure_agreement_full.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(f"{FIGDIR}/fig3_measure_agreement_full.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
print(f"wrote {FIGDIR}/fig3_measure_agreement_full.pdf and .png  (from {NPZ})")
