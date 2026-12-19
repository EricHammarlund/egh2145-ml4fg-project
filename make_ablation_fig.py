#!/usr/bin/env python3
"""
make_ablation_fig.py
-> dose-response result, using the ablation's output

Left: per-seed paired differences (motif DiD - random DiD) at each removal size,
      with the mean and its 95% t interval.
Right: absolute degradation of the targets under both conditions. This one does
      climb with removal size, and the two conditions climb together, so the
      cost depends on how much is removed rather than on which rows.

    python make_ablation_fig.py [out_ablation/ablation_results.csv]
"""

import csv
import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

CSV = sys.argv[1] if len(sys.argv) > 1 else "out_ablation/ablation_results.csv"
FIGDIR = "figs"

INK, QUIET, GRID = "#1a1a1a", "#6b6b6b", "#d2d6da"
C_MOTIF, C_RAND = "#b8622a", "#6b7280"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5,
                     "pdf.fonttype": 42, "ps.fonttype": 42})


def load(path):
    """per-seed DiD and target delta by (k, condition), plus the baselines.
    ablation.py writes one row per seed per condition; the means are taken
    here rather than stored, so there is one source for every number."""
    if not os.path.exists(path):
        sys.exit(f"{path} not found. Run: python ablation.py --dose --seeds 18")
    per, tgt, base = defaultdict(list), defaultdict(list), {}
    for row in csv.reader(open(path)):
        if not row or row[0] in ("k", "", "source"):
            continue
        if row[0].startswith("baseline_"):
            base[row[0]] = float(row[1])
            continue
        k, cond, _seed, td, rd, did = row
        if cond.endswith("_mean"):      # older hand-built csv; means are derived now
            continue
        per[(int(k), cond)].append(float(did))
        if td:
            tgt[(int(k), cond)].append(float(td))
    mean_tgt = {key: float(np.mean(v)) for key, v in tgt.items()}
    return per, mean_tgt, base


def interval(d):
    """mean and half-width of the 95% t interval"""
    d = np.asarray(d)
    se = d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), stats.t.ppf(0.975, len(d) - 1) * se


per, mean_tgt, base = load(CSV)
ks = sorted({k for k, _ in per})
# percent of training removed at each k, as ablation.py reports when it
# builds the removal sets. update together with that script.
PCT = {1: 2.2, 3: 4.2, 10: 8.9}

fig, (axL, axR) = plt.subplots(1, 2, figsize=(6.9, 2.75),
                               gridspec_kw={"width_ratios": [1.25, 1.0]})

# ----- 
# left: the paired difference

jit = np.random.default_rng(3)
for i, k in enumerate(ks):
    d = np.array(per[(k, "motif")]) - np.array(per[(k, "random")])
    m, half = interval(d)
    axL.scatter(i + jit.uniform(-0.085, 0.085, len(d)), d, s=9, color=C_MOTIF,
                alpha=0.40, linewidths=0, zorder=2)
    axL.plot([i - 0.22, i + 0.22], [m, m], color=INK, lw=1.6, zorder=4)
    axL.plot([i, i], [m - half, m + half], color=INK, lw=1.6, zorder=4)
    for e in (m - half, m + half):
        axL.plot([i - 0.07, i + 0.07], [e, e], color=INK, lw=1.3, zorder=4)
    axL.text(i, 0.0268, f"[{m-half:+.4f},\n {m+half:+.4f}]", ha="center",
             fontsize=6.2, color=QUIET, linespacing=1.3)

axL.axhline(0, color=GRID, lw=1.0, zorder=1)
axL.set_xticks(range(len(ks)))
axL.set_xticklabels([f"k = {k}\n{PCT[k]}% removed" for k in ks], fontsize=7.0)
axL.set_ylabel("paired difference-in-differences\n(motif \u2212 random, targets \u2212 rest)", fontsize=7.4)
axL.set_ylim(-0.031, 0.034)
axL.set_xlim(-0.5, len(ks) - 0.5)
axL.set_title("No targeted effect at any removal size", fontsize=8.0,
              fontweight="bold", color=INK, pad=7, loc="left")
n_seeds = len(per[(ks[0], "motif")])
axL.text(-0.47, -0.0295,
         f"{n_seeds} seeds per dose \u00b7 points are seeds, bars are 95% CI",
         fontsize=6.3, color=QUIET)

# ----- 
# right: both conditions climb together
xs = [PCT[k] for k in ks]
axR.axhline(0, color=GRID, lw=1.0, zorder=1)
axR.plot(xs, [mean_tgt[(k, "motif")] for k in ks], "o-", color=C_MOTIF,
         lw=1.5, ms=4.5, zorder=3, label="motif-ablated")
axR.plot(xs, [mean_tgt[(k, "random")] for k in ks], "s--", color=C_RAND,
         lw=1.5, ms=4.0, zorder=3, label="random control")
axR.set_xlabel("training rows removed (%)", fontsize=7.4)
axR.set_ylabel("change in target MSE\nvs baseline", fontsize=7.4)
axR.set_xticks(xs)
axR.set_ylim(-0.0032, 0.0046)
axR.legend(frameon=False, fontsize=6.8, loc="upper left", handlelength=1.8)
axR.set_title("Cost tracks the amount removed, not which rows", fontsize=8.0,
              fontweight="bold", color=INK, pad=7, loc="left")

for ax in (axL, axR):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(QUIET)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=QUIET, labelsize=6.8, length=3, width=0.8)

fig.tight_layout(w_pad=2.2)
os.makedirs(FIGDIR, exist_ok=True)
fig.savefig(f"{FIGDIR}/fig5_ablation.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(f"{FIGDIR}/fig5_ablation.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
print(f"wrote {FIGDIR}/fig5_ablation.pdf and .png  (from {CSV})")

bt = base.get("baseline_target_mse")
for k in ks:
    d = np.array(per[(k, "motif")]) - np.array(per[(k, "random")])
    m, half = interval(d)
    print(f"  k={k:2d}  mean {m:+.4f}  CI [{m-half:+.4f}, {m+half:+.4f}]"
          + (f"  upper bound = {100*(m+half)/bt:.1f}% of baseline target MSE" if bt else ""))
