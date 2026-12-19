#!/usr/bin/env python3
"""
make_covariate_fig.py -- coefficient plot for the error/covariate regression.

Reads out_covariates/error_covariates.npz and refits the regression

    python make_covariate_fig.py
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NPZ = sys.argv[1] if len(sys.argv) > 1 else "out_covariates/error_covariates.npz"
FIGDIR = "figs"

INK, QUIET, GRID = "#1a1a1a", "#6b6b6b", "#d2d6da"
C_MOTIF, C_RAND = "#b8622a", "#6b7280"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5,
                     "pdf.fonttype": 42, "ps.fonttype": 42})

LABELS = ["GC content", "max alignment score", "own motif strength",
          "max motif cosine"]


def hc1(X, y):
    """betas and heteroskedasticity-robust standard errors. same estimator as
    error_covariates.py -- squared errors are heteroskedastic, so the classical
    SEs would be too narrow."""
    n, k = X.shape
    Xd = np.column_stack([np.ones(n), X])
    beta, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    resid = y - Xd @ beta
    XtX_inv = np.linalg.inv(Xd.T @ Xd)
    meat = (Xd * (resid ** 2)[:, None]).T @ Xd
    cov = XtX_inv @ meat @ XtX_inv * (n / (n - k - 1))
    r2 = 1.0 - resid.var() / y.var()
    return beta[1:], np.sqrt(np.diag(cov))[1:], r2


if not os.path.exists(NPZ):
    sys.exit(f"{NPZ} not found. Run: python error_covariates.py --seeds 3")

d = np.load(NPZ)
raw = np.column_stack([d["gc"], d["max_sw"], d["motif_norm"], d["max_cos"]])
Z = (raw - raw.mean(axis=0)) / raw.std(axis=0)
beta, se, r2 = hc1(Z, d["sq_err"])
n = len(d["sq_err"])
print("refit from npz:")
for lab, b, s in zip(LABELS, beta, se):
    print(f"  {lab:<22} beta {b:+.4f}  se {s:.4f}  t {b/s:+.2f}")
print(f"  R2 {r2:.4f}  n {n}")

fig, ax = plt.subplots(figsize=(3.5, 1.95))
ys = np.arange(len(LABELS))[::-1]
for y, b, s, lab in zip(ys, beta, se, LABELS):
    key = lab == "max motif cosine"
    c = C_MOTIF if key else C_RAND
    ax.plot([b - 1.96 * s, b + 1.96 * s], [y, y], color=c,
            lw=1.5 if key else 1.2, zorder=3, solid_capstyle="round")
    ax.plot([b], [y], "o", color=c, ms=4.2 if key else 3.4, zorder=4)

ax.axvline(0, color=GRID, lw=1.0, zorder=1)
ax.set_yticks(ys)
ax.set_yticklabels(LABELS, fontsize=7.0)
ax.get_yticklabels()[-1].set_color(C_MOTIF)
ax.set_ylim(-0.6, len(LABELS) - 0.4)
ax.set_xlabel("change in mean squared error per SD (95% CI)", fontsize=7.2)
ax.set_title("Only the sequence's own properties predict error",
             fontsize=8.0, fontweight="bold", color=INK, pad=6, loc="left")
ax.text(0.99, 0.04, f"n = {n},  $R^2$ = {r2:.3f}", transform=ax.transAxes,
        ha="right", va="bottom", fontsize=6.3, color=QUIET)

for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(QUIET)
ax.tick_params(colors=QUIET, labelsize=6.8, length=3, width=0.8)
ax.tick_params(axis="y", length=0)
for t in ax.get_yticklabels():
    t.set_color(INK)
ax.get_yticklabels()[-1].set_color(C_MOTIF)

fig.tight_layout()
os.makedirs(FIGDIR, exist_ok=True)
fig.savefig(f"{FIGDIR}/fig6_covariates.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(f"{FIGDIR}/fig6_covariates.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
print(f"wrote {FIGDIR}/fig6_covariates.pdf and .png  (from {NPZ})")
