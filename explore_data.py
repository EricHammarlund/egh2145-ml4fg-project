#!/usr/bin/env python3
"""
Inspect the Agarwal K562 lentiMPRA file

Run from the directory containing Agarwal_K562.tsv:

    python explore_data.py


Requires: pandas, numpy, matplotlib, scikit-learn
    pip install pandas numpy matplotlib scikit-learn
"""

import os
import re
import sys
import textwrap

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

TSV = "Agarwal_K562.tsv"
FIGDIR = "figs"
SUMMARY = "logs/explore_data_summary.txt"

RNG = np.random.default_rng(0)
_out_lines = []


def say(*args):
    """Print to screen and record for the summary file."""
    msg = " ".join(str(a) for a in args)
    print(msg)
    _out_lines.append(msg)


def header(title):
    say("\n" + "=" * 70)
    say(title)
    say("=" * 70)


# ---------------------------------------------------------------- 
# load

def load():
    if not os.path.exists(TSV):
        sys.exit(f"Could not find {TSV} in {os.getcwd()}")
    say(f"Reading {TSV} ({os.path.getsize(TSV)/1e6:.1f} MB) ...")
    df = pd.read_csv(TSV, sep="\t")
    return df


def find_sequence_column(df):
    """Pick the column that actually holds DNA."""
    best, best_frac = None, 0.0
    for c in df.columns:
        if df[c].dtype != object:
            continue
        sample = df[c].dropna().astype(str).head(200)
        if sample.empty:
            continue
        frac = sample.str.fullmatch(r"[ACGTNacgtn]+").mean()
        if frac > best_frac:
            best, best_frac = c, frac
    if best_frac < 0.9:
        return None
    return best


def find_activity_columns(df):
    """Columns that look like a measured activity and its standard error."""
    act = [c for c in df.columns
           if re.search(r"(l2fc|log2|lfc|activity|mean)", str(c), re.I)
           and not re.search(r"(se|err|pred)", str(c), re.I)]
    se = [c for c in df.columns if re.search(r"(lfcse|_se$|stderr|std_err)", str(c), re.I)]
    pred = [c for c in df.columns if re.search(r"pred", str(c), re.I)]
    return act, se, pred


def find_chrom(df, seqcol):
    """Try to recover a chromosome label from an ID-like column."""
    for c in df.columns:
        if c == seqcol or df[c].dtype != object:
            continue
        sample = df[c].dropna().astype(str).head(200)
        if sample.str.contains(r"chr[0-9XYM]", case=False).mean() > 0.8:
            return c
    return None


# ---------------------------------------------------------------- 
# stats

def gc_fraction(seqs):
    arr = seqs.str.upper()
    gc = arr.str.count("[GC]")
    return (gc / arr.str.len()).values


def kmer_matrix(seqs, k=5):
    """Counts of every k-mer, one row per sequence. Small k only."""
    bases = {"A": 0, "C": 1, "G": 2, "T": 3}
    n_feat = 4 ** k
    X = np.zeros((len(seqs), n_feat), dtype=np.float32)
    for i, s in enumerate(seqs):
        s = s.upper()
        idx = 0
        valid = 0
        for j, ch in enumerate(s):
            b = bases.get(ch)
            if b is None:
                idx, valid = 0, 0
                continue
            idx = (idx * 4 + b) % n_feat
            valid += 1
            if valid >= k:
                X[i, idx] += 1
    # normalize to frequencies so length differences don't dominate
    tot = X.sum(axis=1, keepdims=True)
    tot[tot == 0] = 1
    return X / tot


# ---------------------------------------------------------------- 
# main

def main():
    os.makedirs(FIGDIR, exist_ok=True)
    df = load()

    header("1. SHAPE AND COLUMNS")
    say("rows, columns:", df.shape)
    say("\ncolumns:")
    for c in df.columns:
        say(f"   {c!r:40s} {str(df[c].dtype):10s} "
            f"n_missing={df[c].isna().sum()}")

    say("\nfirst 3 rows:")
    with pd.option_context("display.max_columns", None, "display.width", 200):
        say(df.head(3).to_string())

    seqcol = find_sequence_column(df)
    actcols, secols, predcols = find_activity_columns(df)
    chromcol = find_chrom(df, seqcol)

    header("2. COLUMN ROLES (auto-detected -- CHECK THESE)")
    say("sequence column :", seqcol)
    say("activity-like   :", actcols)
    say("standard-error  :", secols)
    say("prediction-like :", predcols, "  <-- exclude from any model input")
    say("chromosome-like :", chromcol)

    if seqcol is None:
        say("\nNo DNA column found. Stopping; paste the output above.")
        write_summary()
        return

    seqs = df[seqcol].dropna().astype(str)

    header("3. SEQUENCES")
    lens = seqs.str.len()
    say("length value counts (top 5):")
    say(lens.value_counts().head().to_string())
    say("\nn unique sequences:", seqs.nunique())
    say("n duplicate rows by sequence:", seqs.duplicated().sum())
    say("sequences containing N:", seqs.str.upper().str.contains('N').sum())

    gc = gc_fraction(seqs)
    say(f"GC fraction: mean={gc.mean():.3f} sd={gc.std():.3f} "
        f"min={gc.min():.3f} max={gc.max():.3f}")

    # Reverse-complement partners: these MUST stay on the same side of a split.
    comp = str.maketrans("ACGT", "TGCA")
    sub = seqs.head(20000).str.upper()
    rc = sub.apply(lambda s: s.translate(comp)[::-1])
    shared = len(set(sub) & set(rc))
    say(f"\nIn the first 20,000 sequences, {shared} also appear as the reverse "
        f"complement of another.\n"
        f"  (If this is large, orientation pairs are stored as separate rows "
        f"and must be grouped before splitting.)")

    header("4. ACTIVITY AND UNCERTAINTY")
    actcol = actcols[0] if actcols else None
    secol = secols[0] if secols else None
    if actcol:
        a = pd.to_numeric(df[actcol], errors="coerce")
        say(f"{actcol}: n={a.notna().sum()} missing={a.isna().sum()}")
        say(a.describe().to_string())
    if secol:
        e = pd.to_numeric(df[secol], errors="coerce")
        say(f"\n{secol}: n={e.notna().sum()} missing={e.isna().sum()}")
        say(e.describe().to_string())
        if e.notna().sum():
            say(f"ratio of 99th to 1st percentile SE: "
                f"{e.quantile(0.99)/max(e.quantile(0.01), 1e-9):.1f}")

    # ---- 
    # Figure 1: label and uncertainty distributions
    
    if actcol:
        ncol = 3 if secol else 2
        fig, axes = plt.subplots(1, ncol, figsize=(4 * ncol, 3.4))
        a = pd.to_numeric(df[actcol], errors="coerce").dropna()
        axes[0].hist(a, bins=80, color="#4C72B0")
        axes[0].set_xlabel(actcol); axes[0].set_ylabel("count")
        axes[0].set_title("Activity")

        axes[1].hist(gc, bins=60, color="#55A868")
        axes[1].set_xlabel("GC fraction"); axes[1].set_ylabel("count")
        axes[1].set_title("GC content")

        if secol:
            e = pd.to_numeric(df[secol], errors="coerce")
            ok = a.index.intersection(e.dropna().index)
            axes[2].scatter(e.loc[ok], a.loc[ok], s=1, alpha=0.1,
                            color="#C44E52", rasterized=True)
            axes[2].set_xscale("log")
            axes[2].set_xlabel(f"{secol} (log scale)")
            axes[2].set_ylabel(actcol)
            axes[2].set_title("Activity vs measurement error")
        fig.tight_layout()
        fig.savefig(f"{FIGDIR}/fig1_distributions.pdf", dpi=200)
        plt.close(fig)
        say(f"\nwrote {FIGDIR}/fig1_distributions.pdf")

    # ---- 
    # Figure 2: PCA of k-mer composition

    header("5. PCA OF K-MER COMPOSITION")
    n_pca = min(20000, len(seqs))
    idx = RNG.choice(len(seqs), size=n_pca, replace=False)
    sub_seqs = seqs.iloc[idx]
    say(f"computing 5-mer frequencies for {n_pca} sequences ...")
    X = kmer_matrix(sub_seqs.values, k=5)
    X = X - X.mean(axis=0)
    p = PCA(n_components=10, random_state=0).fit(X)
    Z = p.transform(X)
    say("explained variance ratio (first 5 PCs):",
        np.round(p.explained_variance_ratio_[:5], 4).tolist())

    gc_sub = gc_fraction(sub_seqs)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    s0 = axes[0].scatter(Z[:, 0], Z[:, 1], c=gc_sub, s=3, alpha=0.5,
                         cmap="viridis", rasterized=True)
    axes[0].set_xlabel("PC1"); axes[0].set_ylabel("PC2")
    axes[0].set_title("5-mer PCA, colored by GC")
    fig.colorbar(s0, ax=axes[0], label="GC fraction")

    if actcol:
        a_sub = pd.to_numeric(df[actcol], errors="coerce").iloc[idx].values
        m = ~np.isnan(a_sub)
        s1 = axes[1].scatter(Z[m, 0], Z[m, 1], c=a_sub[m], s=3, alpha=0.5,
                             cmap="coolwarm", rasterized=True)
        axes[1].set_xlabel("PC1"); axes[1].set_ylabel("PC2")
        axes[1].set_title("5-mer PCA, colored by activity")
        fig.colorbar(s1, ax=axes[1], label=actcol)
    fig.tight_layout()
    fig.savefig(f"{FIGDIR}/fig2_kmer_pca.pdf", dpi=200)
    plt.close(fig)
    say(f"wrote {FIGDIR}/fig2_kmer_pca.pdf")

    # gc composition
    
    if actcol:
        a_sub = pd.to_numeric(df[actcol], errors="coerce").iloc[idx].values
        m = ~np.isnan(a_sub)
        r_gc = np.corrcoef(gc_sub[m], a_sub[m])[0, 1]
        r_pc1 = np.corrcoef(Z[m, 0], a_sub[m])[0, 1]
        say(f"\ncorrelation of activity with GC fraction : r = {r_gc:.3f}")
        say(f"correlation of activity with 5-mer PC1    : r = {r_pc1:.3f}")
        say(textwrap.fill(
            "If these are appreciable, composition alone carries real signal, "
            "which is the confound Rafi et al. flagged for nearest-neighbour "
            "methods. Any k-mer or motif similarity effect has to be shown "
            "net of it.", 70))

    if chromcol:
        header("6. CHROMOSOME FIELD")
        ch = df[chromcol].astype(str).str.extract(r"(chr[0-9XYM]+)",
                                                  flags=re.I)[0]
        say(ch.value_counts().to_string())

    write_summary()
    say(f"\nDone. Summary written to {SUMMARY}; figures in {FIGDIR}/")


def write_summary():
    with open(SUMMARY, "w") as fh:
        fh.write("\n".join(_out_lines))


if __name__ == "__main__":
    main()
