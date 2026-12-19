#!/usr/bin/env python3
"""
Scores 2,000 test sequences against all 58,429 training sequences under three
similarity measures: Smith-Waterman alignment, canonical 8-mer Jaccard, and
motif-profile cosine.

Full comparison -> repeating the test comparison on subsample, against the full training set.

Sumsample test (compare_measures_subsample) scored 2,000 test sequences against a 2,000-sequence training
subsample (3.4% of the real training set). While informative, this handicapped 
Smith-Waterman more than the other measures, since homology is a property of a 
particular pair. So, if a test sequence's homolog was not sampled, its alignment score 
may have collapsed to background in the subsample. 
In comparison, motif and k-mer similarity do not have this problem, as every
test sequence has some most-similar training sequence whatever the pool.

I adapted the script to keep the same 2,000 test sequences and scores them against
all approx. 58,000 training sequences, removing the handicap on SW specifically, for a more
fair comparison.

I also added the controls the previous round showed were needed:
  * threshold the alignment axis at SW = 60 (the homology threshold taken from
    Rafi et al.) rather than at the median, which sits in background
  * a GC-neighbour OverfitNN control
  * nested regressions quantifying what each measure adds beyond GC and
    beyond SW
  * mean-centred motif profiles, since raw cosines are compressed into
    a narrow band by a large shared component
  * the comparison restricted to test sequences that genuinely do have a
    homolog, where alignment is not disadvantaged at all
"""

import os
import sys
import time
import itertools

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import sparse, stats

# =====================================================================
TSV = "Agarwal_K562.tsv"
SPLIT_DIR = "chromosomal_splits"
SPLIT_INDEX = 0
N_TEST = 2000 # same test subsample as compare_measures_subsample.py (seed 0)
KMER_K = 8
JASPAR_FILE = "jaspar_pfms.txt"
MOTIF_PSEUDO = 0.1
SW_THRESHOLD = 60 # Rafi et al. homology threshold
MOTIF_CHUNK = 4000 # sequences per motif-scan batch
SEED = 0
FIGDIR = "figs"
OUTDIR = "out_full"
# =====================================================================
# logs for records and debugging

_log = []


def say(*a):
    """Print and keep a copy, so the run log can be written out later."""
    m = " ".join(str(x) for x in a)
    print(m, flush=True)
    _log.append(m)


def flush_log():
    """Write everything said so far to the summary file."""
    with open(f"{OUTDIR}/measures_full_summary.txt", "w") as fh:
        fh.write("\n".join(_log))


# --------------------------------------------------------------- 
# data

def constant_flanks(seqs, n_check=2000):
    """Longest common prefix and suffix shared by all checked sequences."""
    sub = list(seqs[:n_check])
    L = min(len(s) for s in sub)
    pre = 0
    while pre < L and len({s[pre] for s in sub}) == 1:
        pre += 1
    suf = 0
    while suf < L - pre and len({s[-(suf + 1)] for s in sub}) == 1:
        suf += 1
    return pre, suf


def load():
    """Read the TSV, drop incomplete rows, trim the adapters, add the derived columns."""
    df = pd.read_csv(TSV, sep="\t")
    df = df[df["seq"].notna() & df["mean_value"].notna() & df["chrom"].notna()].copy()
    raw = df["seq"].astype(str).str.upper()
    pre, suf = constant_flanks(raw.values)
    full = len(raw.iloc[0])
    df["_seq"] = raw.str[pre: full - suf]
    df["_act"] = pd.to_numeric(df["mean_value"], errors="coerce")
    df["_chrom"] = df["chrom"].astype(str).str.lower()
    df["_element"] = df["seq_id"].astype(str).str.replace(r"_Reversed$", "", regex=True)
    df = df[df["_act"].notna()]
    say(f"loaded {len(df)} rows; trimmed {full} bp -> {len(df['_seq'].iloc[0])} bp "
        f"(5' flank {pre} bp, 3' flank {suf} bp)")
    return df


def gc_fraction(seqs):
    """Fraction of G and C in each sequence."""
    s = pd.Series(list(seqs))
    return (s.str.count("[GC]") / s.str.len()).values


def build_sets(df):
    """Split by chromosome and draw the test subsample, one orientation per element."""
    chroms = [l.strip().lower() for l in
              open(os.path.join(SPLIT_DIR, f"train_chroms_{SPLIT_INDEX}.txt"))
              if l.strip()]
    say(f"split {SPLIT_INDEX} training chromosomes: {chroms}")
    tr = df[df["_chrom"].isin(chroms)]
    te_pool = df[~df["_chrom"].isin(chroms)]

    # same test subsample to sumsample experiment
    # one orientation per element, seed 0
    te = (te_pool.groupby("_element", sort=False).head(1)
          .sample(min(N_TEST, te_pool["_element"].nunique()), random_state=SEED))

    say(f"TRAINING: all {len(tr)} rows from the split")
    say(f"TEST:     {len(te)} sequences (same subsample as step 1)")
    assert not set(tr["_element"]) & set(te["_element"]), "element crossed the split"
    return tr.reset_index(drop=True), te.reset_index(drop=True)


# ---------------------------------------------------------------- 
# Smith Watermann

def sw_full(te_seqs, tr_seqs, cache):
    """Max Smith-Waterman score, test x train. Cached, and checkpointed as it goes."""
    if os.path.exists(cache):
        say(f"loading cached SW matrix from {cache}")
        return np.load(cache)
    import parasail
    mat = parasail.matrix_create("ACGT", 1, -1)
    M = np.zeros((len(te_seqs), len(tr_seqs)), dtype=np.int16)
    say(f"Smith-Waterman: {len(te_seqs)} x {len(tr_seqs)} = "
        f"{len(te_seqs)*len(tr_seqs)/1e6:.0f}M pairs")
    t0 = time.time()
    for i, q in enumerate(te_seqs):
        prof = parasail.profile_create_16(q, mat)
        row = M[i]
        for j, r in enumerate(tr_seqs):
            row[j] = parasail.sw_striped_profile_16(prof, r, 2, 1).score
        if i and i % 50 == 0:
            el = time.time() - t0
            say(f"  row {i}/{len(te_seqs)}  {el/60:.1f} min elapsed, "
                f"~{el/i*len(te_seqs)/60:.0f} min total")
            if i % 500 == 0:
                np.save(cache, M)
    np.save(cache, M)
    say(f"SW done in {(time.time()-t0)/60:.1f} min -> {cache}")
    return M


# ------------------------------------------------------------- 
# k-mer Jaccard

def kmer_sets(seqs, k, vocab):
    """Row and column indices of the canonical k-mers present in each sequence."""
    comp = str.maketrans("ACGT", "TGCA")
    rows, cols = [], []
    for i, s in enumerate(seqs):
        seen = set()
        for j in range(len(s) - k + 1):
            km = s[j:j + k]
            if "N" in km:
                continue
            rc = km.translate(comp)[::-1]
            seen.add(vocab.setdefault(min(km, rc), len(vocab)))
        rows.extend([i] * len(seen))
        cols.extend(seen)
    return rows, cols


def jaccard_full(te_seqs, tr_seqs, k):
    """Canonical k-mer Jaccard, test x train, from one sparse product for the intersections."""
    vocab = {}
    t0 = time.time()
    r1, c1 = kmer_sets(te_seqs, k, vocab)
    r2, c2 = kmer_sets(tr_seqs, k, vocab)
    n = len(vocab)
    say(f"vocabulary: {n} canonical {k}-mers")
    A = sparse.csr_matrix((np.ones(len(r1), np.float32), (r1, c1)),
                          shape=(len(te_seqs), n))
    B = sparse.csr_matrix((np.ones(len(r2), np.float32), (r2, c2)),
                          shape=(len(tr_seqs), n))
    inter = np.asarray((A @ B.T).todense(), dtype=np.float32)
    a = np.asarray(A.sum(axis=1)).ravel()[:, None]
    b = np.asarray(B.sum(axis=1)).ravel()[None, :]
    J = inter / np.maximum(a + b - inter, 1)
    say(f"Jaccard done in {(time.time()-t0)/60:.1f} min")
    return J


# ------------------------------------------------------------ 
# motif-profile cosine

def read_jaspar(path):
    """Parse the JASPAR file into a list of position frequency matrices."""
    motifs, name, rows = [], None, []
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if name and len(rows) == 4:
                motifs.append((name, np.array(rows, float)))
            name, rows = line[1:], []
        else:
            nums = [float(x) for x in
                    line.replace("[", " ").replace("]", " ").split()
                    if x.replace(".", "").replace("-", "").isdigit()]
            if nums:
                rows.append(nums)
    if name and len(rows) == 4:
        motifs.append((name, np.array(rows, float)))
    return motifs


def onehot(seqs):
    """Sequences as a 4 x length indicator array, in A C G T order."""
    idx = {"A": 0, "C": 1, "G": 2, "T": 3}
    L = len(seqs[0])
    X = np.zeros((len(seqs), 4, L), dtype=np.float32)
    for i, s in enumerate(seqs):
        for j, ch in enumerate(s[:L]):
            b = idx.get(ch)
            if b is not None:
                X[i, b, j] = 1.0
    return X


def motif_profiles(seqs, motifs, cache, label=""):
    """Max PWM log-odds per motif per sequence, scanning both strands."""
    if os.path.exists(cache):
        say(f"loading cached motif profiles from {cache}")
        return np.load(cache)
    import torch
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    say(f"motif scan {label}: {len(seqs)} sequences x {len(motifs)} motifs on {dev}")
    kernels = []
    L = len(seqs[0])
    for m, (_, pfm) in enumerate(motifs):
        c = pfm + MOTIF_PSEUDO
        pwm = np.log2(c / c.sum(axis=0, keepdims=True) / 0.25)
        if pwm.shape[1] <= L:
            kernels.append((m, pwm))
    prof = np.zeros((len(seqs), len(motifs)), dtype=np.float32)
    t0 = time.time()
    for start in range(0, len(seqs), MOTIF_CHUNK):
        chunk = seqs[start:start + MOTIF_CHUNK]
        Xt = torch.tensor(onehot(chunk), device=dev)
        for m, pwm in kernels:
            k = torch.tensor(np.stack([pwm, pwm[::-1, ::-1].copy()]),
                             device=dev, dtype=Xt.dtype)
            prof[start:start + len(chunk), m] = torch.nn.functional.conv1d(
                Xt, k).amax(dim=(1, 2)).cpu().numpy()
        del Xt
        el = time.time() - t0
        done = min(start + MOTIF_CHUNK, len(seqs))
        say(f"  {done}/{len(seqs)}  {el/60:.1f} min elapsed, "
            f"~{el/done*len(seqs)/60:.0f} min total")
    np.save(cache, prof)
    say(f"motif scan {label} done -> {cache}")
    return prof


def cosine(A, B):
    """Row-normalised cosine similarity between two sets of profiles."""
    An = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
    Bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-9)
    return (An @ Bn.T).astype(np.float32)


# ----------------------------------------------------------- 
# analysis

def onn(S, tr_act, k=10):
    """Average the measured activity of the k nearest training sequences."""
    idx = np.argpartition(-S, kth=k, axis=1)[:, :k]
    return tr_act[idx].mean(axis=1)


def r2_of(y, cols):
    """Least-squares R2 of y on an intercept plus the given columns."""
    X = np.column_stack([np.ones(len(y))] + [np.asarray(c, float) for c in cols])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return 1 - np.var(y - X @ b) / np.var(y)


def main():
    """Compute the three measures against the full training set and report the comparison."""
    os.makedirs(FIGDIR, exist_ok=True)
    os.makedirs(OUTDIR, exist_ok=True)

    df = load()
    tr, te = build_sets(df)
    tr_seqs, te_seqs = tr["_seq"].tolist(), te["_seq"].tolist()
    tr_act, te_act = tr["_act"].values, te["_act"].values
    te_gc, tr_gc = gc_fraction(te_seqs), gc_fraction(tr_seqs)
    flush_log()

    say("\n" + "=" * 66)
    say("COMPUTING SIMILARITIES AGAINST THE FULL TRAINING SET")
    say("=" * 66)

    say("\n--- Smith-Waterman ---")
    SW = sw_full(te_seqs, tr_seqs, f"{OUTDIR}/sw_full.npy").astype(np.float32)
    flush_log()

    say(f"\n--- canonical {KMER_K}-mer Jaccard ---")
    JA = jaccard_full(te_seqs, tr_seqs, KMER_K)
    flush_log()

    say("\n--- JASPAR motif profiles ---")
    motifs = read_jaspar(JASPAR_FILE)
    say(f"{len(motifs)} motifs")
    Pte = motif_profiles(te_seqs, motifs, f"{OUTDIR}/motif_test_full.npy", "(test)")
    Ptr = motif_profiles(tr_seqs, motifs, f"{OUTDIR}/motif_train_full.npy", "(train)")
    MO = cosine(Pte, Ptr)
    # centred variant
    # strip the large component every sequence shares
    mu = Ptr.mean(axis=0, keepdims=True)
    MOC = cosine(Pte - mu, Ptr - mu)
    flush_log()

    GCS = -np.abs(te_gc[:, None] - tr_gc[None, :]).astype(np.float32)

    measures = {"SW": SW, "Jaccard": JA, "MotifCos": MO, "MotifCosCentred": MOC}
    maxsim = {k: M.max(axis=1) for k, M in measures.items()}
    np.savez(f"{OUTDIR}/max_similarities_full.npz",
             test_activity=te_act, test_gc=te_gc, **maxsim)

    # ---------------------------------------------------------- 
    # report
    # logging

    say("\n" + "=" * 66)
    say("1. HOW MUCH HOMOLOGY IS THERE AT FULL SCALE?")
    say("=" * 66)
    for q in [50, 75, 90, 95, 99]:
        say(f"  max SW {q}th percentile: {np.percentile(maxsim['SW'], q):.0f}")
    for t in [40, 60, 80, 100]:
        say(f"  fraction with max SW > {t:3d}: {(maxsim['SW'] > t).mean():.3f} "
            f"(n={(maxsim['SW'] > t).sum()})")
    say("\n  [step 1, 2,000-sequence training subsample: 6.8% above 60]")

    say("\n" + "=" * 66)
    say("2. AGREEMENT BETWEEN MEASURES")
    say("=" * 66)
    for a, b in itertools.combinations(maxsim, 2):
        say(f"  {a:16s} vs {b:16s} Pearson={stats.pearsonr(maxsim[a], maxsim[b])[0]:+.3f} "
            f"Spearman={stats.spearmanr(maxsim[a], maxsim[b]).correlation:+.3f}")

    say("\n" + "=" * 66)
    say("3. GC CONFOUND")
    say("=" * 66)
    for a in maxsim:
        r = stats.pearsonr(maxsim[a], te_gc)[0]
        say(f"  {a:16s} vs GC   r={r:+.3f}  R2={r**2:.3f}")
    say(f"  {'activity':16s} vs GC   r={stats.pearsonr(te_act, te_gc)[0]:+.3f}")

    say("\n" + "=" * 66)
    say(f"4. 2x2 OCCUPANCY AT THE HOMOLOGY THRESHOLD (SW > {SW_THRESHOLD})")
    say("=" * 66)
    hs = maxsim["SW"] > SW_THRESHOLD
    for b in ["Jaccard", "MotifCos", "MotifCosCentred"]:
        hb = maxsim[b] > np.median(maxsim[b])
        say(f"\n  SW vs {b}")
        say(f"                low {b:16s} high {b}")
        say(f"  SW <= {SW_THRESHOLD:3d}  {np.sum(~hs & ~hb):10d} {np.sum(~hs & hb):22d}")
        say(f"  SW >  {SW_THRESHOLD:3d}  {np.sum(hs & ~hb):10d} {np.sum(hs & hb):22d}")
        say(f"    key cell (low SW, high {b}): {np.sum(~hs & hb)}")

    say("\n" + "=" * 66)
    say("5. EXPERIMENT 1: NEIGHBOUR-LABEL TRANSFER (OverfitNN, k=10)")
    say("=" * 66)
    preds = {k: onn(M, tr_act) for k, M in measures.items()}
    preds["GC-neighbour"] = onn(GCS, tr_act)
    for name, p in preds.items():
        r = stats.pearsonr(p, te_act)[0]
        say(f"  {name:16s} Pearson r={r:+.3f}  R2={r**2:.3f}")
    rgc = stats.pearsonr(te_gc, te_act)[0]
    say(f"  {'GC value only':16s} Pearson r={rgc:+.3f}  R2={rgc**2:.3f}")
    say("\n  [step 1 subsample: SW 0.050, Jaccard 0.119, MotifCos 0.175, GC 0.051]")

    say("\n" + "=" * 66)
    say("6. NESTED REGRESSION: WHAT DOES EACH MEASURE ADD?")
    say("=" * 66)
    base_gc = r2_of(te_act, [te_gc])
    say(f"  baseline: GC alone                      R2={base_gc:.4f}")
    for name, p in preds.items():
        v = r2_of(te_act, [te_gc, p])
        say(f"    + {name:22s} R2={v:.4f}  (delta {v-base_gc:+.4f})")
    base_sw = r2_of(te_act, [te_gc, preds["SW"]])
    say(f"\n  baseline: GC + SW-neighbour             R2={base_sw:.4f}")
    for name in ["Jaccard", "MotifCos", "MotifCosCentred"]:
        v = r2_of(te_act, [te_gc, preds["SW"], preds[name]])
        say(f"    + {name:22s} R2={v:.4f}  (delta {v-base_sw:+.4f})")
    say("\n  The second block is the 'adds information beyond SW' claim,")
    say("  stated quantitatively.")

    say("\n" + "=" * 66)
    say("7. RESTRICTED TO SEQUENCES THAT GENUINELY HAVE A HOMOLOG")
    say("=" * 66)
    say(f"  n = {hs.sum()} test sequences with max SW > {SW_THRESHOLD}")
    say("  (alignment is not disadvantaged here at all)")
    if hs.sum() > 30:
        for name, p in preds.items():
            r = stats.pearsonr(p[hs], te_act[hs])[0]
            say(f"  {name:16s} Pearson r={r:+.3f}  R2={r**2:.3f}")

    say("\n" + "=" * 66)
    say("8. PERFORMANCE BY SIMILARITY STRATUM")
    say("=" * 66)
    for key in ["SW", "MotifCos"]:
        say(f"\n  binned by max {key}:")
        v = maxsim[key]
        edges = np.quantile(v, [0, .2, .4, .6, .8, 1.0])
        for i in range(5):
            m = (v >= edges[i]) & (v <= edges[i + 1] if i == 4 else v < edges[i + 1])
            if m.sum() < 20:
                continue
            r_sw = stats.pearsonr(preds["SW"][m], te_act[m])[0]
            r_mo = stats.pearsonr(preds["MotifCos"][m], te_act[m])[0]
            say(f"    [{edges[i]:7.3f},{edges[i+1]:7.3f}] n={m.sum():4d}  "
                f"ONN-SW r={r_sw:+.3f}   ONN-Motif r={r_mo:+.3f}")

    # ------------------------------------------------------- 
    # figures

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    pairs = [("SW", "Jaccard"), ("SW", "MotifCos"), ("SW", "MotifCosCentred")]
    for ax, (a, b) in zip(axes, pairs):
        ax.scatter(maxsim[a], maxsim[b], s=4, alpha=0.25, rasterized=True)
        ax.axvline(SW_THRESHOLD, color="r", lw=1,
                   label=f"homology threshold ({SW_THRESHOLD})")
        ax.axhline(np.median(maxsim[b]), color="k", lw=0.6, ls="--")
        ax.set_xlabel(f"max {a} to training set")
        ax.set_ylabel(f"max {b} to training set")
        ax.set_title(f"rho = {stats.spearmanr(maxsim[a], maxsim[b]).correlation:+.3f}")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{FIGDIR}/fig3_measure_agreement_full.pdf", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    labels = ["SW", "Jaccard", "MotifCos", "MotifCosCentred", "GC-neighbour"]
    vals = [stats.pearsonr(preds[k], te_act)[0] ** 2 for k in labels]
    vals.append(rgc ** 2)
    ax.bar(labels + ["GC value"], vals,
           color=["#4C72B0"] * 4 + ["#C44E52"] * 2)
    ax.set_ylabel("$R^2$ predicting held-out activity")
    ax.set_title("Neighbour-label transfer by similarity definition")
    plt.xticks(rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(f"{FIGDIR}/fig4_overfitnn_full.pdf", dpi=200)
    plt.close(fig)
    say(f"\nwrote {FIGDIR}/fig3_measure_agreement_full.pdf")
    say(f"wrote {FIGDIR}/fig4_overfitnn_full.pdf")
    flush_log()
    say(f"\nAll results in {OUTDIR}/measures_full_summary.txt")


if __name__ == "__main__":
    main()
