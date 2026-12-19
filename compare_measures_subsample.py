#!/usr/bin/env python3
"""
Step 1 (v2): do the three train-test similarity measures actually disagree?

Fixes over v1, all driven by what explore_data.py found in the real file:
  * sequences are 230 bp = 15 bp adapter + 200 bp insert + 15 bp adapter.
    The constant flanks are detected and trimmed before anything else,
    because they inflate every similarity measure (badly for motif cosine).
  * orientation pairs are marked by a "_Reversed" suffix on seq_id, not by
    reverse-complement of the whole sequence. Sampling is done at element
    level so no sequence is ever compared against its own twin.
  * the activity column is mean_value; this file has no standard errors.
  * the real Rafi et al. splits are read from
    chromosomal_splits/train_chroms_<N>.txt
  * GC content is reported against every similarity, since explore_data.py found
    r = 0.235 between GC and activity.

Run from the directory holding Agarwal_K562.tsv, after:
    tar -xf chromosomal_splits.tar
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
# CONFIG
# =====================================================================
TSV = "Agarwal_K562.tsv"
SEQ_COL = "seq"
ACT_COL = "mean_value"
ID_COL = "seq_id"
CHROM_COL = "chrom"

SPLIT_DIR = "chromosomal_splits" # from chromosomal_splits.tar
SPLIT_INDEX = 0 # which train_chroms_<N>.txt to use

N_TRAIN = 2000
N_TEST = 2000
KMER_K = 8
JASPAR_FILE = "jaspar_pfms.txt"
MOTIF_PSEUDO = 0.1
SEED = 0
FIGDIR = "figs"
OUTDIR = "out_subsample"
# =====================================================================
# logs for records and debugging

RNG = np.random.default_rng(SEED)
_log = []


def say(*a):
    """Print and keep a copy, so the run log can be written out later."""
    m = " ".join(str(x) for x in a)
    print(m, flush=True)
    _log.append(m)


# ------------------------------------------------- 
# adapters / loading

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
    if not os.path.exists(TSV):
        sys.exit(f"Could not find {TSV} in {os.getcwd()}")
    df = pd.read_csv(TSV, sep="\t")
    say(f"loaded {df.shape[0]} rows, columns = {list(df.columns)}")

    df = df[df[SEQ_COL].notna() & df[ACT_COL].notna() & df[CHROM_COL].notna()]
    df = df.copy()
    df["_raw"] = df[SEQ_COL].astype(str).str.upper()
    df["_act"] = pd.to_numeric(df[ACT_COL], errors="coerce")
    df = df[df["_act"].notna()]
    df["_chrom"] = df[CHROM_COL].astype(str).str.lower()

    # peak10 and peak10_Reversed are the same element
    df["_element"] = (df[ID_COL].astype(str)
                      .str.replace(r"_Reversed$", "", regex=True))
    df["_is_rev"] = df[ID_COL].astype(str).str.endswith("_Reversed")
    say(f"{df['_element'].nunique()} unique elements, "
        f"{int(df['_is_rev'].sum())} reversed-orientation rows")

    pre, suf = constant_flanks(df["_raw"].values)
    full_len = len(df["_raw"].iloc[0])
    say(f"\nconstant 5' flank: {pre} bp -> {df['_raw'].iloc[0][:pre]!r}")
    say(f"constant 3' flank: {suf} bp -> {df['_raw'].iloc[0][-suf:]!r}"
        if suf else "constant 3' flank: none")
    if pre + suf == 0:
        df["_seq"] = df["_raw"]
        say("no constant flanks; using sequences as-is")
    else:
        df["_seq"] = df["_raw"].str[pre: full_len - suf]
        say(f"trimmed {full_len} bp -> {len(df['_seq'].iloc[0])} bp inserts")
        say("(identical in every sequence; would inflate all three measures)")
    return df


def read_split():
    """Training chromosome names for the chosen split."""
    path = os.path.join(SPLIT_DIR, f"train_chroms_{SPLIT_INDEX}.txt")
    if not os.path.exists(path):
        sys.exit(f"Could not find {path}. Run: tar -xf chromosomal_splits.tar")
    chroms = [l.strip().lower() for l in open(path) if l.strip()]
    say(f"\nsplit {SPLIT_INDEX} training chromosomes: {chroms}")
    return chroms


def make_subsamples(df, train_chroms):
    """Sample at ELEMENT level, one orientation each, so no sequence is
    ever scored against its own reverse-complement twin."""
    tr_pool = df[df["_chrom"].isin(train_chroms)]
    te_pool = df[~df["_chrom"].isin(train_chroms)]
    say(f"full split: {len(tr_pool)} train rows, {len(te_pool)} test rows")

    def one_per_element(pool, n):
        first = pool.groupby("_element", sort=False).head(1)
        return first.sample(min(n, len(first)), random_state=SEED)

    tr = one_per_element(tr_pool, N_TRAIN)
    te = one_per_element(te_pool, N_TEST)
    say(f"subsample (one orientation per element): "
        f"{len(tr)} train, {len(te)} test")
    assert not set(tr["_element"]) & set(te["_element"]), \
        "element leaked across the split"
    return tr.reset_index(drop=True), te.reset_index(drop=True)


def gc_fraction(seqs):
    """Fraction of G and C in each sequence."""
    s = pd.Series(list(seqs))
    return (s.str.count("[GC]") / s.str.len()).values


# ------------------------------------------------------- 
# 1. alignment
# Smith Watermann

def sw_matrix(test_seqs, train_seqs):
    """Max local-alignment score, test x train. Scoring as in Rafi et al.:
    match +1, mismatch -1, gap open 2, gap extend 1."""
    try:
        import parasail
    except ImportError:
        return sw_matrix_biopython(test_seqs, train_seqs)

    mat = parasail.matrix_create("ACGT", 1, -1)
    say("Smith-Waterman via parasail")
    t0 = time.time()
    M = np.zeros((len(test_seqs), len(train_seqs)), dtype=np.int16)
    for i, q in enumerate(test_seqs):
        prof = parasail.profile_create_16(q, mat)
        for j, r in enumerate(train_seqs):
            M[i, j] = parasail.sw_striped_profile_16(prof, r, 2, 1).score
        if i and i % 250 == 0:
            el = time.time() - t0
            say(f"  row {i}/{len(test_seqs)} ({el:.0f}s, "
                f"~{el/i*len(test_seqs):.0f}s total)")
    say(f"done in {time.time()-t0:.0f}s")
    return M


def sw_matrix_biopython(test_seqs, train_seqs):
    """Fallback alignment for when parasail is not installed. Much slower."""
    from Bio import Align
    say("parasail unavailable -- using Biopython (slow). "
        "Consider N_TRAIN = N_TEST = 600.")
    al = Align.PairwiseAligner()
    al.mode = "local"
    al.match_score, al.mismatch_score = 1, -1
    al.open_gap_score, al.extend_gap_score = -2, -1
    t0 = time.time()
    M = np.zeros((len(test_seqs), len(train_seqs)), dtype=np.int16)
    for i, q in enumerate(test_seqs):
        for j, r in enumerate(train_seqs):
            M[i, j] = al.score(q, r)
        if i and i % 25 == 0:
            el = time.time() - t0
            say(f"  row {i}/{len(test_seqs)} "
                f"(~{el/i*len(test_seqs)/60:.0f} min total)")
    say(f"done in {time.time()-t0:.0f}s")
    return M


# ----------------------------------------------------------- 
# 2. k-mer Jaccard

def canonical_kmer_sets(seqs, k, vocab):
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


def jaccard_matrix(te_seqs, tr_seqs, k):
    """Canonical k-mer Jaccard, test x train, from one sparse product for the intersections."""
    vocab = {}
    r1, c1 = canonical_kmer_sets(te_seqs, k, vocab)
    r2, c2 = canonical_kmer_sets(tr_seqs, k, vocab)
    n = len(vocab)
    say(f"vocabulary: {n} canonical {k}-mers")
    A = sparse.csr_matrix((np.ones(len(r1), np.float32), (r1, c1)),
                          shape=(len(te_seqs), n))
    B = sparse.csr_matrix((np.ones(len(r2), np.float32), (r2, c2)),
                          shape=(len(tr_seqs), n))
    inter = np.asarray((A @ B.T).todense(), dtype=np.float32)
    a = np.asarray(A.sum(axis=1)).ravel()[:, None]
    b = np.asarray(B.sum(axis=1)).ravel()[None, :]
    union = a + b - inter
    union[union == 0] = 1
    return inter / union


# ---------------------------------------------------------- 
# 3. motifs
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


def motif_profiles(seqs, motifs, label=""):
    """Max PWM log-odds per motif per sequence, scanning both strands."""
    X = onehot(list(seqs))
    n, _, L = X.shape
    prof = np.zeros((n, len(motifs)), dtype=np.float32)
    use_torch = False
    try:
        import torch
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        Xt = torch.tensor(X, device=dev)
        use_torch = True
        say(f"motif scan {label}: torch on {dev}")
    except Exception as e:
        say(f"motif scan {label}: numpy fallback ({e})")

    for m, (_, pfm) in enumerate(motifs):
        c = pfm + MOTIF_PSEUDO
        pwm = np.log2(c / c.sum(axis=0, keepdims=True) / 0.25)
        w = pwm.shape[1]
        if w > L:
            continue
        if use_torch:
            import torch
            k = torch.tensor(np.stack([pwm, pwm[::-1, ::-1].copy()]),
                             device=Xt.device, dtype=Xt.dtype)
            prof[:, m] = torch.nn.functional.conv1d(Xt, k).amax(
                dim=(1, 2)).cpu().numpy()
        else:
            best = np.full(n, -np.inf, np.float32)
            for kern in (pwm, pwm[::-1, ::-1]):
                for off in range(L - w + 1):
                    best = np.maximum(best, np.einsum(
                        "nbw,bw->n", X[:, :, off:off + w], kern))
            prof[:, m] = best
        if m and m % 250 == 0:
            say(f"  motif {m}/{len(motifs)}")
    return prof


def cosine_matrix(A, B):
    """Row-normalised cosine similarity between two sets of profiles."""
    An = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
    Bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-9)
    return An @ Bn.T


def overfit_nn(sim, train_act, k=10):
    """OverfitNN: mean measured activity of the k most similar training rows."""
    order = np.argsort(-sim, axis=1)[:, :k]
    return train_act[order].mean(axis=1)


# --------------------------------------------------------------- 
# main

def main():
    """Run the three measures on the subsample and report the comparison."""
    os.makedirs(FIGDIR, exist_ok=True)
    os.makedirs(OUTDIR, exist_ok=True)

    df = load()
    train_chroms = read_split()
    tr, te = make_subsamples(df, train_chroms)

    tr_seqs, te_seqs = tr["_seq"].tolist(), te["_seq"].tolist()
    tr_act, te_act = tr["_act"].values, te["_act"].values
    te_gc = gc_fraction(te_seqs)

    measures = {}

    say("\n--- 1/3 Smith-Waterman ---")
    measures["SW"] = sw_matrix(te_seqs, tr_seqs)

    say(f"\n--- 2/3 canonical {KMER_K}-mer Jaccard ---")
    measures["Jaccard"] = jaccard_matrix(te_seqs, tr_seqs, KMER_K)

    if os.path.exists(JASPAR_FILE):
        say("\n--- 3/3 JASPAR motif-profile cosine ---")
        motifs = read_jaspar(JASPAR_FILE)
        say(f"loaded {len(motifs)} motifs")
        Pte = motif_profiles(te_seqs, motifs, "(test)")
        Ptr = motif_profiles(tr_seqs, motifs, "(train)")
        np.save(f"{OUTDIR}/motif_profiles_test.npy", Pte)
        np.save(f"{OUTDIR}/motif_profiles_train.npy", Ptr)
        measures["MotifCos"] = cosine_matrix(Pte, Ptr)
    else:
        say(f"\n[skipping motifs: {JASPAR_FILE} not found]")

    maxsim = {k: M.max(axis=1) for k, M in measures.items()}
    np.savez(f"{OUTDIR}/max_similarities.npz",
             test_activity=te_act, test_gc=te_gc, **maxsim)
    tr[["_element", "_seq", "_act", "_chrom"]].to_csv(
        f"{OUTDIR}/train_subsample.csv", index=False)
    te[["_element", "_seq", "_act", "_chrom"]].to_csv(
        f"{OUTDIR}/test_subsample.csv", index=False)

    names = list(maxsim)

    say("\n" + "=" * 64)
    say("AGREEMENT BETWEEN MEASURES  (max similarity per test sequence)")
    say("=" * 64)
    for a, b in itertools.combinations(names, 2):
        say(f"{a:10s} vs {b:10s}  "
            f"Pearson r={stats.pearsonr(maxsim[a], maxsim[b])[0]:+.3f}   "
            f"Spearman rho={stats.spearmanr(maxsim[a], maxsim[b]).correlation:+.3f}")
    say("\nrho above ~0.9 means the measures are near-interchangeable and the")
    say("off-diagonal cells will be thin. Below ~0.7 leaves real room.")

    say("\n" + "=" * 64)
    say("CONFOUND CHECK: similarity vs GC content of the test sequence")
    say("=" * 64)
    for a in names:
        say(f"{a:10s} vs GC    r = {stats.pearsonr(maxsim[a], te_gc)[0]:+.3f}")
    say(f"{'activity':10s} vs GC    r = {stats.pearsonr(te_act, te_gc)[0]:+.3f}")

    say("\n" + "=" * 64)
    say("2x2 OCCUPANCY AT MEDIAN SPLITS")
    say("=" * 64)
    for a, b in [("SW", n) for n in names if n != "SW"]:
        x, y = maxsim[a], maxsim[b]
        hx, hy = x > np.median(x), y > np.median(y)
        say(f"\n{a} (rows) x {b} (cols), n={len(x)}")
        say(f"              low {b:10s} high {b}")
        say(f"low  {a:8s} {np.sum(~hx & ~hy):10d} {np.sum(~hx & hy):12d}")
        say(f"high {a:8s} {np.sum(hx & ~hy):10d} {np.sum(hx & hy):12d}")
        say(f"  key cell (low {a}, high {b}) holds {np.sum(~hx & hy)} sequences")

    say("\n" + "=" * 64)
    say("EXPERIMENT 1: NEIGHBOUR-LABEL TRANSFER (OverfitNN, k=10)")
    say("=" * 64)
    for name, M in measures.items():
        pred = overfit_nn(M, tr_act, k=10)
        r = stats.pearsonr(pred, te_act)[0]
        say(f"{name:10s}  Pearson r = {r:+.3f}   R^2 = {r**2:.3f}")
    gc_only = stats.pearsonr(te_gc, te_act)[0]
    say(f"{'GC only':10s}  Pearson r = {gc_only:+.3f}   R^2 = {gc_only**2:.3f}")
    say("\nA measure that does not beat GC alone is not carrying motif or")
    say("homology information beyond composition.")

    n_pan = max(len(list(itertools.combinations(names, 2))), 1)
    fig, axes = plt.subplots(1, n_pan, figsize=(4.2 * n_pan, 4))
    axes = np.atleast_1d(axes)
    for ax, (a, b) in zip(axes, itertools.combinations(names, 2)):
        ax.scatter(maxsim[a], maxsim[b], s=4, alpha=0.25, rasterized=True)
        ax.axvline(np.median(maxsim[a]), color="k", lw=0.6, ls="--")
        ax.axhline(np.median(maxsim[b]), color="k", lw=0.6, ls="--")
        ax.set_xlabel(f"max {a} to training set")
        ax.set_ylabel(f"max {b} to training set")
        ax.set_title(
            f"rho = {stats.spearmanr(maxsim[a], maxsim[b]).correlation:+.3f}")
    fig.tight_layout()
    fig.savefig(f"{FIGDIR}/fig3_measure_agreement.pdf", dpi=200)
    plt.close(fig)
    say(f"\nwrote {FIGDIR}/fig3_measure_agreement.pdf")

    with open(f"{OUTDIR}/measures_subsample_summary.txt", "w") as fh:
        fh.write("\n".join(_log))
    say(f"wrote {OUTDIR}/measures_subsample_summary.txt")


if __name__ == "__main__":
    main()
