#!/usr/bin/env python3
"""
data_checks.py
-> row accounting, split sizes, the R^2 definition, and
puts bootstrap intervals on the R^2 values.

Run from the same directory as compare_measures_full.py.  
Needs:
    Agarwal_K562.tsv
    chromosomal_splits/train_chroms_{0,1,2}.txt
    out_full/sw_full.npy
    out_full/motif_test_full.npy
    out_full/motif_train_full.npy

    python data_checks.py 2>&1 | tee logs/data_checks_console.log

"""

import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

TSV = "Agarwal_K562.tsv"
SPLIT_DIR = "chromosomal_splits"
CACHE = "out_full" # matrices computed by compare_measures_full.py
OUTDIR = "out_checks"
N_TEST = 2000
SEED = 0
SW_THRESHOLD = 60
K_NN = 10
N_BOOT = 10000

_log = []


def say(msg=""):
    """Print and keep a copy, so the run log can be written out later."""
    print(msg, flush=True)
    _log.append(str(msg))


def rule(title):
    """Section heading in the log."""
    say("\n" + "=" * 70)
    say(title)
    say("=" * 70)


# ------------------------------------------------------------------ 
# loading

def constant_flanks(seqs):
    """Length of the identical 5' and 3' adapter shared by every row."""
    first = seqs[0]
    n = len(first)
    pre = 0
    while pre < n and all(s[pre] == first[pre] for s in seqs[:500]):
        pre += 1
    suf = 0
    while suf < n - pre and all(s[-1 - suf] == first[-1 - suf] for s in seqs[:500]):
        suf += 1
    return pre, suf


def load_raw():
    """The TSV exactly as distributed, before any filtering."""
    if not os.path.exists(TSV):
        sys.exit(f"ERROR: {TSV} not found. Run from the project directory.")
    return pd.read_csv(TSV, sep="\t")


def load_filtered(raw):
    """Drop incomplete rows, trim the adapters, add the derived columns."""
    df = raw[raw["seq"].notna() & raw["mean_value"].notna()
             & raw["chrom"].notna()].copy()
    s = df["seq"].astype(str).str.upper()
    pre, suf = constant_flanks(s.values)
    full = len(s.iloc[0])
    df["_seq"] = s.str[pre: full - suf]
    df["_act"] = pd.to_numeric(df["mean_value"], errors="coerce")
    df["_chrom"] = df["chrom"].astype(str).str.lower()
    df["_element"] = df["seq_id"].astype(str).str.replace(r"_Reversed$", "",
                                                          regex=True)
    df = df[df["_act"].notna()]
    return df, pre, suf


def split_chroms(i):
    """Training chromosome names for split i."""
    path = os.path.join(SPLIT_DIR, f"train_chroms_{i}.txt")
    return [l.strip().lower() for l in open(path) if l.strip()]


def build_sets(df, split_index=0):
    """Split by chromosome and draw the test subsample, matching compare_measures_full.py."""
    chroms = split_chroms(split_index)
    tr = df[df["_chrom"].isin(chroms)]
    te_pool = df[~df["_chrom"].isin(chroms)]
    te = (te_pool.groupby("_element", sort=False).head(1)
          .sample(min(N_TEST, te_pool["_element"].nunique()), random_state=SEED))
    return tr.reset_index(drop=True), te.reset_index(drop=True), len(te_pool)


# =========================================================== 
# PART A

def part_a():
    """Row accounting, split sizes, and chromosome inventory."""
    rule("A1.  ROW ACCOUNTING")

    raw = load_raw()
    n_raw = len(raw)
    say(f"rows in {TSV}:                      {n_raw:,}")

    miss_seq = raw["seq"].isna().sum()
    miss_act = raw["mean_value"].isna().sum()
    miss_chr = raw["chrom"].isna().sum()
    any_miss = (raw["seq"].isna() | raw["mean_value"].isna()
                | raw["chrom"].isna()).sum()
    say(f"  missing seq:                      {miss_seq:,}")
    say(f"  missing mean_value:               {miss_act:,}")
    say(f"  missing chrom:                    {miss_chr:,}")
    say(f"  rows missing at least one:        {any_miss:,}")

    df, pre, suf = load_filtered(raw)
    n_kept = len(df)
    nonnum = any_miss - (n_raw - n_kept)
    say(f"rows surviving the filters:         {n_kept:,}")
    say(f"  (also dropped: non-numeric mean_value: {-nonnum if nonnum < 0 else 0:,})")
    say(f"total dropped:                      {n_raw - n_kept:,}")
    say(f"adapters trimmed: 5' {pre} bp, 3' {suf} bp "
        f"-> {len(df['_seq'].iloc[0])} bp insert")

    say(f"\nreconciliation: {n_raw:,} raw - {n_raw-n_kept:,} dropped = {n_kept:,} usable")

    rule("A2.  SPLIT SIZES")
    say(f"{'split':<8}{'train chroms':<10}{'train rows':>12}{'test rows':>12}"
        f"{'train %':>10}")
    for i in (0, 1, 2):
        chroms = split_chroms(i)
        n_tr = int(df["_chrom"].isin(chroms).sum())
        n_te = n_kept - n_tr
        say(f"{i:<8}{len(chroms):<10}{n_tr:>12,}{n_te:>12,}"
            f"{100 * n_tr / n_kept:>9.1f}%")
        say(f"        {', '.join(chroms)}")


    rule("A3.  CHROMOSOME INVENTORY")
    counts = df["_chrom"].value_counts()
    tr0 = set(split_chroms(0))
    say(f"{'chrom':<10}{'rows':>10}  in split-0 train?")
    for c, n in counts.items():
        say(f"{c:<10}{n:>10,}  {'yes' if c in tr0 else 'no'}")
    say(f"\ndistinct chromosomes: {len(counts)}")
    odd = [c for c in counts.index
           if not c.startswith("chr") or c[3:] not in
           [str(i) for i in range(1, 23)] + ["x", "y", "m"]]
    say(f"non-standard chromosome labels: {odd if odd else 'none'}")

    return df


# =========================================================== 
# PART B

def onn(S, tr_act, k=K_NN):
    """OverfitNN: mean measured activity of the k most similar training rows."""
    idx = np.argpartition(-S, kth=k, axis=1)[:, :k]
    return tr_act[idx].mean(axis=1)


def r2_pearson(pred, y):
    """Squared Pearson correlation. This is what compare_measures_full.py
    reports as R2, since it prints r**2 directly. Not the same quantity as the
    nested-regression R2 from r2_of(), which is ordinary least squares. Both are
    computed below so the report can state which is which."""
    return stats.pearsonr(pred, y)[0] ** 2


def r2_predictive(pred, y):
    """1 - SSE/SST. Penalises bias and miscalibration; r^2 does not."""
    ss_res = np.sum((y - pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return 1.0 - ss_res / ss_tot


def boot_block(label, pred_sw, pred_mo, y, rng):
    """Bootstrap both measures on the SAME resampled rows, so the interval on
    their difference accounts for the fact that they share the test set."""
    n = len(y)
    say(f"\n--- {label}  (n = {n:,}) ---")
    if n < 30:
        say("  too few sequences to bootstrap meaningfully; skipping")
        return

    for fname, fn in (("squared Pearson", r2_pearson),
                      ("predictive R^2 ", r2_predictive)):
        obs_sw, obs_mo = fn(pred_sw, y), fn(pred_mo, y)
        bs_sw = np.empty(N_BOOT)
        bs_mo = np.empty(N_BOOT)
        for b in range(N_BOOT):
            ix = rng.integers(0, n, n)          # paired: same rows both measures
            bs_sw[b] = fn(pred_sw[ix], y[ix])
            bs_mo[b] = fn(pred_mo[ix], y[ix])
        diff = bs_mo - bs_sw
        lo_s, hi_s = np.percentile(bs_sw, [2.5, 97.5])
        lo_m, hi_m = np.percentile(bs_mo, [2.5, 97.5])
        lo_d, hi_d = np.percentile(diff, [2.5, 97.5])
        frac = float(np.mean(diff <= 0))

        say(f"  [{fname}]")
        say(f"    Smith-Waterman   {obs_sw:.3f}   95% CI [{lo_s:.3f}, {hi_s:.3f}]")
        say(f"    motif cosine     {obs_mo:.3f}   95% CI [{lo_m:.3f}, {hi_m:.3f}]")
        say(f"    difference       {obs_mo - obs_sw:+.3f}   "
            f"95% CI [{lo_d:+.3f}, {hi_d:+.3f}]")
        say(f"    resamples with motif <= SW: {frac:.3f}")


def part_b(df):
    """Paired bootstrap on the R2 values, using the cached similarity matrices."""
    rule("B.  PAIRED BOOTSTRAP ON THE R^2 VALUES")

    need = [f"{CACHE}/sw_full.npy", f"{CACHE}/motif_test_full.npy",
            f"{CACHE}/motif_train_full.npy"]
    missing = [p for p in need if not os.path.exists(p)]
    if missing:
        say(f"MISSING CACHES: {missing}")
        say("Re-run compare_measures_full.py first; Part A results above still stand.")
        return

    tr, te, n_te_pool = build_sets(df, 0)
    say(f"training rows: {len(tr):,}   test pool: {n_te_pool:,}   "
        f"test subsample: {len(te):,}")

    tr_act = tr["_act"].values
    y = te["_act"].values

    say("loading cached similarity matrices ...")
    SW = np.load(need[0]).astype(np.float32)
    Pte = np.load(need[1]).astype(np.float32)
    Ptr = np.load(need[2]).astype(np.float32)
    if SW.shape != (len(te), len(tr)):
        say(f"SHAPE MISMATCH: SW is {SW.shape}, expected {(len(te), len(tr))}.")
        say("The caches were built from a different split or subsample. Stop")
        say("and re-run compare_measures_full.py before trusting anything below.")
        return

    # cosine between motif profiles
    Pte_n = Pte / (np.linalg.norm(Pte, axis=1, keepdims=True) + 1e-9)
    Ptr_n = Ptr / (np.linalg.norm(Ptr, axis=1, keepdims=True) + 1e-9)
    MO = Pte_n @ Ptr_n.T

    pred_sw = onn(SW, tr_act)
    pred_mo = onn(MO, tr_act)

    maxsw = SW.max(axis=1)
    hom = maxsw > SW_THRESHOLD
    say(f"test sequences above SW {SW_THRESHOLD}: {int(hom.sum()):,} "
        f"({100 * hom.mean():.1f}%)")

    rng = np.random.default_rng(SEED)
    boot_block("ALL TEST SEQUENCES", pred_sw, pred_mo, y, rng)
    boot_block(f"HOMOLOGS ONLY (max SW > {SW_THRESHOLD})",
               pred_sw[hom], pred_mo[hom], y[hom], rng)
    boot_block(f"NO DETECTABLE HOMOLOG (max SW <= {SW_THRESHOLD})",
               pred_sw[~hom], pred_mo[~hom], y[~hom], rng)


def main():
    """Run both parts and write the summary."""
    say("data_checks.py")
    say(f"numpy {np.__version__}  pandas {pd.__version__}")
    df = part_a()
    part_b(df)
    os.makedirs(OUTDIR, exist_ok=True)
    with open(f"{OUTDIR}/data_checks_summary.txt", "w") as fh:
        fh.write("\n".join(_log) + "\n")
    say(f"\nwrote {OUTDIR}/data_checks_summary.txt")


if __name__ == "__main__":
    main()
