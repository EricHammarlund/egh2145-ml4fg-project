#!/usr/bin/env python3
"""
ablation.py -- does removing a test set's nearest
motif neighbors from training hurt those sequences in particular?

The goal is to take the test sequences that are clean by alignment but high in motif similarity.
Remove their nearest motif neighbors from the training set, retrain, and ask
whether those test sequences degrade more than the rest of the test set does.
A random-removal ablation of identical size is the control, because deleting any
few thousand training rows hurts everything a little.

What we expect:

  grammar  predicts: targeted removal is no worse than random removal
  leakage  predicts: the targets degrade specifically

To run, run from the project directory.

Needs:
    Agarwal_K562.tsv, chromosomal_splits/, out_full/motif_{test,train}_full.npy

    python ablation.py                 # k=10, 3 seeds  -> 9 training runs
    python ablation.py --quick         # k=10, 1 seed   -> 3 runs
    python ablation.py --dose          # k=1,3,10, 2 seeds -> 10 runs

Removal is by element, so a sequence and its _Reversed twin always leave
together. 

A correction from earlier mistake: removing only one copy would leave the reverse complement in training
and the ablation would do nothing.
"""

import os
import sys
import time
import numpy as np
import pandas as pd

TSV = "Agarwal_K562.tsv"
SPLIT_DIR = "chromosomal_splits"
CACHE = "out_full"
OUTDIR = "out_ablation"
SPLIT_INDEX = 0
N_TEST = 2000
SW_THRESHOLD = 60
SEED = 0

# tweaked these numbers a bit from earlier results
# lr was 1e-3 with patience 6. that gave baselines ranging from val MSE 0.161
# to 0.248 on identical data. some seeds barely trained at all. dropped the
# rate and gave early stopping more room to look past a noisy epoch.
EPOCHS, BATCH, PATIENCE, VAL_FRAC, LR = 60, 256, 10, 0.10, 3e-4

QUICK = "--quick" in sys.argv
DOSE = "--dose" in sys.argv


def _int_arg(flag, default):
    if flag in sys.argv:
        i = sys.argv.index(flag)
        if i + 1 < len(sys.argv):
            return int(sys.argv[i + 1])
    return default


K_LIST = [1, 3, 10] if DOSE else [10]
N_SEEDS = _int_arg("--seeds", 1 if QUICK else (2 if DOSE else 3))

_log = []
RUN_R2 = []


def say(*a):
    m = " ".join(str(x) for x in a)
    print(m, flush=True)
    _log.append(m)


def flush():
    os.makedirs(OUTDIR, exist_ok=True)
    with open(f"{OUTDIR}/ablation_summary.txt", "w") as fh:
        fh.write("\n".join(_log) + "\n")


# ----------------------------------------------------------------- 
# data

def constant_flanks(seqs, n_check=2000):
    first = seqs[0]
    n = len(first)
    pre = 0
    while pre < n and all(s[pre] == first[pre] for s in seqs[:n_check]):
        pre += 1
    suf = 0
    while suf < n - pre and all(s[-1 - suf] == first[-1 - suf] for s in seqs[:n_check]):
        suf += 1
    return pre, suf


def load_and_split():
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
    chroms = [l.strip().lower() for l in
              open(os.path.join(SPLIT_DIR, f"train_chroms_{SPLIT_INDEX}.txt")) if l.strip()]
    tr = df[df["_chrom"].isin(chroms)]
    te_pool = df[~df["_chrom"].isin(chroms)]
    te = (te_pool.groupby("_element", sort=False).head(1)
          .sample(min(N_TEST, te_pool["_element"].nunique()), random_state=SEED))
    say(f"training {len(tr):,} rows ({tr['_element'].nunique():,} elements)   "
        f"test {len(te):,} sequences")
    assert not set(tr["_element"]) & set(te["_element"])
    return tr.reset_index(drop=True), te.reset_index(drop=True)


def onehot(seqs):
    idx = {"A": 0, "C": 1, "G": 2, "T": 3}
    L = len(seqs[0])
    X = np.zeros((len(seqs), 4, L), dtype=np.float32)
    for i, s in enumerate(seqs):
        for j, ch in enumerate(s[:L]):
            b = idx.get(ch)
            if b is not None:
                X[i, b, j] = 1.0
    return X


# -------------------------------------------------------------- 
# training

def train_once(tr_sub, te_seqs, seed, tag, val_elems):
    """val_elems is fixed across every condition, so early stopping is comparable."""
    import torch
    import torch.nn as nn
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(seed)

    is_val = tr_sub["_element"].isin(val_elems).values

    X = onehot(tr_sub["_seq"].tolist())
    y = tr_sub["_act"].values.astype(np.float32)
    Xt, yt = torch.tensor(X[~is_val]), torch.tensor(y[~is_val])
    Xv = torch.tensor(X[is_val]).to(dev)
    yv = torch.tensor(y[is_val]).to(dev)
    Xq = torch.tensor(onehot(te_seqs)).to(dev)

    model = nn.Sequential(
        nn.Conv1d(4, 128, 7, padding=3), nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(2),
        nn.Conv1d(128, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
        nn.Conv1d(64, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
        nn.Flatten(), nn.Dropout(0.3),
        nn.Linear(64 * (X.shape[2] // 8), 64), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(64, 1),
    ).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    lossf = nn.MSELoss()
    best, best_state, bad = np.inf, None, 0
    t0 = time.time()
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), BATCH):
            s = perm[i:i + BATCH]
            opt.zero_grad()
            lossf(model(Xt[s].to(dev)).squeeze(-1), yt[s].to(dev)).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = lossf(model(Xv).squeeze(-1), yv).item()
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        yhat = model(Xq).squeeze(-1).cpu().numpy()
    # val R2 against the variance of the validation labels. 

    val_var = float(yv.var(unbiased=False).item())
    r2v = 1.0 - best / val_var
    dead = "   <-- DEAD, learned ~nothing" if r2v < 0.05 else ""
    say(f"    [{tag} seed {seed}] {len(tr_sub):,} rows, stopped epoch {ep+1}, "
        f"val MSE {best:.4f}, val R2 {r2v:+.3f}, "
        f"{(time.time()-t0)/60:.1f} min{dead}")
    RUN_R2.append((tag, seed, r2v))
    return yhat


# ------------------------------------------------------------------ 
# main

def main():
    need = [f"{CACHE}/motif_test_full.npy", f"{CACHE}/motif_train_full.npy",
            f"{CACHE}/sw_full.npy"]
    missing = [p for p in need if not os.path.exists(p)]
    if missing:
        sys.exit(f"missing caches {missing} -- run compare_measures_full.py first")

    tr, te = load_and_split()
    te_seqs = te["_seq"].tolist()
    y = te["_act"].values

    say("\nloading cached similarities ...")
    Pte = np.load(need[0]).astype(np.float32)
    Ptr = np.load(need[1]).astype(np.float32)
    SW = np.load(need[2]).astype(np.float32)
    if SW.shape != (len(te), len(tr)):
        sys.exit(f"cache shape {SW.shape} != {(len(te), len(tr))}; "
                 "re-run compare_measures_full.py")
    MO = ((Pte / (np.linalg.norm(Pte, axis=1, keepdims=True) + 1e-9))
          @ (Ptr / (np.linalg.norm(Ptr, axis=1, keepdims=True) + 1e-9)).T)

    # --- 
    # target population: clean by alignment, high by motif

    maxsw = SW.max(axis=1)
    maxmo = MO.max(axis=1)
    target = (maxsw <= SW_THRESHOLD) & (maxmo > np.median(maxmo))
    rest = ~target
    say(f"\nTARGETS: {int(target.sum())} test sequences with max SW <= {SW_THRESHOLD} "
        f"and motif cosine above its median")
    say(f"REST:    {int(rest.sum())} test sequences")

    tr_elem = tr["_element"].values

    # one validation set for every condition. It is drawn before any ablation
    # and its elements are never removed, so all models early-stop against the
    # same held-out rows. Letting each condition pick its own split made the
    # ablated runs look better than baseline, which is how I caught this.

    val_rng = np.random.default_rng(SEED)
    all_elems = np.unique(tr_elem)
    val_elems = set(val_rng.choice(all_elems, int(len(all_elems) * VAL_FRAC),
                                   replace=False))
    val_rows = int(tr["_element"].isin(val_elems).sum())
    say(f"\nVALIDATION: {len(val_elems):,} elements / {val_rows:,} rows, "
        f"held fixed and never ablated")

    results = {}
    rng = np.random.default_rng(SEED)

    for K in K_LIST:
        nb = np.argpartition(-MO[target], kth=K, axis=1)[:, :K]
        hit_elems = set(tr_elem[np.unique(nb)]) - val_elems
        drop_motif = tr["_element"].isin(hit_elems).values
        n_drop = int(drop_motif.sum())
        say(f"\n--- k = {K}: top-{K} motif neighbours of the targets ---")
        say(f"  {len(hit_elems):,} distinct training ELEMENTS -> {n_drop:,} rows "
            f"({100*n_drop/len(tr):.1f}% of training)")
        say(f"  removed rows mean activity {tr['_act'].values[drop_motif].mean():+.3f} "
            f"vs kept {tr['_act'].values[~drop_motif].mean():+.3f}")

        other = np.array(sorted(set(tr_elem) - hit_elems - val_elems))
        pick = set(rng.choice(other, min(len(hit_elems), len(other)), replace=False))
        drop_rand = tr["_element"].isin(pick).values
        say(f"  random control: {len(pick):,} elements -> {int(drop_rand.sum()):,} rows, "
            f"mean activity {tr['_act'].values[drop_rand].mean():+.3f}")

        results[K] = (drop_motif, drop_rand)

    # --- train everything ---
    say(f"\n{'='*70}\nTRAINING  ({N_SEEDS} seed(s) x {1 + 2*len(K_LIST)} conditions)\n{'='*70}")
    err = {}
    for sd in range(N_SEEDS):
        err[("baseline", None, sd)] = (train_once(tr, te_seqs, sd, "baseline", val_elems) - y) ** 2
        for K in K_LIST:
            dm, dr = results[K]
            err[("motif", K, sd)] = (train_once(tr[~dm], te_seqs, sd, f"motif-k{K}", val_elems) - y) ** 2
            err[("random", K, sd)] = (train_once(tr[~dr], te_seqs, sd, f"random-k{K}", val_elems) - y) ** 2
        flush()

    # --- 
    # training stability

    base_r2 = [r for t, sd, r in RUN_R2 if t == "baseline"]
    say(f"\n{'='*70}\nTRAINING STABILITY\n{'='*70}")
    say(f"  baseline val R2 across {len(base_r2)} seeds: "
        + ", ".join(f"{r:+.3f}" for r in base_r2))
    if base_r2:
        spread = max(base_r2) - min(base_r2)
        say(f"  spread {spread:.3f}")
        if spread > 0.10:
            say("  >> baselines disagree by more than 0.10 on IDENTICAL data.")
            say("     seed noise is larger than any ablation effect worth finding.")
            say("     treat everything below as uninterpretable.")
    n_dead = sum(1 for t, sd, r in RUN_R2 if r < 0.05)
    if n_dead:
        say(f"  >> {n_dead} run(s) failed to learn. results below are contaminated.")

    # --- 
    # difference in differences

    say(f"\n{'='*70}\nRESULT: change in mean squared error vs the baseline model\n{'='*70}")
    say(f"{'condition':<16}{'targets':>12}{'rest':>12}{'difference':>14}{'relative':>15}")
    base_t = np.mean([err[("baseline", None, s)][target].mean() for s in range(N_SEEDS)])
    base_r = np.mean([err[("baseline", None, s)][rest].mean() for s in range(N_SEEDS)])
    say(f"{'baseline MSE':<16}{base_t:>12.4f}{base_r:>12.4f}{'':>14}{'':>15}")
    did = {}
    rel = {}
    rows_out = []
    for K in K_LIST:
        for cond in ("motif", "random"):
            dt = [err[(cond, K, s)][target].mean() - err[("baseline", None, s)][target].mean()
                  for s in range(N_SEEDS)]
            dr = [err[(cond, K, s)][rest].mean() - err[("baseline", None, s)][rest].mean()
                  for s in range(N_SEEDS)]
            d = np.array(dt) - np.array(dr)
            did[(cond, K)] = d
            for sd_i, (a, b, c) in enumerate(zip(dt, dr, d)):
                rows_out.append((K, cond, sd_i, a, b, c))
            
            rt = 100 * np.mean(dt) / base_t
            rr = 100 * np.mean(dr) / base_r
            rel[(cond, K)] = rt - rr
            say(f"{cond+' k='+str(K):<16}{np.mean(dt):>+12.4f}{np.mean(dr):>+12.4f}"
                f"{np.mean(d):>+14.4f}{rt - rr:>+13.2f}pp")
            if N_SEEDS > 1:
                say(f"{'':<16}{'':>12}{'  per-seed diff:':>12} "
                    + ", ".join(f"{v:+.4f}" for v in d))

    # motif and random share a seed, so the paired per-seed difference is the
    # statistic with the least noise in it.
    #
    # -> random removal is the baseline/floor. 
    # it is what losing that many training rows costs whatever rows they are. 
    # motif minus random checks whether the identity of the removed rows mattered on top of the amount.
    # above zero means the targets lost something specific to them, which points toward
    # memorisation. spanning zero means they did not.
    #

    if N_SEEDS > 1:
        from scipy import stats as _st
        say(f"\n{'='*70}\nPAIRED TEST: per-seed (motif DiD - random DiD)\n{'='*70}")
        for K in K_LIST:
            d = did[("motif", K)] - did[("random", K)]
            m, sd = float(np.mean(d)), float(np.std(d, ddof=1))
            se = sd / np.sqrt(len(d))
            tcrit = float(_st.t.ppf(0.975, len(d) - 1))
            lo, hi = m - tcrit * se, m + tcrit * se
            tstat = m / se if se > 0 else 0.0
            pval = float(2 * (1 - _st.t.cdf(abs(tstat), len(d) - 1)))
            say(f"  k={K}: " + ", ".join(f"{v:+.4f}" for v in d))
            say(f"    mean {m:+.4f}   sd {sd:.4f}   95% CI [{lo:+.4f}, {hi:+.4f}]"
                f"   t={tstat:+.2f}  p={pval:.3f}")
            if lo > 0:
                say("    -> targeted removal hurt the targets more. leakage signature.")
            elif hi < 0:
                say("    -> random removal hurt more. the motif-similar rows are"
                    " redundant.")
            else:
                need = int(np.ceil((tcrit * sd / 0.005) ** 2)) if sd > 0 else 0
                say("    -> interval spans zero: no detectable difference.")
                say(f"       resolving a 0.005 effect would need ~{need} seeds.")

    import csv
    with open(f"{OUTDIR}/ablation_results.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["k", "condition", "seed", "target_delta", "rest_delta", "did"])
        w.writerows(rows_out)
        w.writerow([])
        w.writerow(["baseline_target_mse", f"{base_t:.6f}"])
        w.writerow(["baseline_rest_mse", f"{base_r:.6f}"])
    flush()
    say(f"\nwrote {OUTDIR}/ablation_summary.txt and {OUTDIR}/ablation_results.csv")


if __name__ == "__main__":
    main()
