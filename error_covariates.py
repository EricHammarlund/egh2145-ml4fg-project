#!/usr/bin/env python3
"""
error_covariates.py -- the correlational test for ablation.py.

The ablation investigates whether deleting a test sequence's motif
neighbors makes the sequence get worse. 

Here we check the observational question: across the test set, is per-sequence error related to how motif-similar a
sequence is to training, once contrlling for alternatives

Four covariates per test sequence:
    gc          GC content. 
    max_sw      best Smith-Waterman score against any training sequence, which was the leakage measure Rafi et al. use.
    motif_norm  length of the sequence's own motif profile. a sequence's own
                motif content is correlated with how motif-similar it is to
                everything else, so it has to be in the regression or max_cos
                will absorb it.
    max_cos     best motif-profile cosine against any training sequence.
                

Error is averaged over several seeds first.

Imports the pipeline from ablation.py, so the splits, the one-hot
encoding and the network are identical.

    python error_covariates.py # 3 seeds
    python error_covariates.py --seeds 5
"""

import os
import sys
import time
import numpy as np

import ablation as ab

OUTDIR = "out_covariates"
N_SEEDS = ab._int_arg("--seeds", 3)
CHUNK = 256          # rows of the test matrix per cosine block

os.makedirs(OUTDIR, exist_ok=True)
_log = open(os.path.join(OUTDIR, "covariates_summary.txt"), "w")


def say(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    _log.write(msg + "\n")
    _log.flush()


def gc_content(seqs):
    return np.array([(s.count("G") + s.count("C")) / max(len(s), 1) for s in seqs])


def ols_hc1(X, y, names):
    """OLS with heteroskedasticity-robust (HC1) standard errors.

    Squared errors are badly heteroskedastic -- the variance of the residual
    grows with the fitted value -- so the textbook SEs would be too small and
    every coefficient would look significant.
    """
    n, k = X.shape
    Xd = np.column_stack([np.ones(n), X])
    beta, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    resid = y - Xd @ beta
    XtX_inv = np.linalg.inv(Xd.T @ Xd)
    meat = (Xd * (resid ** 2)[:, None]).T @ Xd
    cov = XtX_inv @ meat @ XtX_inv * (n / (n - k - 1))
    se = np.sqrt(np.diag(cov))
    t = beta / se
    # normal approximation. n is 2000 here so the t/z distinction is noise.
    from math import erfc, sqrt
    p = np.array([erfc(abs(v) / sqrt(2)) for v in t])
    r2 = 1.0 - resid.var() / y.var()
    say(f"    {'term':<12} {'beta':>10} {'HC1 se':>10} {'t':>7} {'p':>9}")
    for nm, b, s, tv, pv in zip(["intercept"] + names, beta, se, t, p):
        say(f"    {nm:<12} {b:>10.4f} {s:>10.4f} {tv:>7.2f} {pv:>9.3f}")
    say(f"    R2 = {r2:.4f}   n = {n}")
    return beta, se, t, p, r2


def main():
    t_start = time.time()
    say("=" * 72)
    say("per-sequence error against similarity covariates")
    say("=" * 72)

    tr, te = ab.load_and_split()
    y_true = te["_act"].values.astype(np.float32)
    n_te = len(te)

    # ---------------------------------------------------------- 
    # covariates

    Pte = np.load(f"{ab.CACHE}/motif_test_full.npy").astype(np.float32)
    Ptr = np.load(f"{ab.CACHE}/motif_train_full.npy").astype(np.float32)
    SW = np.load(f"{ab.CACHE}/sw_full.npy")

    say(f"\ncached matrices: motif test {Pte.shape}, motif train {Ptr.shape}, sw {SW.shape}")
    assert Pte.shape[0] == n_te == SW.shape[0], (
        f"cache has {Pte.shape[0]} test rows but load_and_split gave {n_te}. "
        "the subsample is not reproducing -- check SEED and N_TEST."
    )
    assert Ptr.shape[0] == len(tr), (
        f"cache has {Ptr.shape[0]} training rows but load_and_split gave {len(tr)}."
    )

    gc = gc_content(te["_seq"].tolist())
    max_sw = SW.max(axis=1).astype(np.float64)
    motif_norm = np.linalg.norm(Pte, axis=1).astype(np.float64)

    # max cosine against training, in blocks
    say("computing max motif cosine against training ...")
    t0 = time.time()
    Ptr_n = Ptr / np.maximum(np.linalg.norm(Ptr, axis=1, keepdims=True), 1e-9)
    Pte_n = Pte / np.maximum(np.linalg.norm(Pte, axis=1, keepdims=True), 1e-9)
    max_cos = np.empty(n_te, dtype=np.float64)
    for i in range(0, n_te, CHUNK):
        block = Pte_n[i:i + CHUNK] @ Ptr_n.T
        max_cos[i:i + CHUNK] = block.max(axis=1)
    say(f"  done in {(time.time()-t0)/60:.1f} min")
    del Ptr, Ptr_n, Pte_n, SW

    # ------------------------------------------------------------ 
    # training

    say(f"\ntraining {N_SEEDS} baseline models to average per-sequence error")
    val_rng = np.random.default_rng(ab.SEED)
    all_elems = np.unique(tr["_element"].values)
    val_elems = set(val_rng.choice(
        all_elems, int(len(all_elems) * ab.VAL_FRAC), replace=False))

    preds = []
    for s in range(N_SEEDS):
        yhat = ab.train_once(tr, te["_seq"].tolist(), s, f"baseline s{s}", val_elems)
        preds.append(yhat)
    P = np.vstack(preds)
    sq_err = ((P - y_true[None, :]) ** 2).mean(axis=0)
    abs_err = (np.abs(P - y_true[None, :])).mean(axis=0)
    say(f"\nmean squared error over {N_SEEDS} seeds: {sq_err.mean():.4f}")

    # ---------------------------------------------------------- 
    # regression

    names = ["gc", "max_sw", "motif_norm", "max_cos"]
    raw = np.column_stack([gc, max_sw, motif_norm, max_cos])
    Z = (raw - raw.mean(axis=0)) / raw.std(axis=0)

    say("\n" + "-" * 72)
    say("univariate Pearson r with mean squared error")
    say("-" * 72)
    for j, nm in enumerate(names):
        r = np.corrcoef(raw[:, j], sq_err)[0, 1]
        say(f"    {nm:<12} r = {r:+.4f}")

    say("\n" + "-" * 72)
    say("multiple regression, squared error ~ standardised covariates")
    say("-" * 72)
    ols_hc1(Z, sq_err, names)

    say("\n" + "-" * 72)
    say("same model on absolute error (squared error is very skewed)")
    say("-" * 72)
    ols_hc1(Z, abs_err, names)

    clean = max_sw <= ab.SW_THRESHOLD
    say("\n" + "-" * 72)
    say(f"restricted to no detectable homolog, max_sw <= {ab.SW_THRESHOLD} "
        f"(n = {clean.sum()})")
    say("-" * 72)
    sub = ["gc", "motif_norm", "max_cos"]
    Zc = raw[clean][:, [0, 2, 3]]
    Zc = (Zc - Zc.mean(axis=0)) / Zc.std(axis=0)
    ols_hc1(Zc, sq_err[clean], sub)

    np.savez(os.path.join(OUTDIR, "error_covariates.npz"),
             sq_err=sq_err, abs_err=abs_err, gc=gc, max_sw=max_sw,
             motif_norm=motif_norm, max_cos=max_cos)
    say(f"\nwrote {OUTDIR}/error_covariates.npz and {OUTDIR}/covariates_summary.txt")
    say(f"total {(time.time()-t_start)/60:.1f} min")


if __name__ == "__main__":
    main()
