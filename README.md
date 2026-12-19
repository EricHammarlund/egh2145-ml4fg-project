# Alignment or motif space? Comparing train/test similarity definitions in MPRA activity models

Eric Hammarlund (egh2145) 
COMS W4762, Machine Learning for Functional Genomics, Fall 2026

## The question

Models that predict regulatory activity from DNA sequence are tested on held-out
chromosomes. Rafi et al. showed that this does not prevent leakage: homologous
sequences are scattered across chromosomes, so a test sequence can have a near-copy
in training. Their fix detects homology with Smith-Waterman local alignment.

Alignment measures shared ancestry, but a convolutional network's first layer learns
motifs. If what a model uses is shared motif content rather than shared ancestry,
splits built on alignment/ancestry could leave leakage in place, but report the test set as
clean. The goal of this project was to determine whether this leakage happens and results in memorization from homologues, rather that learning of meaningful grammar.

The work has two core experiments. The first compares three definitions of train/test similarity by how well each one's nearest neighbours predict held-out activity. The second removes a test set's nearest motif neighbours from training, retrains, and asks whether those
test sequences degrade more than random removal of equal size makes them.

## Results/Answer

The results show that motif-defined neighbourhoods do carry more label information than alignment-defined ones, and the gap is largest where alignment finds nothing. But, removing those neighbours from training does not appear to cost any more than random removal, at removal sizes from 2.2% to 8.9% of the training set, across 18 seeds. This suggests that the information is distributed regulatory grammar, not memorised neighbours. Therefore, alignment-based splits do not hide leakage.

## Running it

```
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Scripts are meant to run in this order. Each writes a summary file and prints the
same thing to stdout.

| script | what it does | writes | runtime |
| --- | --- | --- | --- |
| `explore_data.py` | column detection, activity and GC distributions, 5-mer PCA | `figs/` | ~2 min |
| `compare_measures_subsample.py` | the three similarity measures, 2,000 test x 2,000 training | `out_subsample/` | ~15 min |
| `compare_measures_full.py` | same, against all 58,429 training rows; caches the matrices | `out_full/` | ~50 min |
| `data_checks.py` | row accounting, split sizes, paired bootstrap on the R^2 values | `out_checks/` | ~5 min |
| `ablation.py` | the causal experiment: remove motif neighbours, retrain, compare | `out_ablation/` | ~5 min/seed-set |
| `error_covariates.py` | the correlational one: per-sequence error vs GC, alignment, motif norm, motif cosine | `out_covariates/` | ~4 min |
| `make_agreement_fig.py`, `make_ablation_fig.py`, `make_covariate_fig.py` | report figures, from the cached outputs | `figs/` | seconds |

`ablation.py` takes `--seeds N`, and `--dose` to run removal sizes k = 1, 3 and 10
rather than k = 10 alone. The results in the report are `--dose --seeds 18`.

Everything after `compare_measures_full.py` reads its cached matrices from
`out_full/`, so that script has to run first and it is the slow one.

## Data

Not included in this repository, as it was large and taken from existing work cited

- `Agarwal_K562.tsv` — the K562 lentiMPRA of Agarwal et al., in the preprocessed form
  Rafi et al. deposited on Zenodo, doi:10.5281/zenodo.14715096. 226,253 rows.
- `chromosomal_splits/` — from the same Zenodo record. Each `train_chroms_N.txt` lists
  seven training chromosomes; everything else is test.
- `jaspar_pfms.txt` — JASPAR 2024 CORE vertebrates, 1,019 position frequency matrices,
  downloaded separately.

## Notes

**parasail is not necessary.** It is only needed by `compare_measures_full.py`, to compute the Smith-Waterman matrix. There is no prebuilt arm64 wheel, so on Apple Silicon pip builds from source and needs autotools first: `brew install autoconf automake libtool`. I did not need this myself, as I moved to an arm64 environment *after* that matrix was already cached, so I have not tested it. To rerun only the downstream analysis, the cached matrices are enough.

**Two observed bugs**, which I found while running the ablation. Both were fixed in
`ablation.py`:

1. The validation split was originally drawn from the already-ablated training set, so
   each condition stopped early against different data. Ablated models came out looking
   *better* than baseline, which is what gave it away. The validation elements are now
   chosen once, before any ablation, and are never removed.
2. The learning rate was 1e-3 with patience 6. On identical data, baseline validation
   R^2 ranged from 0.257 to 0.325, and some runs barely trained at all. At 3e-4 with
   patience 10 the spread across 18 seeds is 0.068, almost all of it one seed.
