"""All methods over the ten matched control draws.

For each cohort and each draw (seed 0..9: same positives, newly matched controls)
every method is scored out-of-fold on the same patient-grouped 5-fold split (fold
seed = draw seed): BTTR, CP surrogate, clinical features, the HuBERT-ECG probe with
C = 0.1 and with C tuned by inner CV in each training fold, the CNN, and the ridge
logistic regression on the flattened median beat ("linear", C tuned by an inner
patient-grouped 5-fold CV in each training fold, by the pooled inner AUROC as for the
tuned HuBERT probe, core.baselines.linear_fit), all on the aligned median beat, plus age alone as a check on the matching.
Reported per draw and as mean +/- SD over the draws. Every method's out-of-fold scores
are pooled over the folds after core.evaluate.fold_rescale: each fold's test decision
scores are z-scored by the mean and SD of the same model's scores on that fold's
training rows (age alone is a record attribute and is not rescaled).

Usage: python -m experiments.benchmark_draws [--ratio 3] [--checkpoint Edoardo-Coppola/hubert-ecg-base]
Writes results/benchmark_draws_r<ratio>.csv and the out-of-fold scores of every
draw, with labels and patient ids, to results/benchmark_draws_r<ratio>_scores.npz
(keys "<cohort>|<seed>|<name>", cohort afib or aflt) for pooled_paired.py; the saved
scores are the rescaled out-of-fold scores.
With --checkpoint: BTTR and the probe of that HuBERT-ECG checkpoint (C = 0.1 and the
tuned C) on the same draws and folds, to results/benchmark_draws_r<ratio>_<name>.csv
and results/benchmark_draws_r<ratio>_scores_<name>.npz (hubert_probe.checkpoint_file).

It also writes results/tuned_scoring_check.csv (results/tuned_scoring_check_<name>.csv
with --checkpoint), a check of the pooled scoring: for every method scored out-of-fold
(BTTR, CP, clinical, the two HuBERT probes, linear, the CNN; not age, which has no
folds), per draw, the AUROC of the pooled rescaled out-of-fold scores, the AUROC of the
pooled scores before rescaling, the mean of the five per-fold AUROCs, and for the
methods whose C is tuned per outer fold (linear and hubert_tuned) the C chosen in each
fold (columns cohort, seed, method, auroc_pooled, auroc_pooled_unscaled,
auroc_fold_mean, c_fold0 to c_fold4; the C columns are empty for the other methods).
It lets BTTR be compared with each baseline under both scorings; it is read by the
session and changes no reported number.

run_draws() scores the methods over the draws for any cohort frames, record builder and
tensor builder; main() calls it on the two full cohorts, and experiments/confounders.py
calls it on the restricted cohorts.
"""
from __future__ import annotations

import argparse
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from core import config
from core import preprocess as pp
from experiments.attia_cnn import cnn_oof
from experiments.final_eval import oof
from experiments.harden_afsr import N_SEEDS, NEG_RATIO, _afsr_frames, _build_recs, load_db
from experiments.hubert_probe import DEFAULT_CHECKPOINT, add_checkpoint_argument, checkpoint_file, embeddings_for

METHODS = ("bttr", "cp", "clinical", "hubert", "hubert_tuned", "linear")
CHECKPOINT_METHODS = ("bttr", "hubert", "hubert_tuned")   # with --checkpoint: BTTR and that checkpoint's probes
N_OUTER = 5


def outer_folds(y, g, seed):
    """The outer folds every method of a draw is scored on (final_eval.oof, attia_cnn.cnn_oof)."""
    return list(StratifiedGroupKFold(N_OUTER, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, g))


def scoring_row(tag, seed, method, y, s, folds, cs=None, raw=None):
    """One row of the scoring check: pooled out-of-fold AUROC of the rescaled scores s and of
    the scores before rescaling (raw), mean per-fold AUROC, and the C chosen in each fold
    for a tuned method (empty for the others)."""
    per_fold = [roc_auc_score(y[te], s[te]) if len(np.unique(y[te])) == 2 else np.nan for _, te in folds]
    row = {"cohort": tag, "seed": seed, "method": method, "auroc_pooled": round(float(roc_auc_score(y, s)), 6),
           "auroc_pooled_unscaled": round(float(roc_auc_score(y, raw)), 6) if raw is not None else np.nan,
           "auroc_fold_mean": round(float(np.nanmean(per_fold)), 6)}
    row.update({f"c_fold{k}": (cs[k] if cs is not None else np.nan) for k in range(len(folds))})
    return row


def median_beat_tensor(recs):
    """The tensor every method of the benchmark reads: the R-peak-aligned median beat of each record."""
    return pp.build_tensor(recs, mode="median_beat")


def default_methods(checkpoint=DEFAULT_CHECKPOINT):
    """The methods main() scores: every method, the CNN and age alone with the small HuBERT-ECG
    checkpoint; BTTR and that checkpoint's probes with another checkpoint."""
    return METHODS + ("cnn", "age") if checkpoint == DEFAULT_CHECKPOINT else CHECKPOINT_METHODS


def run_draws(cohorts, methods=None, draws=None, ratio=NEG_RATIO, checkpoint=DEFAULT_CHECKPOINT,
              make_recs=_build_recs, make_tensor=median_beat_tensor):
    """Score every method out-of-fold on each draw of each cohort.

    cohorts: sequence of (tag, key, pos, healthy), pos the positive records and healthy the
    control candidates (rows of the PTB-XL metadata, as harden_afsr._afsr_frames returns them),
    tag the cohort's name in the rows and key its prefix in the score keys.
    methods: names among METHODS, "cnn" and "age", scored in that order (default_methods(checkpoint)
    when None). draws: the draw seeds (range(N_SEEDS) when None); the outer fold seed is the draw seed.
    make_recs(pos, healthy, seed, ratio) gives the records of a draw (matched controls included) and
    make_tensor(recs) their (N, T, L) tensor, which BTTR, CP, linear and the CNN read; clinical
    features read the records; the HuBERT probes read checkpoint's embeddings of the records,
    computed only when a probe is among the methods.

    Returns (rows, scores, check_rows): the per-draw AUROC rows (cohort, ratio, seed, method,
    auroc), the scores keyed "<key>|<seed>|<name>" with name y, patient or a method (the
    rescaled out-of-fold scores; age is the record attribute), and the rows of the scoring check
    (scoring_row) of every method but age."""
    methods = tuple(default_methods(checkpoint) if methods is None else methods)
    unknown = [m for m in methods if m not in METHODS + ("cnn", "age")]
    if unknown:
        raise ValueError(f"unknown methods {unknown}; known: {METHODS + ('cnn', 'age')}")
    draws = range(N_SEEDS) if draws is None else draws
    rows = []; saved = {}; check_rows = []
    for tag, key, pos, healthy in cohorts:
        age = pd.concat([pos, healthy]).set_index("ecg_id").age
        for seed in draws:
            recs = make_recs(pos, healthy, seed, ratio)
            y = np.array([r.label for r in recs]); g = np.array([r.patient_id for r in recs])
            T = make_tensor(recs)
            emb = embeddings_for(recs, checkpoint) if {"hubert", "hubert_tuned"} & set(methods) else None
            folds = outer_folds(y, g, seed)
            infos = {}; scores = {}
            for m in methods:
                if m == "age":
                    scores[m] = age.loc[[int(r.record_id) for r in recs]].to_numpy().astype(float)
                    continue
                infos[m] = {}
                if m == "cnn":
                    scores[m] = cnn_oof(np.transpose(T, (0, 2, 1)).astype(np.float32), y, g, fold_seed=seed, info=infos[m])
                    continue
                scores[m] = oof(m, recs, T, emb, y, g, fold_seed=seed, info=infos[m])
                inf = infos[m]
                if len(inf["folds"]) != len(folds) or not all(
                        np.array_equal(a, b) for f, h in zip(inf["folds"], folds) for a, b in zip(f, h)):
                    raise RuntimeError(f"{m}: outer folds differ from the folds of the scoring check")
            for m, s in scores.items():
                if m != "age":
                    check_rows.append(scoring_row(tag, seed, m, y, s, folds, infos[m].get("c"), infos[m]["raw"]))
            res = {m: roc_auc_score(y, s) for m, s in scores.items()}
            saved[f"{key}|{seed}|y"] = y; saved[f"{key}|{seed}|patient"] = g.astype(str)
            for m, s in scores.items():
                saved[f"{key}|{seed}|{m}"] = np.asarray(s, dtype=np.float64)
            for m, v in res.items():
                rows.append({"cohort": tag, "ratio": ratio, "seed": seed, "method": m, "auroc": round(v, 6)})
            print(f"  {tag} r={ratio} draw {seed}: " + "  ".join(f"{m}={v:.3f}" for m, v in res.items()), flush=True)
    return rows, saved, check_rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratio", type=int, default=NEG_RATIO)
    add_checkpoint_argument(ap)
    args = ap.parse_args(argv)
    ratio, checkpoint = args.ratio, args.checkpoint
    db = load_db()
    cohorts = [(tag, key, *_afsr_frames(db, inc))
               for inc, tag, key in ((False, "AFIB (primary)", "afib"), (True, "AFIB+AFLT (secondary)", "aflt"))]
    rows, saved, check_rows = run_draws(cohorts, default_methods(checkpoint), range(N_SEEDS), ratio, checkpoint)
    df = pd.DataFrame(rows)
    out = config.RESULTS_DIR / checkpoint_file(f"benchmark_draws_r{ratio}.csv", checkpoint)
    df.to_csv(out, index=False)
    np.savez(config.RESULTS_DIR / checkpoint_file(f"benchmark_draws_r{ratio}_scores.npz", checkpoint), **saved)
    print(df.groupby(["cohort", "method"]).auroc.agg(["mean", lambda v: v.std(ddof=0)]).round(3).to_string())
    chk = pd.DataFrame(check_rows)
    chk_out = config.RESULTS_DIR / checkpoint_file("tuned_scoring_check.csv", checkpoint)
    chk.to_csv(chk_out, index=False)
    print(chk.groupby(["cohort", "method"])[["auroc_pooled", "auroc_pooled_unscaled", "auroc_fold_mean"]].mean().round(3).to_string())
    print(f"\nWrote {out} and {chk_out}")


if __name__ == "__main__":
    main()
