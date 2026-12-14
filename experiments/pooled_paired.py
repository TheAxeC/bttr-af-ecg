"""Paired 95% CIs for ten-draw mean AUROC differences, pooled over the control draws.

The ten matched control draws share the same positive records, so they are not
independent samples. This script resamples patients once per bootstrap iteration
and applies the same resample to every draw: each iteration draws patients with
replacement from the union of the patients of all ten draws, keeps in each draw the
records of the drawn patients (with their multiplicity), computes the AUROC
difference of each contrast per draw, and averages over the draws. The point
estimate is the mean over the draws of the difference on the full out-of-fold
scores (the protocol P1 mean difference); the CI is the 2.5 and 97.5 percentile of
the bootstrap means, and the fraction is the share of resamples with a positive
mean difference. A resample that leaves any draw with records of a single class (or
with no records) is redrawn, so every interval rests on exactly N_BOOT valid
resamples; the count of redrawn resamples is printed per cohort. The generator is
seeded with SEED, so a rerun gives the same intervals.

Every row also gives p_boot, the two-sided bootstrap p-value of the ten-draw mean
difference over the same N_BOOT patient resamples as the CI:
p = min(1, 2 * min(share of resamples with difference <= 0, share with difference
>= 0)). A two-sided p is twice a share, so its smallest nonzero value is 2 / N_BOOT;
when no resample lies on one side of zero the data support only p < 2 / N_BOOT, and
p_boot is set to 2 / N_BOOT (0.001 at N_BOOT = 2000) with p_boot_at_floor True, read
as "p < 2 / N_BOOT". A contrast whose every resample difference is zero gets p_boot 1.
No test over the ten per-draw differences is reported: the ten draws share every
positive record, so such a test ignores patient sampling; the p-value beside each CI is
p_boot, from the same patient resamples as the CI.

Two sets of contrasts:
  - methods: BTTR minus each baseline (HuBERT-ECG probe tuned and C = 0.1, CNN,
    clinical features, CP surrogate, ridge logistic on the flattened beat "linear"),
    from results/benchmark_draws_r3_scores.npz (written by benchmark_draws.py), to
    results/pooled_paired.csv;
  - alignment: aligned minus unaligned for BTTR and for the CNN, from
    results/matched_ablation_scores.npz (written by matched_ablation.py), to
    results/pooled_paired_alignment.csv.

Usage: python -m experiments.pooled_paired [--checkpoint Edoardo-Coppola/hubert-ecg-base]
With --checkpoint: BTTR minus the probe of that HuBERT-ECG checkpoint (C = 0.1 and the
tuned C), by the same pooled(), from results/benchmark_draws_r3_scores_<name>.npz to
results/pooled_paired_<name>.csv (hubert_probe.checkpoint_file); the alignment
contrasts do not involve the probe and are not recomputed.

The patient resamples are made by patient_resamples(), which
experiments/pooled_auroc_ci.py uses too, so its intervals of each method's own
ten-draw mean AUROC rest on the same resamples as the differences here.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from core import config
from experiments.harden_afsr import N_SEEDS, NEG_RATIO
from experiments.hubert_probe import DEFAULT_CHECKPOINT, add_checkpoint_argument, checkpoint_file

N_BOOT, SEED = 2000, 0
COHORTS = (("afib", "AFIB (primary)"), ("aflt", "AFIB+AFLT (secondary)"))
METHOD_CONTRASTS = {m: ("bttr", m) for m in ("hubert_tuned", "hubert", "cnn", "clinical", "cp", "linear")}
CHECKPOINT_CONTRASTS = {m: ("bttr", m) for m in ("hubert_tuned", "hubert")}
ALIGNMENT_CONTRASTS = {m: (f"{m}_aligned", f"{m}_unaligned") for m in ("bttr", "cnn")}


def _draws(z, key, names, n_draws=N_SEEDS):
    """Per draw: labels, patient ids, and the named score vectors."""
    return [{"y": z[f"{key}|{s}|y"], "g": z[f"{key}|{s}|patient"],
             "s": {n: z[f"{key}|{s}|{n}"] for n in names}} for s in range(n_draws)]


def patient_resamples(draws, rng, n_boot=N_BOOT):
    """The n_boot valid patient resamples shared by every draw, and the count redrawn.

    Each attempt draws len(patients) patients with replacement from the union of the
    patients of all draws (one rng.choice call) and keeps in each draw the rows of the
    drawn patients, with their multiplicity, in the order drawn. An attempt that leaves
    any draw with no rows or with rows of a single class is redrawn and counted.
    Returns (list of n_boot lists of per-draw row indices, number redrawn)."""
    rows_of = [{p: np.where(d["g"] == p)[0] for p in np.unique(d["g"])} for d in draws]
    patients = np.unique(np.concatenate([d["g"] for d in draws]))
    out, redrawn = [], 0
    while len(out) < n_boot:
        chosen = rng.choice(patients, len(patients), replace=True)
        idx = [np.concatenate([r[p] for p in chosen if p in r] or [np.zeros(0, dtype=int)])
               for r in rows_of]
        if any(len(ii) == 0 or len(np.unique(d["y"][ii])) < 2 for d, ii in zip(draws, idx)):
            redrawn += 1
            continue
        out.append(idx)
    return out, redrawn


def _draw_diffs(draws, idx_per_draw, contrasts):
    """Per contrast, the list over draws of the AUROC difference a minus b on the given row indices."""
    out = {c: [] for c in contrasts}
    for d, ii in zip(draws, idx_per_draw):
        y = d["y"][ii]
        auc = {n: roc_auc_score(y, v[ii]) for n, v in d["s"].items()}
        for c, (a, b) in contrasts.items():
            out[c].append(auc[a] - auc[b])
    return out


def _mean_diff(draws, idx_per_draw, contrasts):
    """Mean over draws of the AUROC difference a minus b of each contrast, on the given row indices."""
    return {c: float(np.mean(v)) for c, v in _draw_diffs(draws, idx_per_draw, contrasts).items()}


def boot_p(v):
    """Two-sided bootstrap p-value of a statistic's resample values v against zero, and
    whether it is at the floor: min(1, 2 * min(share <= 0, share >= 0)); when no resample
    lies on one side of zero, (2 / len(v), True), read as p < 2 / len(v)."""
    v = np.asarray(v, dtype=float)
    side = min(float(np.mean(v <= 0)), float(np.mean(v >= 0)))
    if side == 0.0:
        return 2.0 / len(v), True
    return min(1.0, 2.0 * side), False


def pooled(z, contrasts, label_col, rng, n_draws=N_SEEDS, n_boot=N_BOOT):
    """Rows of point estimate, pooled CI, fraction positive and p_boot (with
    p_boot_at_floor) for every contrast and cohort."""
    names = sorted({n for pair in contrasts.values() for n in pair})
    rows = []
    for key, tag in COHORTS:
        draws = _draws(z, key, names, n_draws)
        patients = np.unique(np.concatenate([d["g"] for d in draws]))
        full = [np.arange(len(d["y"])) for d in draws]
        point = _mean_diff(draws, full, contrasts)
        resamples, redrawn = patient_resamples(draws, rng, n_boot)
        boot = {c: [] for c in contrasts}
        for idx in resamples:
            res = _mean_diff(draws, idx, contrasts)
            for c in contrasts:
                boot[c].append(res[c])
        print(f"\n=== {tag}: ten-draw mean AUROC difference, pooled patient bootstrap ({len(patients)} patients) ===")
        print(f"  {n_boot} resamples, {redrawn} resamples with a single-class draw redrawn")
        for c, (a, b) in contrasts.items():
            v = np.array(boot[c]); lo, hi = np.percentile(v, [2.5, 97.5])
            pb, at_floor = boot_p(v)
            print(f"  {a} - {b:16s} {point[c]:+.3f} [{lo:+.3f}, {hi:+.3f}]  P(>0)={np.mean(v > 0):.2f}"
                  f"  p_boot={'<' if at_floor else ''}{pb:.4f}")
            rows.append({"cohort": tag, label_col: c, "mean_delta": round(point[c], 3),
                         "ci_lo": round(float(lo), 3), "ci_hi": round(float(hi), 3),
                         "frac_positive": round(float(np.mean(v > 0)), 3),
                         "p_boot": round(pb, 4), "p_boot_at_floor": at_floor})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    add_checkpoint_argument(ap)
    checkpoint = ap.parse_args(argv).checkpoint
    if checkpoint == DEFAULT_CHECKPOINT:
        jobs = ((f"benchmark_draws_r{NEG_RATIO}_scores.npz", METHOD_CONTRASTS, "baseline", "pooled_paired.csv"),
                ("matched_ablation_scores.npz", ALIGNMENT_CONTRASTS, "model", "pooled_paired_alignment.csv"))
    else:
        jobs = ((checkpoint_file(f"benchmark_draws_r{NEG_RATIO}_scores.npz", checkpoint), CHECKPOINT_CONTRASTS,
                 "baseline", checkpoint_file("pooled_paired.csv", checkpoint)),)
    for src, contrasts, label_col, dst in jobs:
        rows = pooled(np.load(config.RESULTS_DIR / src), contrasts, label_col, np.random.default_rng(SEED))
        out = config.RESULTS_DIR / dst
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
