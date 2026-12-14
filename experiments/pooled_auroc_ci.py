"""Pooled patient-bootstrap 95% CI of each method's own ten-draw mean AUROC.

For each method and cohort, the statistic is the mean over the ten matched control
draws of the AUROC on that draw's out-of-fold scores (the protocol P1 mean AUROC).
Its 95% CI comes from the patient resamples of experiments.pooled_paired
(patient_resamples): one resample of patients per bootstrap replicate, drawn with
replacement from the union of the patients of all ten draws and applied to every
draw, records kept with their multiplicity; a resample that leaves any draw with no
records or records of a single class is redrawn and counted, so every interval rests
on exactly N_BOOT valid resamples. The statistic of a resample is the mean over the
draws of the AUROC on that draw's resampled records; the CI is the 2.5 and 97.5
percentile of the N_BOOT values. The point estimate is the mean AUROC on the full
out-of-fold scores. The generator is seeded with SEED, freshly for each score
archive with the cohorts in the order of COHORTS, as pooled_paired does, so the
resamples of an archive are the ones of its paired differences in pooled_paired.

The scores are read as saved: every out-of-fold score in the archives was rescaled per
outer fold by core.evaluate.fold_rescale before pooling (benchmark_draws.py,
matched_ablation.py).

Rows, one per cohort and method:
  - every method of results/benchmark_draws_r3_scores.npz (benchmark_draws.py): bttr,
    cp, clinical, cnn, linear, and the HuBERT-ECG small probes hubert (C = 0.1) and
    hubert_tuned;
  - the two probes hubert and hubert_tuned of each other HuBERT-ECG checkpoint of
    hubert_probe.CHECKPOINT_REVISIONS (base, large), from
    results/benchmark_draws_r3_scores_<name>.npz (benchmark_draws.py --checkpoint);
    the bttr scores in those archives are the ones of the small archive and are not
    repeated;
  - the arms of the alignment ablation, bttr_aligned, bttr_unaligned, cnn_aligned and
    cnn_unaligned, from results/matched_ablation_scores.npz (matched_ablation.py).
Columns: cohort, method, checkpoint (the HuBERT-ECG checkpoint name of a probe row,
"none" for every other method), mean_auroc, ci_lo, ci_hi, excludes_chance (ci_lo > 0.5
or ci_hi < 0.5), n_resamples, n_redrawn.

Usage: python -m experiments.pooled_auroc_ci [--out PATH]
Writes results/pooled_auroc_ci.csv (or PATH); run by run_all.sh after pooled_paired,
the checkpoint steps and matched_ablation. The CSV starts with the comment line
"# written by: <command>" (COMMAND, plus the --out argument when given); read it with
pandas.read_csv(path, comment="#").
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from core import config
from experiments.harden_afsr import N_SEEDS, NEG_RATIO
from experiments.hubert_probe import CHECKPOINT_REVISIONS, DEFAULT_CHECKPOINT, checkpoint_file, checkpoint_name
from experiments.pooled_paired import COHORTS, N_BOOT, SEED, _draws, patient_resamples

OUT_NAME = "pooled_auroc_ci.csv"
COMMAND = "python -m experiments.pooled_auroc_ci"
BENCHMARK_METHODS = ("bttr", "cp", "clinical", "cnn", "linear", "hubert", "hubert_tuned")
PROBE_METHODS = ("hubert", "hubert_tuned")
ALIGNMENT_METHODS = ("bttr_aligned", "bttr_unaligned", "cnn_aligned", "cnn_unaligned")


def _mean_auc(draws, idx_per_draw, methods):
    """Mean over draws of each method's AUROC on the given row indices of each draw."""
    out = {m: [] for m in methods}
    for d, ii in zip(draws, idx_per_draw):
        y = d["y"][ii]
        for m in methods:
            out[m].append(roc_auc_score(y, d["s"][m][ii]))
    return {m: float(np.mean(v)) for m, v in out.items()}


def pooled_auc(draws, methods, rng, n_boot=N_BOOT):
    """Point estimate and pooled patient-bootstrap CI of each method's mean AUROC over
    the given draws. Returns ({method: (mean_auroc, ci_lo, ci_hi)}, n_redrawn), unrounded."""
    full = [np.arange(len(d["y"])) for d in draws]
    point = _mean_auc(draws, full, methods)
    resamples, redrawn = patient_resamples(draws, rng, n_boot)
    boot = {m: [] for m in methods}
    for idx in resamples:
        res = _mean_auc(draws, idx, methods)
        for m in methods:
            boot[m].append(res[m])
    out = {}
    for m in methods:
        lo, hi = np.percentile(np.array(boot[m]), [2.5, 97.5])
        out[m] = (point[m], float(lo), float(hi))
    return out, redrawn


def archive_rows(z, methods, checkpoint_of, rng, n_draws=N_SEEDS, n_boot=N_BOOT):
    """CSV rows of one score archive, the cohorts in the order of COHORTS sharing rng.
    checkpoint_of maps a method to its checkpoint column value."""
    rows = []
    for key, tag in COHORTS:
        draws = _draws(z, key, methods, n_draws)
        res, redrawn = pooled_auc(draws, methods, rng, n_boot)
        n_pat = len(np.unique(np.concatenate([d["g"] for d in draws])))
        print(f"\n=== {tag}: ten-draw mean AUROC, pooled patient bootstrap ({n_pat} patients) ===")
        print(f"  {n_boot} resamples, {redrawn} resamples with a single-class draw redrawn")
        for m in methods:
            mean, lo, hi = res[m]
            excl = bool(lo > 0.5 or hi < 0.5)
            print(f"  {m:16s} {checkpoint_of(m):18s} {mean:.3f} [{lo:.3f}, {hi:.3f}]  excludes 0.5: {excl}")
            rows.append({"cohort": tag, "method": m, "checkpoint": checkpoint_of(m),
                         "mean_auroc": round(mean, 3), "ci_lo": round(lo, 3), "ci_hi": round(hi, 3),
                         "excludes_chance": excl, "n_resamples": n_boot, "n_redrawn": redrawn})
    return rows


def _probe_checkpoint(name):
    """checkpoint column for a method of an archive scored with HuBERT-ECG checkpoint `name`."""
    return lambda m: name if m in PROBE_METHODS else "none"


def jobs():
    """(archive file name, methods, checkpoint column function) for every archive read."""
    bench = f"benchmark_draws_r{NEG_RATIO}_scores.npz"
    out = [(bench, BENCHMARK_METHODS, _probe_checkpoint(checkpoint_name(DEFAULT_CHECKPOINT)))]
    for ckpt in CHECKPOINT_REVISIONS:
        if ckpt != DEFAULT_CHECKPOINT:
            out.append((checkpoint_file(bench, ckpt), PROBE_METHODS, _probe_checkpoint(checkpoint_name(ckpt))))
    out.append(("matched_ablation_scores.npz", ALIGNMENT_METHODS, lambda m: "none"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None,
                    help=f"output CSV (default: results/{OUT_NAME})")
    args = ap.parse_args(argv)
    out = args.out if args.out is not None else config.RESULTS_DIR / OUT_NAME
    todo = jobs()
    missing = [src for src, _, _ in todo if not (config.RESULTS_DIR / src).exists()]
    if missing:
        raise FileNotFoundError(
            "pooled_auroc_ci: missing score archive(s) in " + str(config.RESULTS_DIR) + ": " + ", ".join(missing)
            + "; they are written by experiments.benchmark_draws (with and without --checkpoint) and "
            "experiments.matched_ablation, which run_all.sh runs before this step")
    rows = []
    for src, methods, ckpt_of in todo:
        print(f"\n##### {src}")
        rows += archive_rows(np.load(config.RESULTS_DIR / src), methods, ckpt_of, np.random.default_rng(SEED),
                             n_boot=N_BOOT)
    command = COMMAND if args.out is None else f"{COMMAND} --out {args.out}"
    with open(out, "w") as f:
        f.write(f"# written by: {command}\n")
        pd.DataFrame(rows).to_csv(f, index=False)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
