"""Coverage under the null of the two pooled patient-bootstrap 95% CIs the paper reports, at
the real cohorts:
  - the CI of a method's ten-draw mean AUROC (pooled_auroc_ci.pooled_auc), and
  - the paired CI of the ten-draw mean AUROC difference of two methods (pooled_paired.pooled,
    the claims of BTTR against each baseline).
Both use the resamples of pooled_paired.patient_resamples: one resample of patients applied
to every draw, records kept with multiplicity, single-class resamples redrawn; percentiles
2.5 and 97.5 of the N_BOOT resample means.

Each null replicate keeps the ten real draws of a cohort as they are in
results/benchmark_draws_r3_scores.npz (written by benchmark_draws.py): their labels and
patient ids, so the positive patients and their records (AFIB 37 patients with 42 records,
AFIB+AFLT 44 with 50), the controls of each draw and how often a control patient recurs across
draws are the real ones. Only the scores are synthetic, independent of the labels, for two
methods a and b. A record (patient, k-th record of that patient) has a fixed component per
method and each draw adds its own, score = sqrt(rho) * fixed + sqrt(1 - rho) * per-draw, so a
record's score correlates rho across draws; a and b correlate kappa within a draw (both
components share it). rho and kappa are read from the archive per cohort: rho is the mean over
draw pairs of the correlation of BTTR's scores of the positive records (the records in every
draw), kappa the mean over draws and over the six baselines of the correlation of BTTR's
scores with the baseline's. The true AUROC of each method is 0.5 and the true difference 0;
an AUROC interval misses when ci_lo > 0.5 or ci_hi < 0.5, a difference interval when ci_lo > 0
or ci_hi < 0. Both intervals of a replicate rest on the same resamples.

Each replicate r of cohort c draws its scores with np.random.default_rng([FIXTURE_SEED, c, r])
and resamples with np.random.default_rng([pooled_paired.SEED, c, r]), so the result does not
depend on --jobs.

results/pooled_ci_coverage.csv, one row per cohort, columns: cohort, n_pos_patients,
n_pos_records, n_patients (positive and control patients over the ten draws), n_draws, rho,
kappa, n_replicates, n_boot, then for the AUROC interval auc_n_miss, auc_n_miss_below
(ci_hi < 0.5), auc_n_miss_above (ci_lo > 0.5), auc_miss_share, auc_miss_ci_lo, auc_miss_ci_hi,
and for the difference interval the same six with the prefix diff_ (below: ci_hi < 0, above:
ci_lo > 0); each *_miss_ci_* is the exact binomial 95% interval of the miss share;
nominal_miss (0.05). The CSV starts with the comment line "# written by: <command>"; read it
with pandas.read_csv(path, comment="#").

Usage: python -m experiments.pooled_ci_coverage [--replicates 200] [--n-boot 2000]
       [--jobs -1] [--out PATH]
"""
from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import binomtest

from core import config
from experiments import pooled_paired
from experiments.harden_afsr import N_SEEDS, NEG_RATIO
from experiments.pooled_auroc_ci import _mean_auc

OUT_NAME = "pooled_ci_coverage.csv"
COMMAND = "python -m experiments.pooled_ci_coverage"
SOURCE = f"benchmark_draws_r{NEG_RATIO}_scores.npz"
BASELINES = tuple(b for _, b in pooled_paired.METHOD_CONTRASTS.values())
FIXTURE_SEED = 1
N_REPLICATES = 200
NOMINAL_MISS = 0.05


def record_keys(g):
    """(patient, k) for every row: the k-th record of that patient in the draw's row order."""
    seen, keys = {}, []
    for p in g:
        k = seen.get(p, 0); seen[p] = k + 1
        keys.append((p, k))
    return keys


def real_draws(z, key, n_draws=N_SEEDS):
    """The labels and patient ids of the cohort's draws, in the form of pooled_paired._draws
    with no scores."""
    return [{"y": z[f"{key}|{s}|y"], "g": z[f"{key}|{s}|patient"], "s": {}} for s in range(n_draws)]


def fixture_parameters(z, key, n_draws=N_SEEDS):
    """(rho, kappa) of a cohort, read from the archive (see the module docstring)."""
    per_draw = []
    for s in range(n_draws):
        y, g = z[f"{key}|{s}|y"], z[f"{key}|{s}|patient"]
        keys = record_keys(g)
        per_draw.append({keys[i]: z[f"{key}|{s}|bttr"][i] for i in np.where(y == 1)[0]})
    common = sorted(set.intersection(*(set(d) for d in per_draw)))
    if not common:
        raise ValueError(f"{key}: no positive record is in every draw")
    rho = float(np.mean([np.corrcoef([a[k] for k in common], [b[k] for k in common])[0, 1]
                         for a, b in combinations(per_draw, 2)]))
    kappa = float(np.mean([np.corrcoef(z[f"{key}|{s}|bttr"], z[f"{key}|{s}|{m}"])[0, 1]
                           for s in range(n_draws) for m in BASELINES]))
    return rho, kappa


def null_scores(draws, rng, rho, kappa):
    """The draws with synthetic null scores "a" and "b" (see the module docstring)."""
    fixed, out = {}, []
    ck = np.sqrt(1 - kappa ** 2)
    for d in draws:
        keys = record_keys(d["g"])
        a, b = np.empty(len(keys)), np.empty(len(keys))
        for i, k in enumerate(keys):
            if k not in fixed:
                u = rng.normal(size=2)
                fixed[k] = (u[0], kappa * u[0] + ck * u[1])
            e = rng.normal(size=2)
            e = (e[0], kappa * e[0] + ck * e[1])
            a[i] = np.sqrt(rho) * fixed[k][0] + np.sqrt(1 - rho) * e[0]
            b[i] = np.sqrt(rho) * fixed[k][1] + np.sqrt(1 - rho) * e[1]
        out.append({"y": d["y"], "g": d["g"], "s": {"a": a, "b": b}})
    return out


def intervals(draws, rng, n_boot):
    """Pooled 95% CI of the ten-draw mean AUROC of "a" and of the mean difference a minus b,
    on one set of patient resamples (the percentiles pooled_auroc_ci.pooled_auc and
    pooled_paired.pooled take). Returns ((lo, hi) of a, (lo, hi) of the difference)."""
    resamples, _ = pooled_paired.patient_resamples(draws, rng, n_boot)
    means = np.array([[m["a"], m["b"]] for m in (_mean_auc(draws, idx, ("a", "b")) for idx in resamples)])
    auc = np.percentile(means[:, 0], [2.5, 97.5])
    diff = np.percentile(means[:, 0] - means[:, 1], [2.5, 97.5])
    return (float(auc[0]), float(auc[1])), (float(diff[0]), float(diff[1]))


def replicate(draws, cohort_index, r, n_boot, rho, kappa):
    """((below, above) of the AUROC interval, (below, above) of the difference interval)."""
    d = null_scores(draws, np.random.default_rng([FIXTURE_SEED, cohort_index, r]), rho, kappa)
    (alo, ahi), (dlo, dhi) = intervals(d, np.random.default_rng([pooled_paired.SEED, cohort_index, r]), n_boot)
    return (ahi < 0.5, alo > 0.5), (dhi < 0.0, dlo > 0.0)


def _miss_columns(prefix, flags, replicates):
    below = int(sum(b for b, _ in flags)); above = int(sum(a for _, a in flags)); miss = below + above
    ci = binomtest(miss, replicates).proportion_ci(confidence_level=0.95, method="exact")
    return {f"{prefix}_n_miss": miss, f"{prefix}_n_miss_below": below, f"{prefix}_n_miss_above": above,
            f"{prefix}_miss_share": round(miss / replicates, 4), f"{prefix}_miss_ci_lo": round(float(ci.low), 4),
            f"{prefix}_miss_ci_hi": round(float(ci.high), 4)}


def coverage_rows(z, replicates=N_REPLICATES, n_boot=pooled_paired.N_BOOT, jobs=-1):
    rows = []
    for c, (key, tag) in enumerate(pooled_paired.COHORTS):
        draws = real_draws(z, key)
        rho, kappa = fixture_parameters(z, key)
        out = Parallel(n_jobs=jobs)(delayed(replicate)(draws, c, r, n_boot, rho, kappa) for r in range(replicates))
        pos = {(p, k) for d in draws for (p, k), yy in zip(record_keys(d["g"]), d["y"]) if yy == 1}
        row = {"cohort": tag, "n_pos_patients": len({p for p, _ in pos}), "n_pos_records": len(pos),
               "n_patients": len(np.unique(np.concatenate([d["g"] for d in draws]))), "n_draws": len(draws),
               "rho": round(rho, 3), "kappa": round(kappa, 3), "n_replicates": replicates, "n_boot": n_boot}
        row.update(_miss_columns("auc", [o[0] for o in out], replicates))
        row.update(_miss_columns("diff", [o[1] for o in out], replicates))
        row["nominal_miss"] = NOMINAL_MISS
        print(f"{tag}: the real draws ({row['n_pos_patients']} positive patients, {row['n_pos_records']} records; "
              f"{row['n_patients']} patients over {row['n_draws']} draws), rho {row['rho']}, kappa {row['kappa']}, "
              f"{replicates} null replicates x {n_boot} resamples", flush=True)
        for prefix, what in (("auc", "mean AUROC CI misses 0.5"), ("diff", "paired difference CI misses 0")):
            print(f"  {what}: {row[prefix + '_n_miss']} ({row[prefix + '_n_miss_below']} below, "
                  f"{row[prefix + '_n_miss_above']} above), share {row[prefix + '_miss_share']:.3f} "
                  f"[{row[prefix + '_miss_ci_lo']:.3f}, {row[prefix + '_miss_ci_hi']:.3f}] (nominal {NOMINAL_MISS})",
                  flush=True)
        rows.append(row)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicates", type=int, default=N_REPLICATES, help="null replicates per cohort")
    ap.add_argument("--n-boot", type=int, default=pooled_paired.N_BOOT, help="bootstrap resamples per interval")
    ap.add_argument("--jobs", type=int, default=-1, help="parallel processes (joblib; -1 = every core)")
    ap.add_argument("--out", type=Path, default=None, help=f"output CSV (default: results/{OUT_NAME})")
    args = ap.parse_args(argv)
    src = config.RESULTS_DIR / SOURCE
    if not src.exists():
        raise FileNotFoundError(f"pooled_ci_coverage: {src} is missing; it is written by experiments.benchmark_draws, "
                                "which run_all.sh runs before this step")
    out = args.out if args.out is not None else config.RESULTS_DIR / OUT_NAME
    given = [a for a in (argv if argv is not None else sys.argv[1:]) if a]
    command = COMMAND + ("" if not given else " " + " ".join(given))
    rows = coverage_rows(np.load(src), args.replicates, args.n_boot, args.jobs)
    with open(out, "w") as f:
        f.write(f"# written by: {command}\n")
        pd.DataFrame(rows).to_csv(f, index=False)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
