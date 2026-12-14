"""The prior-AF restriction against random removals of the same number of positive patients.

confounders.py restricts each AF-in-SR cohort to the positives without earlier AF
(confounders.restrict_prior_af, the records of confounders.prior_af_ids). This script asks
whether the change of the ten-draw mean AUROC under that restriction is what removing the
same number of positive patients costs when they are chosen at random.

The random removals. Per cohort, k is the number of patients of the prior-AF records and r
the number of those records. A random removal is a set of k patients drawn among the
positive patients with no prior-AF record, all of whose positive records are removed. Its
record total is fixed to r* = the total nearest r that some set of k of those patients
reaches (the smaller total on a tie): the sets of k patients with total r* are drawn
uniformly, by drawing k patients without replacement uniformly and keeping the draw only
when its record total is r* (rejection sampling). The removals are drawn independently, so
one set can occur more than once. The generator is seeded with SEED per cohort.

Analysis "scores_fixed". The out-of-fold scores of the main run
(results/benchmark_draws_r3_scores.npz, no refit) with the removed positive records
dropped from every draw, the controls and every other score unchanged; the statistic is the
mean over the ten draws of the AUROC on the remaining records (roc_auc_score, computed
exactly through each positive's Mann-Whitney count against the draw's controls). For BTTR,
the ridge logistic ("linear") and CP: the value with the prior-AF records dropped, against
N_FIXED random removals. This answers whether, with each model and its scores held as they
are, the prior-AF patients are positives the model ranks higher than a random set of
positive patients of the same size. It does not say what a model trained without them would
do.

Analysis "refit". The restriction as confounders.benchmark_restriction runs it: the
positives without the removed patients, the controls re-matched for each of the ten draws by
match_controls, BTTR refit through benchmark_draws.run_draws (same draw seeds, fold seed =
draw seed, per-fold rescaling), the statistic the ten-draw mean AUROC (the point estimate of
pooled_auroc_ci.pooled_auc). The prior-AF value is BTTR's auroc_mean of the prior_af_excluded
rows of results/confounders_benchmark.csv; the script also refits the prior-AF removal
itself and stops when that value differs from the CSV's at its three decimals. The random
removals of the refit are the first n_refit removals of the scores_fixed analysis, so the
two analyses can be read on the same sets. This answers whether the refit value of the
prior-AF restriction lies inside the spread of refits after random removals of the same
size; with n_refit removals the percentiles are coarse (with 30 removals the 2.5 and 97.5
percentiles rest on the one or two most extreme values).

Neither analysis is a test of a causal effect of earlier AF: the share of random removals at
or below the prior-AF value is the rank of one set among sets of the same size, and the
prior-AF patients differ from the others in more than their earlier AF.

Columns of results/prior_af_diagnosis.csv: cohort, analysis (scores_fixed, refit), method,
prior_af_value (the ten-draw mean AUROC with the prior-AF records removed), full_value (the
ten-draw mean AUROC of the full cohort: the main run's for scores_fixed, empty for refit),
n_random (random removals), p2_5, p50, p97_5 (percentiles of the random removals' values,
numpy linear interpolation), share_at_or_below (share of random removals whose value is at
or below the prior-AF value, with 1e-12 of tolerance for floating-point rounding),
n_patients_removed, n_records_removed (of the prior-AF removal), n_records_removed_random
(the record total r* of every random removal), n_patients_eligible (positive patients a
random removal draws from). The file starts with the comment line "# written by: <command>"
(read with pandas.read_csv(path, comment="#")).

Saving and resuming the refits. Each refit is written as it ends to the partial file
<out stem>_refits_<cohort key>.csv beside the output (columns cohort, removal_index,
patients, draws, auroc: removal_index -1 is the prior-AF removal and 0 .. n_refit-1 the
random removals; patients the removed patient ids and draws the draw seeds, each joined by
spaces, for row -1 the patients of the prior-AF records, whose prior-AF records alone are
removed; auroc the refit value at full precision). A run whose partial file exists reads it
and refits only the removals not in it. The random removals come from a generator with a
fixed seed, so a rerun draws the same list; a row whose index lies outside the run's
removals, whose patients differ from the removal of its index, whose draws differ from the
run's, or that repeats an index stops the run with an error. An unfinished last line (no
line end, a run killed while writing it) is dropped from the file before the run goes on.
Once the output is written, the run deletes its partial files, so a later run (run_all.sh
included) refits every removal again rather than reading values of an earlier run.

Usage: python -m experiments.prior_af_diagnosis [--n-fixed N] [--n-refit N] [--workers W]
       [--draws 0 1 ...] [--cohorts afib aflt] [--out PATH]
A run with other counts, draws or cohorts than the defaults needs --out. The refit
removals run in W worker processes (default: every core but one), each with one BLAS
thread; W = 0 runs them one after another in the main process.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from core import config
from experiments import confounders as cf
from experiments.harden_afsr import N_SEEDS, NEG_RATIO, _afsr_frames, load_db

COMMAND = "python -m experiments.prior_af_diagnosis"
OUT_NAME = "prior_af_diagnosis.csv"
SCORES_NAME = f"benchmark_draws_r{NEG_RATIO}_scores.npz"
FIXED_METHODS = ("bttr", "linear", "cp")
SEED = 0
N_FIXED = 10000
# One BTTR refit of one cohort (ten draws) takes about 25 s alone with one BLAS thread on an
# 11-core Mac; ten worker processes ran 20 refits in 91 s of wall time (about 4.5 s each), so
# 2 x 600 refits take about 90 min, inside a two-hour budget with room for a slower machine.
N_REFIT = 600
TIE_TOL = 1e-12
COHORT_KEYS = {key: (inc, tag) for inc, tag, key in cf.COHORTS}


# ------------------------------------------------------------------ removals
def cohort_frames(db, key):
    """(tag, pos, healthy, prior record ids, prior patient ids) of one cohort."""
    inc, tag = COHORT_KEYS[key]
    pos, healthy = _afsr_frames(db, inc)
    prior = cf.prior_af_ids(pos, db)
    prior_pat = set(pos.loc[pos.ecg_id.isin(prior), "patient_id"])
    return tag, pos, healthy, prior, prior_pat


def eligible_counts(pos, prior_pat):
    """Positive record count of each positive patient with no prior-AF record (a Series
    indexed by patient_id, sorted)."""
    return pos[~pos.patient_id.isin(prior_pat)].groupby("patient_id").size().sort_index()


def nearest_total(counts, k, target):
    """The record total nearest target that some set of k patients reaches (the smaller one
    on a tie). counts: record counts of the eligible patients."""
    reach = {(0, 0)}
    for c in counts:
        reach |= {(n + 1, t + int(c)) for n, t in reach if n < k}
    totals = sorted(t for n, t in reach if n == k)
    if not totals:
        raise ValueError(f"no set of {k} patients among {len(counts)}")
    return min(totals, key=lambda t: (abs(t - target), t))


def random_removals(counts, k, total, n, rng):
    """n sets of k patients (tuples of patient ids, sorted) drawn uniformly among the sets of
    k eligible patients whose record total is `total` (rejection sampling)."""
    ids = counts.index.to_numpy(); c = counts.to_numpy()
    out = []
    while len(out) < n:
        pick = rng.choice(len(ids), k, replace=False)
        if int(c[pick].sum()) == total:
            out.append(tuple(sorted(ids[pick].tolist())))
    return out


# ------------------------------------------------------------------ scores held fixed
def fixed_counts(z, key, pos, methods, n_draws=N_SEEDS):
    """Per method, the (n_draws, n_pos) Mann-Whitney counts of each positive record against
    the draw's controls (controls below it plus half the ties), and the number of controls
    per draw. The positive rows of every draw are the first len(pos) rows, in pos's order
    (harden_afsr._build_recs); their patient ids are checked against pos."""
    pat = pos.patient_id.astype(str).to_numpy()
    npos = len(pos)
    u = {m: np.zeros((n_draws, npos)) for m in methods}
    nneg = []
    for d in range(n_draws):
        y = z[f"{key}|{d}|y"]; g = z[f"{key}|{d}|patient"]
        if not (np.all(y[:npos] == 1) and np.all(y[npos:] == 0) and np.array_equal(g[:npos], pat)):
            raise RuntimeError(f"{key} draw {d}: the positive rows are not the cohort's positives in order")
        nneg.append(int((y == 0).sum()))
        for m in methods:
            s = z[f"{key}|{d}|{m}"]
            sp, sn = s[:npos], s[npos:]
            u[m][d] = (sn[None, :] < sp[:, None]).sum(1) + 0.5 * (sn[None, :] == sp[:, None]).sum(1)
    return u, np.array(nneg, dtype=float)


def fixed_values(u, nneg, masks):
    """Ten-draw mean AUROC with the positive records of each mask row removed.
    masks: (n_removals, n_pos) boolean. Returns (n_removals,)."""
    masks = np.atleast_2d(masks).astype(float)
    kept = u.shape[1] - masks.sum(1)                       # positives left, per removal
    num = u.sum(1)[None, :] - masks @ u.T                  # (n_removals, n_draws)
    return (num / (kept[:, None] * nneg[None, :])).mean(1)


def removal_mask(pos, ecg_ids=None, patients=None):
    """Boolean mask over pos's rows of the records removed: the given ecg_ids, or every
    record of the given patients."""
    if ecg_ids is not None:
        return pos.ecg_id.isin(ecg_ids).to_numpy()
    return pos.patient_id.isin(patients).to_numpy()


# ------------------------------------------------------------------ refit
_WORKER = {}


def _init_worker(keys):
    db = load_db()
    _WORKER.update({key: cohort_frames(db, key) for key in keys})


@contextlib.contextmanager
def _quiet():
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def refit_value(tag, key, pos, healthy, draws):
    """BTTR's ten-draw mean AUROC on the cohort with positives pos, the controls re-matched
    per draw and BTTR refit through benchmark_draws.run_draws (the point estimate of
    pooled_auroc_ci.pooled_auc)."""
    from experiments.benchmark_draws import run_draws
    with _quiet():
        _, z, _ = run_draws([(tag, key, pos, healthy)], ("bttr",), list(draws))
    return float(np.mean([roc_auc_score(z[f"{key}|{s}|y"], z[f"{key}|{s}|bttr"]) for s in draws]))


def _refit_job(args):
    i, key, patients, draws = args
    tag, pos, healthy, _, _ = _WORKER[key]
    t0 = time.time()
    v = refit_value(tag, key, pos[~pos.patient_id.isin(patients)], healthy, draws)
    return i, v, time.time() - t0


PARTIAL_FIELDS = ("cohort", "removal_index", "patients", "draws", "auroc")


def partial_path(out, key):
    """The partial file of the refits of one cohort, beside the output."""
    return out.with_name(f"{out.stem}_refits_{key}.csv")


def _join(values):
    return " ".join(str(v) for v in values)


def read_partial(path, key, removals, draws):
    """The refit values already saved in a cohort's partial file, {removal_index: auroc}.
    removals: {removal_index: patient ids} of this run (index -1 the prior-AF removal).
    An unfinished last line is dropped from the file; a row that does not match this run
    raises RuntimeError."""
    if not path.exists():
        return {}
    text = path.read_text()
    if text and not text.endswith("\n"):
        keep = text[:text.rfind("\n") + 1]
        print(f"  {path}: dropped the unfinished last line {text[len(keep):]!r}", flush=True)
        path.write_text(keep)
        text = keep
    rows = list(csv.DictReader(io.StringIO(text)))
    done = {}
    for row in rows:
        i = int(row["removal_index"])
        if row["cohort"] != key:
            raise RuntimeError(f"{path}: a row of cohort {row['cohort']!r} in the file of {key!r}")
        if i not in removals:
            raise RuntimeError(f"{path}: removal {i} is not among the {len(removals)} removals of this run")
        if row["patients"] != _join(removals[i]):
            raise RuntimeError(f"{path}: removal {i} removed patients {row['patients']}, this run's removal {i} "
                               f"is {_join(removals[i])}; the partial file is from another run")
        if row["draws"] != _join(draws):
            raise RuntimeError(f"{path}: removal {i} was refit on draws {row['draws']}, this run uses "
                               f"{_join(draws)}")
        if i in done:
            raise RuntimeError(f"{path}: removal {i} appears twice")
        done[i] = float(row["auroc"])
    return done


def _save(path, key, i, patients, draws, value):
    """Append one finished refit to the partial file (the header first when the file is new)."""
    new = not path.exists() or path.stat().st_size == 0
    line = io.StringIO()
    w = csv.writer(line, lineterminator="\n")
    if new:
        w.writerow(PARTIAL_FIELDS)
    w.writerow((key, i, _join(patients), _join(draws), repr(float(value))))
    with open(path, "a") as f:
        f.write(line.getvalue())
        f.flush()
        os.fsync(f.fileno())


def refit_many(key, removals, draws, workers, path, prior_patients, frames=None):
    """Refit values of the random removals of one cohort (a list, removal i at position i),
    each saved to the partial file path as it ends; the removals already in that file are
    read from it and not refit (prior_patients: the patients of the prior-AF records, which
    the file's row -1 must carry). workers > 0: in worker processes; workers = 0: one after
    another in this process, on frames = (tag, pos, healthy)."""
    done = read_partial(path, key, {-1: prior_patients, **dict(enumerate(removals))}, draws)
    done.pop(-1, None)
    todo = [i for i in range(len(removals)) if i not in done]
    if done:
        print(f"  {key}: {len(done)}/{len(removals)} refits read from {path}, {len(todo)} to run", flush=True)
    n_done = len(done)

    def finished(i, v, sec):
        nonlocal n_done
        _save(path, key, i, removals[i], draws, v)
        done[i] = v
        n_done += 1
        if n_done % 10 == 0 or n_done == len(removals):
            print(f"  {key}: {n_done}/{len(removals)} refits done (last took {sec:.0f} s)", flush=True)

    if todo and workers == 0:
        tag, pos, healthy = frames
        for i in todo:
            t0 = time.time()
            v = refit_value(tag, key, pos[~pos.patient_id.isin(removals[i])], healthy, draws)
            finished(i, v, time.time() - t0)
    elif todo:
        with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=((key,),)) as ex:
            futures = [ex.submit(_refit_job, (i, key, removals[i], tuple(draws))) for i in todo]
            for fut in as_completed(futures):
                finished(*fut.result())
    return np.array([done[i] for i in range(len(removals))])


def prior_refit_csv(tag, path=None):
    """BTTR's auroc_mean of the prior_af_excluded row of results/confounders_benchmark.csv."""
    path = path or config.RESULTS_DIR / "confounders_benchmark.csv"
    b = pd.read_csv(path, comment="#")
    row = b[(b.restriction == "prior_af_excluded") & (b.cohort == tag) & (b.method == "bttr")]
    if len(row) != 1:
        raise RuntimeError(f"{path}: expected one prior_af_excluded BTTR row for {tag}, found {len(row)}")
    return float(row.auroc_mean.iloc[0])


# ------------------------------------------------------------------ rows
def summary_row(tag, analysis, method, prior_value, full_value, dist, n_pat, n_rec, n_rec_random, n_elig):
    p = np.percentile(dist, [2.5, 50, 97.5])
    return {"cohort": tag, "analysis": analysis, "method": method, "prior_af_value": round(prior_value, 4),
            "full_value": round(full_value, 4) if full_value is not None else np.nan, "n_random": len(dist),
            "p2_5": round(float(p[0]), 4), "p50": round(float(p[1]), 4), "p97_5": round(float(p[2]), 4),
            "share_at_or_below": round(float(np.mean(dist <= prior_value + TIE_TOL)), 4),
            "n_patients_removed": n_pat, "n_records_removed": n_rec,
            "n_records_removed_random": n_rec_random, "n_patients_eligible": n_elig}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-fixed", type=int, default=N_FIXED)
    ap.add_argument("--n-refit", type=int, default=N_REFIT)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--draws", type=int, nargs="+", default=list(range(N_SEEDS)))
    ap.add_argument("--cohorts", nargs="+", default=list(COHORT_KEYS), choices=list(COHORT_KEYS))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    partial = (args.n_fixed != N_FIXED or args.n_refit != N_REFIT or args.draws != list(range(N_SEEDS))
               or args.cohorts != list(COHORT_KEYS))
    if partial and args.out is None:
        ap.error("a run with other counts, draws or cohorts than the defaults needs --out")
    if args.n_refit > args.n_fixed:
        ap.error("--n-refit cannot exceed --n-fixed: the refit removals are the first of the scores_fixed ones")
    if args.workers < 0:
        ap.error("--workers must be 0 (in this process) or more")
    out = args.out or config.RESULTS_DIR / OUT_NAME
    out.parent.mkdir(parents=True, exist_ok=True)
    command = COMMAND + ("" if not partial else " " + " ".join(argv if argv is not None else sys.argv[1:]))
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = "1"                              # inherited by the refit workers

    scores_path = config.RESULTS_DIR / SCORES_NAME
    if not scores_path.exists():
        raise FileNotFoundError(f"{scores_path} is missing; experiments.benchmark_draws writes it "
                                "(run_all.sh runs it before this step)")
    z = np.load(scores_path)
    db = load_db()
    rows = []
    for key in args.cohorts:
        tag, pos, healthy, prior, prior_pat = cohort_frames(db, key)
        counts = eligible_counts(pos, prior_pat)
        k, r = len(prior_pat), len(prior)
        total = nearest_total(counts.to_numpy(), k, r)
        rng = np.random.default_rng(SEED)
        removals = random_removals(counts, k, total, args.n_fixed, rng)
        print(f"\n=== {tag}: prior-AF removal {k} patients / {r} records; random removals of {k} of "
              f"{len(counts)} eligible patients with {total} records ===", flush=True)
        common = dict(n_pat=k, n_rec=r, n_rec_random=total, n_elig=len(counts))

        # scores held fixed (the main run's draws; --draws applies to the refit only)
        u, nneg = fixed_counts(z, key, pos, FIXED_METHODS)
        prior_mask = removal_mask(pos, ecg_ids=prior)
        rand_masks = np.array([removal_mask(pos, patients=s) for s in removals])
        for m in FIXED_METHODS:
            full = float(fixed_values(u[m], nneg, np.zeros(len(pos), bool))[0])
            pv = float(fixed_values(u[m], nneg, prior_mask)[0])
            dist = fixed_values(u[m], nneg, rand_masks)
            row = summary_row(tag, "scores_fixed", m, pv, full, dist, **common)
            rows.append(row)
            print(f"  scores_fixed {m:7s} full {full:.4f}  prior-AF {pv:.4f}  random p2.5/p50/p97.5 "
                  f"{row['p2_5']:.4f}/{row['p50']:.4f}/{row['p97_5']:.4f}  share at or below "
                  f"{row['share_at_or_below']:.4f}", flush=True)

        # refit
        if args.n_refit > 0:
            draws = list(args.draws)
            path = partial_path(out, key)
            prior_patients = tuple(sorted(prior_pat))
            saved = read_partial(path, key, {-1: prior_patients, **dict(enumerate(removals[:args.n_refit]))},
                                 draws)
            if -1 in saved:
                own = saved[-1]
                print(f"  refit of the prior-AF removal: {own:.4f} (read from {path})", flush=True)
            else:
                t0 = time.time()
                own = refit_value(tag, key, pos[~pos.ecg_id.isin(prior)], healthy, draws)
                _save(path, key, -1, prior_patients, draws, own)
                print(f"  refit of the prior-AF removal: {own:.4f} ({time.time() - t0:.0f} s)", flush=True)
            if draws == list(range(N_SEEDS)):
                csv_value = prior_refit_csv(tag)
                if round(own, 3) != round(csv_value, 3):
                    raise RuntimeError(f"{tag}: refit of the prior-AF removal {own:.4f} differs from "
                                       f"confounders_benchmark.csv {csv_value:.3f}")
                prior_value = csv_value
            else:
                prior_value = own
            t0 = time.time()
            dist = refit_many(key, removals[:args.n_refit], draws, args.workers, path, prior_patients,
                              frames=(tag, pos, healthy))
            print(f"  {args.n_refit} refits in {time.time() - t0:.0f} s wall", flush=True)
            row = summary_row(tag, "refit", "bttr", prior_value, None, dist, **common)
            rows.append(row)
            print(f"  refit bttr prior-AF {prior_value:.4f}  random p2.5/p50/p97.5 {row['p2_5']:.4f}/"
                  f"{row['p50']:.4f}/{row['p97_5']:.4f}  share at or below {row['share_at_or_below']:.4f}",
                  flush=True)

    with open(out, "w") as f:
        f.write(f"# written by: {command}\n")
        pd.DataFrame(rows).to_csv(f, index=False)
    print(f"\nWrote {out}")
    if args.n_refit > 0:
        for key in args.cohorts:
            partial_path(out, key).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
