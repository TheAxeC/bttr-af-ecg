"""Supporting analyses for the AF-in-SR benchmark.

(1) Uncertainty: patient-level bootstrap 95% CIs (resampling patients, not folds) for
    AUROC, plus AUPRC, and the paired BTTR-clinical delta with its CI and the fraction
    of resamples with delta > 0, on the same resamples.
(2) Symmetric tuning: every method gets inner-CV hyperparameter selection on the
    training rows only -- BTTR over K, clinical-LR over C, CP over rank -- so the
    comparison is not tuning-asymmetric.
(3) AFIB-only is now the PRIMARY cohort; AFIB+flutter is secondary.
(4) Block-map stability across 10 seeds:
    per-lead importance profiles correlated across seeds -> a stability score, so
    the interpretability claim is quantitative, not a single-figure narrative.
(5) Map stability of the ridge logistic baseline on the flattened median beat
    (core.baselines.linear_fit): on each of the same ten draws of the primary cohort
    the tuned model is fit on all records (C by the inner patient-grouped 5-fold CV on
    that draw, by the pooled inner AUROC), its coefficients reshaped to time by lead, the
    per-lead profile taken as the mean over time of |coefficient| normalised to sum 1,
    and the Pearson r of the profiles reported over the 45 draw pairs. Two scales:
      - row mapstab_pearson_r_linear: the coefficients on the unstandardised tensor
        (coef_map_raw). This is the profile like for like with BTTR's, whose block maps
        are weights on the tensor itself (BTTR is fit without input scaling);
      - row mapstab_pearson_r_linear_std: the coefficients on the standardised inputs
        (coef_map), the scale the model is fit on.
(6) The coefficient maps of that baseline on the seed-0 draw of each cohort, fit on all
    records of the draw, to results/linear_coef_map_afib.npz and
    results/linear_coef_map_aflt.npz: coef_raw (time x lead, on the unstandardised
    tensor, the map like for like with BTTR's), coef (time x lead, on the standardised
    inputs), t (seconds, pp.time_axis_seconds), leads, C, the pooled inner AUROC of each C
    of the grid, command.
(7) Map stability of BTTR against the ridge baseline, on the same ten draws of the primary
    cohort (rows of analyses.csv, value in the auroc column):
      - mapstab_pearson_r_linear_permuted: the label-permutation null of the ridge's map
        stability (coefficients on the tensor), built as BTTR's (mapstab_pearson_r_permuted):
        the labels of each draw shuffled by np.random.default_rng(1000 + seed), the same
        shuffle for both models; ci_lo, ci_hi = mean -/+ SD of the r over the draw pairs;
      - mapstab_delta_bttr_minus_linear: the mean r of BTTR minus that of the ridge
        (coefficients on the tensor) over the 45 draw pairs, the same pairs for both, with
        ci_lo, ci_hi its 95% interval by a bootstrap over the ten draws (stability_difference);
      - mapstab_delta_bttr_minus_linear_jackknife_t: the same difference with its leave-one-draw-out
        jackknife t(9) 95% interval (stability_difference_jackknife). Both intervals resample the
        control draws only: every draw holds the same positives, so they are conditional on them;
      - mapstab_above_null_bttr, mapstab_above_null_linear: the share of each model's 45
        draw-pair r above the 95th percentile of the 45 draw-pair r of its own null.

Out-of-fold scores, outer and inner, are pooled over the folds after
core.evaluate.fold_rescale: each fold's test decision scores are z-scored by the mean and
SD of the same model's scores on that fold's training rows.

Usage: python -m experiments.run_analyses
Writes results/analyses.csv and the two linear_coef_map_*.npz files.
Check run of the map-stability rows only, on fewer draws, to another file:
    python -m experiments.run_analyses --n-seeds 2 --out <file.csv>
"""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from core import baselines as bl
from core import config
from core import preprocess as pp
from core.bttr_model import BTTRClassifier
from core.evaluate import fold_rescale
from experiments.harden_afsr import _afsr_frames, _build_recs, load_db

config.TENSORISATION = "median_beat"
OUTER, INNER, SEED = 5, 3, 0
K_GRID = (6, 8, 12, 16)
C_GRID = (0.01, 0.1, 1.0, 10.0)
CP_GRID = (4, 8, 16)
N_BOOT = 2000
N_STAB_SEEDS = 10


# ---- inner-tuned out-of-fold scoring (aligned to recs order) ---------------- #
def _fit_score(method, hp, tensor, recs, tr, te, y):
    """Fit on rows tr, return the decision scores of rows te rescaled by fold_rescale with
    the same model's scores on rows tr. Serves the outer folds and the inner folds alike."""
    if method == "bttr":
        clf = BTTRClassifier(nfactor=hp).fit(tensor[tr], y[tr])
        return fold_rescale(clf.decision_function(tensor[tr]), clf.decision_function(tensor[te]))
    if method == "clinical":
        Xtr = np.nan_to_num(bl.clinical_features([recs[i] for i in tr]))
        Xte = np.nan_to_num(bl.clinical_features([recs[i] for i in te]))
        sc = StandardScaler().fit(Xtr)
        Ztr = sc.transform(Xtr)
        lr = LogisticRegression(max_iter=1000, C=hp, random_state=SEED).fit(Ztr, y[tr])
        return fold_rescale(lr.decision_function(Ztr), lr.decision_function(sc.transform(Xte)))
    if method == "cp":
        Xtr, Xte = bl.cp_train_test_features(tensor[tr], tensor[te], rank=hp, seed=SEED)
        sc = StandardScaler().fit(np.nan_to_num(Xtr))
        Ztr = sc.transform(np.nan_to_num(Xtr))
        lr = LogisticRegression(max_iter=1000, random_state=SEED).fit(Ztr, y[tr])
        return fold_rescale(lr.decision_function(Ztr), lr.decision_function(sc.transform(np.nan_to_num(Xte))))
    raise ValueError(method)


def _grid(method):
    return {"bttr": K_GRID, "clinical": C_GRID, "cp": CP_GRID}[method]


def oof_tuned(method, recs, tensor, y, groups):
    """Outer 5-fold with inner-CV hyperparameter selection; return score array aligned to recs."""
    outer = StratifiedGroupKFold(OUTER, shuffle=True, random_state=SEED)
    s = np.full(len(y), np.nan)
    for tr, te in outer.split(np.zeros(len(y)), y, groups):
        best_hp, best = _grid(method)[0], -1
        inner = StratifiedGroupKFold(INNER, shuffle=True, random_state=SEED)
        for hp in _grid(method):
            iy, isx = [], []
            for itr, ite in inner.split(np.zeros(len(tr)), y[tr], groups[tr]):
                isx.append(_fit_score(method, hp, tensor, recs, tr[itr], tr[ite], y))
                iy.append(y[tr][ite])
            iy, isx = np.concatenate(iy), np.concatenate(isx)
            auc = roc_auc_score(iy, isx) if len(np.unique(iy)) == 2 else 0.5
            if auc > best:
                best, best_hp = auc, hp
        s[te] = _fit_score(method, best_hp, tensor, recs, tr, te, y)
    return s


def patient_bootstrap(scores, y, groups, n=N_BOOT):
    """Patient bootstrap 95% CIs per method, plus the paired delta(bttr - clinical).

    Uses core.evaluate.patient_bootstrap_aucs with seed SEED: patients resampled
    with replacement, all records of a drawn patient kept, every method scored on
    the same resample (so the delta is paired), a single-class resample redrawn so
    each interval rests on exactly n valid resamples, and the redrawn count printed.
    Returns per method (AUROC on the original out-of-fold scores, 2.5th percentile,
    97.5th percentile), and under "_delta" (the difference on the original scores,
    2.5th percentile, 97.5th percentile, fraction of resamples with delta > 0).
    scores: dict method -> score array aligned with y and groups.
    """
    from core.evaluate import patient_bootstrap_aucs
    aucs = patient_bootstrap_aucs(scores, y, groups, n=n, seed=SEED)
    out = {}
    for m, v in aucs.items():
        out[m] = (float(roc_auc_score(y, scores[m])), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    d = aucs["bttr"] - aucs["clinical"]
    out["_delta"] = (float(roc_auc_score(y, scores["bttr"]) - roc_auc_score(y, scores["clinical"])), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)),
                     float((d > 0).mean()))
    return out


def _stab_labels(recs, seed, permute):
    """Labels of a draw's records; with permute=True shuffled by the generator of seed 1000 + seed,
    the same shuffle for every model fit on that draw."""
    y = np.array([r.label for r in recs])
    return np.random.default_rng(1000 + seed).permutation(y) if permute else y


def bttr_profiles(pos, healthy, k=8, n_seeds=N_STAB_SEEDS, permute=False):
    """(n_seeds, L) per-lead importance profiles of BTTR, one per draw: mean |weight| over time
    per lead, summed over blocks weighted by |b|, normalised to sum 1."""
    profiles = []
    for seed in range(n_seeds):
        recs = _build_recs(pos, healthy, seed)
        y = _stab_labels(recs, seed, permute)
        X = pp.build_tensor(recs)
        clf = BTTRClassifier(nfactor=k).fit(X, y)
        maps, b = clf.block_maps()                      # (K,T,L),(K,)
        imp = np.sum(np.abs(maps) * np.abs(b)[:, None, None], axis=0).mean(axis=0)  # (L,)
        profiles.append(imp / (imp.sum() + 1e-9))
    return np.array(profiles)


def map_stability(pos, healthy, k=8, n_seeds=N_STAB_SEEDS, permute=False):
    """Per-lead importance profile (mean|weight| over time per lead, summed over blocks
    weighted by |b|) for each seed; report mean pairwise Pearson r across seeds.

    With permute=True the labels are shuffled (per seed, breaking the X-label link)
    before fitting -- the label-permutation null for the stability score: how
    reproducible the recovered profile is when there is no real label structure to
    recover. The real stability r should sit well above this null."""
    P = bttr_profiles(pos, healthy, k=k, n_seeds=n_seeds, permute=permute)
    rs = _pairwise_r(P)
    return float(np.mean(rs)), float(np.std(rs)), P.mean(0)


def _pairwise_r(P):
    """Pearson r of every pair of rows of P (45 pairs for ten profiles)."""
    return [np.corrcoef(P[i], P[j])[0, 1] for i in range(len(P)) for j in range(i + 1, len(P))]


def linear_full_fit(recs, y=None):
    """The tuned ridge logistic baseline fit on every record of one draw (C by the inner
    patient-grouped 5-fold CV on that draw). y overrides the records' labels (the permuted null)."""
    y = np.array([r.label for r in recs]) if y is None else np.asarray(y)
    groups = np.array([r.patient_id for r in recs])
    return bl.linear_fit(pp.build_tensor(recs, mode="median_beat"), y, groups)


def linear_profiles(pos, healthy, n_seeds=N_STAB_SEEDS, permute=False):
    """Per-lead profiles of the ridge logistic baseline, one per draw, on both scales of the
    coefficients: ({"raw": (n_seeds, L), "std": (n_seeds, L)}, [C of each draw]). With
    permute=True the labels are shuffled as bttr_profiles shuffles them (_stab_labels)."""
    profiles = {"raw": [], "std": []}; cs = []
    for seed in range(n_seeds):
        recs = _build_recs(pos, healthy, seed)
        fit = linear_full_fit(recs, _stab_labels(recs, seed, permute))
        profiles["raw"].append(bl.linear_lead_profile(fit.coef_map_raw()))
        profiles["std"].append(bl.linear_lead_profile(fit.coef_map()))
        cs.append(fit.c)
    return {scale: np.array(p) for scale, p in profiles.items()}, cs


def _stability_summary(P):
    rs = _pairwise_r(P)
    return float(np.mean(rs)), float(np.std(rs)), P.mean(0)


def linear_map_stability(pos, healthy, n_seeds=N_STAB_SEEDS, permute=False):
    """Per-lead profile of the ridge logistic baseline for each draw (the same draws and
    records map_stability uses); mean and SD of the Pearson r over the draw pairs.

    The profile is that of map_stability without the block weighting, since the linear
    model has one map: mean over time of |coefficient| per lead, normalised to sum 1. It is
    taken on both scales of the coefficients. Returns {"raw": (mean r, SD r, mean
    profile), "std": (mean r, SD r, mean profile)} and the C of each draw; "raw"
    (coef_map_raw) is like for like with BTTR's profile."""
    profiles, cs = linear_profiles(pos, healthy, n_seeds=n_seeds, permute=permute)
    return {scale: _stability_summary(P) for scale, P in profiles.items()}, cs


def stability_difference(P_a, P_b, n_boot=N_BOOT, seed=SEED):
    """Paired difference of map stability, model a minus model b, on the same draws.

    P_a, P_b: (n_draws, L) per-lead profiles of the two models, row i from draw i of both.
    Point estimate: mean Pearson r of a over the draw pairs minus that of b (45 pairs for ten
    draws). 95% interval: bootstrap over the draws (np.random.default_rng(seed)): the draws are
    resampled with replacement, the mean r of each model is recomputed over the pairs of
    distinct resampled draws (positions i < j whose drawn indices differ), and the difference
    is taken; a resample with no such pair (every position the same draw) is redrawn and counted.
    Returns (difference, 2.5th percentile, 97.5th percentile, redrawn count)."""
    P_a, P_b = np.asarray(P_a), np.asarray(P_b)
    n = len(P_a)
    if P_b.shape != P_a.shape or n < 2:
        raise ValueError(f"stability_difference: two (n_draws >= 2, L) profile arrays of one shape, got {P_a.shape} and {P_b.shape}")
    Ra, Rb = np.corrcoef(P_a), np.corrcoef(P_b)
    iu = np.triu_indices(n, 1)
    point = float(Ra[iu].mean() - Rb[iu].mean())
    rng = np.random.default_rng(seed)
    pi, pj = np.triu_indices(n, 1)
    diffs, redrawn = [], 0
    while len(diffs) < n_boot:
        idx = rng.integers(0, n, n)
        a, b = idx[pi], idx[pj]
        keep = a != b
        if not keep.any():
            redrawn += 1
            continue
        a, b = a[keep], b[keep]
        diffs.append(Ra[a, b].mean() - Rb[a, b].mean())
    diffs = np.array(diffs)
    return point, float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)), redrawn


def stability_difference_jackknife(P_a, P_b, level=0.95):
    """Leave-one-draw-out jackknife t interval of the paired stability difference (model a minus b).

    For each draw i, delta_(-i) is the mean r of a minus that of b over the draw pairs without draw i.
    SE = sqrt((n - 1) / n * sum_i (delta_(-i) - mean_i delta_(-i))^2); the interval is the full-sample
    difference +/- the 97.5th percentile of t with n - 1 degrees of freedom times SE.
    Returns (difference, lower, upper, SE)."""
    from scipy.stats import t as student_t
    P_a, P_b = np.asarray(P_a), np.asarray(P_b)
    n = len(P_a)
    if P_b.shape != P_a.shape or n < 3:
        raise ValueError(f"stability_difference_jackknife: two (n_draws >= 3, L) profile arrays of one shape, got {P_a.shape} and {P_b.shape}")
    Ra, Rb = np.corrcoef(P_a), np.corrcoef(P_b)
    iu = np.triu_indices(n, 1)
    point = float(Ra[iu].mean() - Rb[iu].mean())
    loo = []
    for i in range(n):
        keep = np.delete(np.arange(n), i)
        ju = np.triu_indices(n - 1, 1)
        loo.append(Ra[np.ix_(keep, keep)][ju].mean() - Rb[np.ix_(keep, keep)][ju].mean())
    loo = np.array(loo)
    se = float(np.sqrt((n - 1) / n * np.sum((loo - loo.mean()) ** 2)))
    h = float(student_t.ppf(0.5 + level / 2, n - 1)) * se
    return point, point - h, point + h, se


def share_above_null(P_real, P_null, q=95):
    """Share of the draw-pair Pearson r of P_real above the q-th percentile of the draw-pair r
    of the same model's label-permutation profiles P_null."""
    r_real, r_null = np.array(_pairwise_r(P_real)), np.array(_pairwise_r(P_null))
    return float(np.mean(r_real > np.percentile(r_null, q))), float(np.percentile(r_null, q))


def save_linear_coef_map(recs, key):
    """Fit the tuned ridge logistic baseline on every record of the seed-0 draw and save its map."""
    fit = linear_full_fit(recs)
    T = fit.shape[0]
    out = config.RESULTS_DIR / f"linear_coef_map_{key}.npz"
    np.savez(out, coef_raw=fit.coef_map_raw(), coef=fit.coef_map(), t=pp.time_axis_seconds(T, mode="median_beat"),
             leads=np.array(config.LEAD_NAMES), C=fit.c,
             c_grid=np.array(bl.LINEAR_C_GRID), inner_auroc=np.array([fit.inner_auroc[c] for c in bl.LINEAR_C_GRID]),
             command="python -m experiments.run_analyses")
    print(f"  wrote {out.name}: ({T} x {len(config.LEAD_NAMES)}) map, C = {fit.c:g}")
    return out


def stability_rows(pos, healthy, n_seeds=N_STAB_SEEDS):
    """The map-stability rows of analyses.csv (AFIB primary cohort), from the per-draw profiles
    of BTTR and the ridge logistic baseline, each fit on the true and on the permuted labels."""
    P_bttr = bttr_profiles(pos, healthy, n_seeds=n_seeds)
    P_bttr_null = bttr_profiles(pos, healthy, n_seeds=n_seeds, permute=True)   # label-permutation null
    P_lin, cs_l = linear_profiles(pos, healthy, n_seeds=n_seeds)
    P_lin_null, _ = linear_profiles(pos, healthy, n_seeds=n_seeds, permute=True)
    r_mean, r_std, prof = _stability_summary(P_bttr)
    rp_mean, rp_std, _ = _stability_summary(P_bttr_null)
    lin_stab = {scale: _stability_summary(P) for scale, P in P_lin.items()}
    rl0_mean, rl0_std, _ = _stability_summary(P_lin_null["raw"])
    d, d_lo, d_hi, redrawn = stability_difference(P_bttr, P_lin["raw"])
    dj, dj_lo, dj_hi, dj_se = stability_difference_jackknife(P_bttr, P_lin["raw"]) if n_seeds >= 3 else (d, np.nan, np.nan, np.nan)
    above_b, q95_b = share_above_null(P_bttr, P_bttr_null)
    above_l, q95_l = share_above_null(P_lin["raw"], P_lin_null["raw"])
    n_pairs = n_seeds * (n_seeds - 1) // 2
    leads = config.LEAD_NAMES
    top = ", ".join(f"{leads[i]}={prof[i]:.2f}" for i in np.argsort(-prof)[:4])
    print(f"\n=== block-map stability (AFIB primary, K=8, {n_seeds} seeds) ===")
    print(f"  mean pairwise per-lead-profile Pearson r = {r_mean:.3f} +/- {r_std:.3f}")
    print(f"  label-permutation null Pearson r        = {rp_mean:.3f} +/- {rp_std:.3f}")
    print(f"  consensus top leads: {top}")
    print(f"\n=== ridge logistic map stability (AFIB primary, {n_seeds} draws, C tuned per draw) ===")
    for scale, name in (("raw", "coefficients on the tensor (like for like with BTTR)"),
                        ("std", "coefficients on the standardised inputs")):
        r_m, r_s, prof_l = lin_stab[scale]
        top_l = ", ".join(f"{leads[i]}={prof_l[i]:.2f}" for i in np.argsort(-prof_l)[:4])
        print(f"  {name}: mean pairwise per-lead-profile Pearson r = {r_m:.3f} +/- {r_s:.3f}; top leads {top_l}")
    print(f"  label-permutation null (coefficients on the tensor) Pearson r = {rl0_mean:.3f} +/- {rl0_std:.3f}")
    print(f"  C per draw: {', '.join(f'{c:g}' for c in cs_l)}")
    print(f"\n=== BTTR minus ridge logistic map stability (same {n_pairs} draw pairs; bootstrap over draws) ===")
    print(f"  difference of mean r = {d:+.3f} [{d_lo:+.3f}, {d_hi:+.3f}]  ({N_BOOT} resamples, {redrawn} redrawn)")
    print(f"  leave-one-draw-out jackknife t({n_seeds - 1}) interval = [{dj_lo:+.3f}, {dj_hi:+.3f}]  (SE {dj_se:.3f}; needs 3 or more draws)")
    print(f"  share of draw-pair r above the 95th percentile of the model's own null: "
          f"BTTR {above_b:.3f} (null q95 {q95_b:.3f}), ridge {above_l:.3f} (null q95 {q95_l:.3f})")
    cohort = "AFIB (primary)"
    rows = [{"cohort": cohort, "method": "mapstab_pearson_r", "auroc": r_mean, "ci_lo": r_mean - r_std, "ci_hi": r_mean + r_std, "auprc": np.nan}]
    for scale, method in (("raw", "mapstab_pearson_r_linear"), ("std", "mapstab_pearson_r_linear_std")):
        r_m, r_s, _ = lin_stab[scale]
        rows.append({"cohort": cohort, "method": method, "auroc": r_m, "ci_lo": r_m - r_s, "ci_hi": r_m + r_s, "auprc": np.nan})
    rows.append({"cohort": cohort, "method": "mapstab_pearson_r_permuted", "auroc": rp_mean, "ci_lo": rp_mean - rp_std, "ci_hi": rp_mean + rp_std, "auprc": np.nan})
    rows.append({"cohort": cohort, "method": "mapstab_pearson_r_linear_permuted", "auroc": rl0_mean, "ci_lo": rl0_mean - rl0_std, "ci_hi": rl0_mean + rl0_std, "auprc": np.nan})
    rows.append({"cohort": cohort, "method": "mapstab_delta_bttr_minus_linear", "auroc": d, "ci_lo": d_lo, "ci_hi": d_hi, "auprc": np.nan})
    rows.append({"cohort": cohort, "method": "mapstab_delta_bttr_minus_linear_jackknife_t", "auroc": dj, "ci_lo": dj_lo, "ci_hi": dj_hi, "auprc": np.nan})
    rows.append({"cohort": cohort, "method": "mapstab_above_null_bttr", "auroc": above_b, "ci_lo": np.nan, "ci_hi": np.nan, "auprc": np.nan})
    rows.append({"cohort": cohort, "method": "mapstab_above_null_linear", "auroc": above_l, "ci_lo": np.nan, "ci_hi": np.nan, "auprc": np.nan})
    return rows


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Supporting analyses for the AF-in-SR benchmark (writes results/analyses.csv).")
    ap.add_argument("--n-seeds", type=int, default=N_STAB_SEEDS,
                    help="draws for the map-stability rows (default 10); another value is a check run that "
                         "computes only the map-stability rows and needs --out")
    ap.add_argument("--out", default=None, help="output CSV of a check run (--n-seeds other than 10)")
    args = ap.parse_args(argv)
    if args.n_seeds != N_STAB_SEEDS:
        if args.out is None:
            ap.error("--n-seeds other than 10 is a check run: give --out so results/analyses.csv is not overwritten")
        pos, healthy = _afsr_frames(load_db(), include_flutter=False)
        pd.DataFrame(stability_rows(pos, healthy, n_seeds=args.n_seeds)).to_csv(args.out, index=False)
        print(f"\nWrote {args.out} (map-stability rows only, {args.n_seeds} draws)")
        return
    db = load_db()
    rows = []
    for include_flutter, tag in ((False, "AFIB (primary)"), (True, "AFIB+AFLT (secondary)")):
        pos, healthy = _afsr_frames(db, include_flutter)
        recs = _build_recs(pos, healthy, SEED)
        y = np.array([r.label for r in recs]); groups = np.array([r.patient_id for r in recs])
        tensor = pp.build_tensor(recs)
        scores = {m: oof_tuned(m, recs, tensor, y, groups) for m in ("bttr", "clinical", "cp")}
        ci = patient_bootstrap(scores, y, groups)
        print(f"\n=== {tag}  n={len(y)} pos={int(y.sum())}  (symmetric inner-CV tuning, patient bootstrap) ===")
        for m in ("bttr", "clinical", "cp"):
            mu, lo, hi = ci[m]
            ap_ = average_precision_score(y, scores[m])
            print(f"  {m:9s} AUROC={mu:.3f} [{lo:.3f},{hi:.3f}]  AUPRC={ap_:.3f}")
            rows.append({"cohort": tag, "method": m, "auroc": mu, "ci_lo": lo, "ci_hi": hi, "auprc": ap_})
        dm, dlo, dhi, dpos = ci["_delta"]
        print(f"  paired delta(bttr-clinical) = {dm:+.3f} [{dlo:+.3f},{dhi:+.3f}]  P(delta>0)={dpos:.3f}")
        rows.append({"cohort": tag, "method": "delta_bttr_clin", "auroc": dm, "ci_lo": dlo, "ci_hi": dhi, "auprc": dpos})
        save_linear_coef_map(recs, "afib" if not include_flutter else "aflt")

    # interpretability stability on the PRIMARY cohort
    pos, healthy = _afsr_frames(db, include_flutter=False)
    rows += stability_rows(pos, healthy)

    pd.DataFrame(rows).to_csv(config.RESULTS_DIR / "analyses.csv", index=False)
    print(f"\nWrote {config.RESULTS_DIR / 'analyses.csv'}")


if __name__ == "__main__":
    main()
