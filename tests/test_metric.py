"""Small local test of the metric code: the patient bootstraps and the pooled paired CIs.

Run from code/:  python3 -u -m tests.test_metric

Checks, each printed with PASS or FAIL:
  - the patient resample keeps both records of each drawn patient, on a synthetic draw
    of 4 patients with 2 records each, in core.evaluate.bootstrap_auroc_ci,
    experiments.attia_cnn.patient_boot, experiments.paired_test.paired and
    experiments.pooled_paired.pooled;
  - the paired bootstrap scores both methods on the same resample;
  - a perfect score gives AUROC 1.0 and a constant score 0.5;
  - a rerun with the same seed gives the same interval;
  - recomputing the pooled paired CIs from results/benchmark_draws_r3_scores.npz gives
    every row of results/pooled_paired.csv, and the point estimate is the ten-draw mean
    difference on the original out-of-fold scores;
  - experiments.final_eval.boot and experiments.run_analyses.patient_bootstrap, which
    resample through core.evaluate.patient_bootstrap_aucs: whole patients kept, perfect
    and constant scores, point estimate on the original scores, same-seed rerun, and a
    synthetic draw that forces single-class resamples, which are redrawn so exactly n
    valid resamples remain, with the redrawn count printed;
  - the shared helper draws the same resamples as the skip-on-single-class loop each
    of these functions used before, so the saved intervals stay equal for the same seed:
    final_eval.boot on the seed-0 draw of results/benchmark_draws_r3_scores.npz gives
    every row of results/final_table.csv, and run_analyses.patient_bootstrap equals the
    earlier loop on those scores.
  - core.evaluate.fold_rescale: the statistics come from the training-row scores only; two
    folds that differ by a shift and a scale, with the same within-fold ranking, pool to the
    per-fold AUROC after rescaling and to a lower one before it; a zero, NaN or infinite
    training-row SD raises (test_fold_rescale_*, which assert);
  - experiments.final_eval.oof rescales each outer fold by that fold's own training rows: on
    the seed-0 AFIB draw, for BTTR and linear, the pooled scores of each fold equal a refit on
    that fold's training rows rescaled by its own training-row scores, within 1e-9
    (test_fold_rescale_call_site_uses_own_fold_seed0_afib, which reads PTB-XL and fits).
No model is fitted, except in that last check. Ends with ALL PASS when every check passes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from core import baselines as bl
from core import config
from core import evaluate as ev
from core import preprocess
from core.bttr_model import BTTRClassifier
import contextlib
import io
import re

from experiments import attia_cnn, final_eval, paired_test, run_analyses
from experiments.harden_afsr import _afsr_frames, _build_recs, load_db
from experiments import pooled_paired as pp_

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)


class Spy:
    """Stands in for roc_auc_score in a module and records the score vectors it is given."""

    def __init__(self):
        self.calls = []

    def __call__(self, y, s):
        self.calls.append(np.asarray(s).copy())
        return roc_auc_score(y, s)


def whole_patients(calls, groups, n_rows):
    """True when every recorded score vector that holds record indices is a union of whole patients."""
    groups = np.asarray(groups)
    seen = 0
    for s in calls:
        if not (np.all(s >= 0) and np.all(s < n_rows) and np.all(s == np.round(s))):
            continue
        ii = s.astype(int)
        seen += 1
        cnt = np.bincount(ii, minlength=n_rows)
        for p in np.unique(groups):
            rows = np.where(groups == p)[0]
            if len(set(cnt[rows])) != 1:
                return False, seen
    return True, seen


def synthetic():
    # 4 patients, 2 records each; patients A and B positive, C and D negative
    g = np.array(["A", "A", "B", "B", "C", "C", "D", "D"])
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    idx_score = np.arange(8, dtype=float)  # the score of a record is its index
    return g, y, idx_score


def test_resample_keeps_patients():
    g, y, s = synthetic()

    spy = Spy(); orig = ev.roc_auc_score; ev.roc_auc_score = spy
    try:
        ev.bootstrap_auroc_ci(y, s, g, n=200, seed=0)
    finally:
        ev.roc_auc_score = orig
    ok, k = whole_patients(spy.calls, g, 8)
    check("evaluate.bootstrap_auroc_ci keeps both records of each drawn patient", ok and k >= 200, f"{k} resamples read")

    spy = Spy(); orig = attia_cnn.roc_auc_score; attia_cnn.roc_auc_score = spy
    try:
        attia_cnn.patient_boot({"m": s}, y, g, n=200)
    finally:
        attia_cnn.roc_auc_score = orig
    ok, k = whole_patients(spy.calls, g, 8)
    check("attia_cnn.patient_boot keeps both records of each drawn patient", ok and k >= 200, f"{k} resamples read")

    spy = Spy(); orig = paired_test.roc_auc_score; paired_test.roc_auc_score = spy
    try:
        paired_test.paired({"bttr": s, "other": s.copy()}, y, g, "bttr", n=200)
    finally:
        paired_test.roc_auc_score = orig
    ok, k = whole_patients(spy.calls, g, 8)
    check("paired_test.paired keeps both records of each drawn patient", ok and k >= 400, f"{k} score vectors read")

    # pooled: ten draws of the same 4 patients, 2 records each
    z = {}
    for d in range(pp_.N_SEEDS):
        z[f"afib|{d}|y"] = y; z[f"afib|{d}|patient"] = g
        z[f"afib|{d}|a"] = s; z[f"afib|{d}|b"] = s[::-1].copy() + 100.0
        z[f"aflt|{d}|y"] = y; z[f"aflt|{d}|patient"] = g
        z[f"aflt|{d}|a"] = s; z[f"aflt|{d}|b"] = s[::-1].copy() + 100.0
    spy = Spy(); orig = pp_.roc_auc_score; pp_.roc_auc_score = spy
    old_n = pp_.N_BOOT; pp_.N_BOOT = 100
    try:
        pp_.pooled(z, {"a_b": ("a", "b")}, "contrast", np.random.default_rng(0))
    finally:
        pp_.roc_auc_score = orig; pp_.N_BOOT = old_n
    ok, k = whole_patients([c for c in spy.calls if np.all(c < 100)], g, 8)
    check("pooled_paired.pooled keeps both records of each drawn patient in every draw", ok and k >= 2 * 100 * pp_.N_SEEDS,
          f"{k} per-draw resamples read")


def test_paired_same_resample():
    g, y, s = synthetic()
    rng = np.random.default_rng(1)
    s1 = rng.normal(size=8)
    res = paired_test.paired({"bttr": s1, "copy": s1.copy()}, y, g, "bttr", n=300)
    pt, lo, hi, fr = res["copy"]
    check("paired_test.paired: identical scores give difference 0 in every resample (same resample for both)",
          pt == 0.0 and lo == 0.0 and hi == 0.0 and fr == 0.0, f"{pt}, [{lo}, {hi}], frac {fr}")


def test_perfect_and_constant():
    g, y, _ = synthetic()
    perfect = y.astype(float); const = np.full(8, 0.3)
    a = ev.bootstrap_auroc_ci(y, perfect, g, n=200, seed=0)
    b = ev.bootstrap_auroc_ci(y, const, g, n=200, seed=0)
    check("evaluate.bootstrap_auroc_ci: perfect score gives 1.0 [1.0, 1.0]", a == (1.0, 1.0, 1.0), str(a))
    check("evaluate.bootstrap_auroc_ci: constant score gives 0.5 [0.5, 0.5]", b == (0.5, 0.5, 0.5), str(b))
    c = attia_cnn.patient_boot({"perfect": perfect, "const": const}, y, g, n=200)
    check("attia_cnn.patient_boot: perfect 1.0, constant 0.5",
          c["perfect"] == (1.0, 1.0, 1.0) and c["const"] == (0.5, 0.5, 0.5), str(c))


def test_point_estimate_unresampled():
    g, y, _ = synthetic()
    s = np.random.default_rng(2).normal(size=8)
    auc, lo, hi = ev.bootstrap_auroc_ci(y, s, g, n=200, seed=0)
    check("evaluate.bootstrap_auroc_ci: point estimate is the AUROC on the original scores",
          auc == roc_auc_score(y, s), f"{auc} vs {roc_auc_score(y, s)}")
    pb = attia_cnn.patient_boot({"m": s}, y, g, n=200)["m"][0]
    check("attia_cnn.patient_boot: point estimate is the AUROC on the original scores", pb == roc_auc_score(y, s))
    s2 = np.random.default_rng(3).normal(size=8)
    pt = paired_test.paired({"bttr": s, "x": s2}, y, g, "bttr", n=200)["x"][0]
    check("paired_test.paired: point estimate is the difference on the original scores",
          pt == roc_auc_score(y, s) - roc_auc_score(y, s2))


def test_rerun_same():
    g, y, _ = synthetic()
    s = np.random.default_rng(4).normal(size=8); s2 = np.random.default_rng(5).normal(size=8)
    check("evaluate.bootstrap_auroc_ci: rerun with the same seed gives the same interval",
          ev.bootstrap_auroc_ci(y, s, g, n=300, seed=7) == ev.bootstrap_auroc_ci(y, s, g, n=300, seed=7))
    check("attia_cnn.patient_boot: rerun gives the same interval",
          attia_cnn.patient_boot({"m": s}, y, g, n=300) == attia_cnn.patient_boot({"m": s}, y, g, n=300))
    check("paired_test.paired: rerun gives the same interval",
          paired_test.paired({"bttr": s, "x": s2}, y, g, n=300) == paired_test.paired({"bttr": s, "x": s2}, y, g, n=300))


def test_pooled_recompute():
    z = np.load(config.RESULTS_DIR / f"benchmark_draws_r{pp_.NEG_RATIO}_scores.npz")
    want = pd.read_csv(config.RESULTS_DIR / "pooled_paired.csv")
    rows = pp_.pooled(z, pp_.METHOD_CONTRASTS, "baseline", np.random.default_rng(pp_.SEED))
    got = pd.DataFrame(rows)
    cols = ["cohort", "baseline", "mean_delta", "ci_lo", "ci_hi", "frac_positive"]
    m = want[cols].merge(got[cols], on=["cohort", "baseline"], suffixes=("_csv", "_new"))
    same = len(m) == len(want) == len(got) and all(
        np.allclose(m[f"{c}_csv"], m[f"{c}_new"], atol=0, rtol=0) for c in cols[2:])
    check("pooled recompute equals every row of results/pooled_paired.csv", same, f"{len(m)} rows compared")
    for base, ref in (("cnn", (0.121, 0.047, 0.194)), ("cp", (0.003, -0.038, 0.043))):
        r = got[(got.cohort == "AFIB (primary)") & (got.baseline == base)].iloc[0]
        val = (r.mean_delta, r.ci_lo, r.ci_hi)
        check(f"AFIB BTTR minus {base}: {val[0]:+.3f} [{val[1]:+.3f}, {val[2]:+.3f}] equals {ref[0]:+.3f} [{ref[1]:+.3f}, {ref[2]:+.3f}]",
              val == ref)
    # the point estimate is the ten-draw mean of the difference on the original out-of-fold scores
    d = [roc_auc_score(z[f"afib|{s}|y"], z[f"afib|{s}|bttr"]) - roc_auc_score(z[f"afib|{s}|y"], z[f"afib|{s}|cnn"])
         for s in range(pp_.N_SEEDS)]
    r = got[(got.cohort == "AFIB (primary)") & (got.baseline == "cnn")].iloc[0]
    check("pooled point estimate is the ten-draw mean difference on the original scores",
          r.mean_delta == round(float(np.mean(d)), 3), f"{r.mean_delta} vs {np.mean(d):.4f}")
    rows2 = pp_.pooled(z, {"cnn": ("bttr", "cnn")}, "baseline", np.random.default_rng(pp_.SEED))
    r2 = [x for x in rows2 if x["cohort"] == "AFIB (primary)"][0]
    r1 = got[(got.cohort == "AFIB (primary)") & (got.baseline == "cnn")].iloc[0]
    check("pooled rerun with the same seed gives the same AFIB BTTR minus CNN interval",
          (r2["ci_lo"], r2["ci_hi"]) == (r1.ci_lo, r1.ci_hi), f"[{r2['ci_lo']}, {r2['ci_hi']}]")


def _redrawn(text):
    m = re.findall(r"(\d+) resamples, (\d+) single-class resamples redrawn", text)
    return [(int(a), int(b)) for a, b in m]


def _old_skip_loop(scores, y, g, n, seed):
    """The resampling loop final_eval.boot and run_analyses.patient_bootstrap ran before
    the shared helper: skip a single-class resample. Kept here only as the reference for
    the equality check on data with no single-class resample."""
    rng = np.random.default_rng(seed); pats = np.unique(g)
    idx = {p: np.where(g == p)[0] for p in pats}; coll = {m: [] for m in scores}
    for _ in range(n):
        ch = rng.choice(pats, len(pats), True); ii = np.concatenate([idx[p] for p in ch])
        if len(np.unique(y[ii])) < 2:
            continue
        for m, s in scores.items():
            coll[m].append(roc_auc_score(y[ii], s[ii]))
    return {m: np.array(v) for m, v in coll.items()}


def test_final_eval_and_run_analyses():
    g, y, s = synthetic()
    s2 = np.arange(8, dtype=float)[::-1].copy()
    for name, fn in (("final_eval.boot", lambda sc, n: final_eval.boot(sc, y, g, n=n)),
                     ("run_analyses.patient_bootstrap", lambda sc, n: run_analyses.patient_bootstrap(sc, y, g, n=n))):
        # whole patients, exactly n valid resamples, redrawn count printed
        spy = Spy(); orig = ev.roc_auc_score; ev.roc_auc_score = spy
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                fn({"bttr": s, "clinical": s2.copy()}, 200)
        finally:
            ev.roc_auc_score = orig
        ok, k = whole_patients(spy.calls, g, 8)
        check(f"{name} keeps both records of each drawn patient", ok and k == 400, f"{k} score vectors read")
        red = _redrawn(buf.getvalue())
        check(f"{name}: single-class resamples redrawn, exactly 200 valid resamples, count printed",
              len(red) == 1 and red[0][0] == 200 and red[0][1] > 0 and len(spy.calls) == 400, f"printed {red}")
        # perfect and constant
        perfect = y.astype(float); const = np.full(8, 0.3)
        r = fn({"bttr": perfect, "clinical": const}, 200)
        check(f"{name}: perfect 1.0 [1.0, 1.0], constant 0.5 [0.5, 0.5]",
              r["bttr"] == (1.0, 1.0, 1.0) and r["clinical"] == (0.5, 0.5, 0.5), f"{r['bttr']}, {r['clinical']}")
        # point estimate on the original scores
        a = np.random.default_rng(2).normal(size=8); b = np.random.default_rng(3).normal(size=8)
        r = fn({"bttr": a, "clinical": b}, 200)
        check(f"{name}: point estimate is the AUROC on the original scores",
              r["bttr"][0] == roc_auc_score(y, a) and r["clinical"][0] == roc_auc_score(y, b))
        # same-seed rerun
        check(f"{name}: rerun gives the same interval", fn({"bttr": a, "clinical": b}, 300) == fn({"bttr": a, "clinical": b}, 300))
    a = np.random.default_rng(2).normal(size=8); b = np.random.default_rng(3).normal(size=8)
    r = run_analyses.patient_bootstrap({"bttr": a, "clinical": b}, y, g, n=200)
    check("run_analyses.patient_bootstrap: delta point estimate is the difference on the original scores",
          r["_delta"][0] == roc_auc_score(y, a) - roc_auc_score(y, b))
    r = run_analyses.patient_bootstrap({"bttr": a, "clinical": a.copy()}, y, g, n=200)
    check("run_analyses.patient_bootstrap: identical scores give delta 0 in every resample (paired)",
          r["_delta"] == (0.0, 0.0, 0.0, 0.0), str(r["_delta"]))


def test_shared_helper_keeps_saved_intervals():
    z = np.load(config.RESULTS_DIR / f"benchmark_draws_r{pp_.NEG_RATIO}_scores.npz")
    want = pd.read_csv(config.RESULTS_DIR / "final_table.csv")
    same, n_rows = True, 0
    for key, tag in (("afib", "AFIB (primary)"), ("aflt", "AFIB+AFLT (secondary)")):
        y = z[f"{key}|0|y"]; g = z[f"{key}|0|patient"]
        sc = {m: z[f"{key}|0|{m}"] for m in want[want.cohort == tag].method}   # every method of Table 1
        ci = final_eval.boot(sc, y, g)
        for _, row in want[want.cohort == tag].iterrows():
            mu, lo, hi = ci[row.method]
            n_rows += 1
            same &= (round(mu, 3), round(lo, 3), round(hi, 3)) == (row.auroc, row.ci_lo, row.ci_hi)
        old = _old_skip_loop({m: sc[m] for m in ("bttr", "clinical", "cp")}, y, g, run_analyses.N_BOOT, run_analyses.SEED)
        new = run_analyses.patient_bootstrap({m: sc[m] for m in ("bttr", "clinical", "cp")}, y, g)
        eq = all(new[m][1:] == (float(np.percentile(old[m], 2.5)), float(np.percentile(old[m], 97.5))) for m in old)
        d = old["bttr"] - old["clinical"]
        eq &= new["_delta"][1:] == (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float((d > 0).mean()))
        check(f"run_analyses.patient_bootstrap equals the earlier loop on the {tag} seed-0 scores (same seed)", eq)
        old1 = _old_skip_loop({"s": sc["bttr"]}, y, g, config.BOOTSTRAP_N, 0)["s"]
        new1 = ev.bootstrap_auroc_ci(y, sc["bttr"], g, seed=0)
        check(f"evaluate.bootstrap_auroc_ci equals the patient loop on the {tag} seed-0 BTTR scores (same seed)",
              new1[1:] == (float(np.percentile(old1, 2.5)), float(np.percentile(old1, 97.5))))
    check("final_eval.boot on the saved seed-0 scores gives every row of results/final_table.csv",
          same and n_rows == len(want), f"{n_rows} rows compared")


# --------------------------------------------------------------------------- #
# core.evaluate.fold_rescale (pytest: -k rescale; these use assert)            #
# --------------------------------------------------------------------------- #
def test_fold_rescale_uses_only_training_rows():
    rng = np.random.default_rng(0)
    tr1, te1 = rng.normal(2.0, 3.0, 40), rng.normal(2.0, 3.0, 10)
    out = ev.fold_rescale(tr1, te1)
    assert np.allclose(out, (te1 - tr1.mean()) / tr1.std())          # SD with ddof 0
    # other test values change only their own outputs
    te1b = te1.copy(); te1b[:3] = [1e6, -1e6, 0.0]
    out_b = ev.fold_rescale(tr1, te1b)
    assert np.array_equal(out_b[3:], out[3:]) and not np.array_equal(out_b[:3], out[:3])
    assert np.array_equal(ev.fold_rescale(tr1, te1[5:]), out[5:])    # the output of a value does not depend on the other test values


def test_fold_rescale_call_site_uses_own_fold_seed0_afib():
    """final_eval.oof rescales each outer fold by that fold's own training rows.

    On the seed-0 AFIB draw, for BTTR and linear, each outer fold of
    StratifiedGroupKFold(5, shuffle, 0) is recomputed here: a model is fit on that fold's
    training rows and its test scores are z-scored by fold_rescale with that model's
    training-row scores. The pooled scores oof returns on the fold's test rows must equal
    them within 1e-9, so a call site that used another fold's training scores, or the test
    scores, would fail."""
    db = load_db()
    pos, healthy = _afsr_frames(db, include_flutter=False)
    recs = _build_recs(pos, healthy, 0)
    y = np.array([r.label for r in recs]); g = np.array([r.patient_id for r in recs])
    T = preprocess.build_tensor(recs, mode="median_beat")
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(np.zeros(len(y)), y, g))
    for m in ("bttr", "linear"):
        info = {}
        s = final_eval.oof(m, recs, T, None, y, g, fold_seed=0, info=info)
        assert len(info["folds"]) == len(folds) == 5
        assert all(np.array_equal(a, c) and np.array_equal(b, d) for (a, b), (c, d) in zip(info["folds"], folds))
        assert np.all(np.isfinite(s))
        for k, (tr, te) in enumerate(folds):
            if m == "bttr":
                model = BTTRClassifier(nfactor=final_eval.K).fit(T[tr], y[tr])
            else:
                model = bl.linear_fit(T[tr], y[tr], g[tr])
            want = ev.fold_rescale(model.decision_function(T[tr]), model.decision_function(T[te]))
            gap = float(np.max(np.abs(s[te] - want)))
            assert gap <= 1e-9, f"{m} fold {k}: oof scores differ from the fold's own rescaling by {gap}"


def test_fold_rescale_closes_shift_and_scale_between_folds():
    # two folds with identical within-fold ranking; fold B's scores are fold A's shifted and scaled
    y_a = np.array([0, 0, 0, 1, 0, 1, 1, 1]); s_a = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    tr_a = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    y_b, s_b, tr_b = y_a.copy(), 10.0 * s_a + 4.0, 10.0 * tr_a + 4.0
    per_fold = roc_auc_score(y_a, s_a)
    assert per_fold == roc_auc_score(y_b, s_b)
    y = np.concatenate([y_a, y_b])
    before = roc_auc_score(y, np.concatenate([s_a, s_b]))
    after = roc_auc_score(y, np.concatenate([ev.fold_rescale(tr_a, s_a), ev.fold_rescale(tr_b, s_b)]))
    assert np.isclose(after, per_fold), f"pooled after rescaling {after}, per fold {per_fold}"
    assert before < per_fold, f"pooled before rescaling {before}, per fold {per_fold}"


def test_fold_rescale_zero_sd_raises():
    import pytest
    for bad in (np.full(10, 0.3), np.zeros(5), np.array([1.0, np.nan, 2.0]), np.array([1.0, np.inf])):
        with pytest.raises(ValueError):
            ev.fold_rescale(bad, np.array([0.1, 0.2]))


def main():
    test_fold_rescale_uses_only_training_rows()
    test_fold_rescale_call_site_uses_own_fold_seed0_afib()
    test_fold_rescale_closes_shift_and_scale_between_folds()
    test_fold_rescale_zero_sd_raises()
    test_resample_keeps_patients()
    test_paired_same_resample()
    test_perfect_and_constant()
    test_point_estimate_unresampled()
    test_rerun_same()
    test_final_eval_and_run_analyses()
    test_shared_helper_keeps_saved_intervals()
    test_pooled_recompute()
    print("ALL PASS" if all(RESULTS) else f"FAILED {RESULTS.count(False)} of {len(RESULTS)}")


if __name__ == "__main__":
    main()
