"""Small local test of the pooled statistics: experiments.pooled_auroc_ci and the p_boot
columns of experiments.pooled_paired.

Run from code/:  python3 -m pytest -q tests/test_stats.py

Everything is written into a pytest temporary folder; config.RESULTS_DIR is pointed there,
so the project's results/ is only read (the last test copies its score archives).

Cases:
  - on a synthetic score archive (two cohorts, ten draws, 60 records of 40 patients per
    draw) with scores equal to the labels plus small noise, every method's pooled interval
    lies above 0.9 and excludes_chance is true;
  - coverage under the null: over COVERAGE_SEEDS seeds of a synthetic archive whose scores
    are independent of the labels, the share of pooled intervals (both cohorts) that miss
    0.5 is printed and is at most COVERAGE_MAX_MISS (the bound and its reason are given at
    the constants);
  - with all ten draws identical, the pooled interval of the ten-draw mean equals the
    patient-bootstrap interval of the single draw (experiments.hubert_probe.boot) under the
    same resamples, to 1e-12;
  - two runs of pooled_auroc_ci.main with the same seed write byte-identical CSVs, whose
    first line names the command;
  - pooled_paired.boot_p: a contrast with every resample positive gets 2 / N_BOOT (0.001)
    and p_boot_at_floor True; two identical score vectors get 1 and False; the same holds
    for the rows of pooled_paired.pooled;
  - pooled_paired.main on a copy of the current score archives reproduces every value of
    the six columns of the frozen copies in tests/fixtures/ of pooled_paired.csv,
    pooled_paired_alignment.csv and pooled_paired_<name>.csv of the base and large
    checkpoints, taken from results/ before the p-value columns existed, and adds exactly
    p_boot and p_boot_at_floor;
  - experiments.pooled_ci_coverage keeps the real draws of results/benchmark_draws_r3_scores.npz
    (37 positive patients with 42 records, 44 with 50; labels and patient ids unchanged), reads
    rho and kappa from that archive, gives a record a fixed score component across draws, and
    computes its two intervals as pooled_auroc_ci.pooled_auc and pooled_paired.pooled do on the
    same resamples; on a tiny setting (3 replicates, 50 resamples) it writes its columns after
    the "# written by:" line and prints its miss shares.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core import config
from experiments import hubert_probe, pooled_auroc_ci as pac, pooled_ci_coverage as pcc, pooled_paired as pp
from experiments.pooled_paired import COHORTS

N_DRAWS = 10
N_BOOT_TEST = 500
RESULTS = config.RESULTS_DIR
FIXTURES = Path(__file__).resolve().parent / "fixtures"
ALL_SCORE_NAMES = pac.BENCHMARK_METHODS + pac.ALIGNMENT_METHODS

# Correlation across draws of a record's out-of-fold score. A record appears in several
# draws and is scored by models fit on overlapping training sets, so its scores across
# draws are positively correlated without being identical; the positives' BTTR scores in
# results/benchmark_draws_r3_scores.npz correlate about 0.7 across draws.
SCORE_RHO = 0.7

# Coverage check under the null. 40 seeds x 2 cohorts = 80 intervals of nominal 95%. The
# bound is 15% (12 of 80): at the nominal 5% the miss count is Binomial(80, 0.05), mean 4,
# and exceeds 8 with probability below 2%; the remaining allowance covers the known
# undercoverage of a percentile bootstrap with few clusters, here 10 positive patients per
# cohort. A miss share above 15% means the interval is too narrow for this size, which is a
# finding, not a test to retune.
COVERAGE_SEEDS = 40
COVERAGE_MAX_MISS = 0.15


def _cohort_draws(rng, identical=False):
    """Ten draws of 60 records of 40 patients: 10 positive patients (15 records, shared by
    every draw) and 30 control patients (45 records) out of a pool of 60 control patients."""
    pos_pat = np.repeat(np.arange(10), [2] * 5 + [1] * 5)
    pool = np.arange(100, 160)
    out, first = [], None
    for _ in range(N_DRAWS):
        if identical and first is not None:
            out.append(first)
            continue
        ctrl = rng.choice(pool, 30, replace=False)
        ctrl_pat = np.repeat(ctrl, [2] * 15 + [1] * 15)
        g = np.concatenate([pos_pat, ctrl_pat])
        y = np.concatenate([np.ones(15, dtype=int), np.zeros(45, dtype=int)])
        first = (y, g)
        out.append(first)
    return out


def _archive(kind, seed=0, identical=False, names=ALL_SCORE_NAMES + ("a", "b")):
    """A score archive with the keys of the real ones (<cohort>|<draw>|y, patient, method).

    It models out-of-fold scores of records shared by the draws: each record (patient, k-th
    record of that patient) has a fixed component u per method, and each draw adds its own
    component e, noise = sqrt(SCORE_RHO) * u + sqrt(1 - SCORE_RHO) * e, so a record's noise
    correlates SCORE_RHO across draws. "signal": score = label + 0.1 * noise; "null":
    score = noise, independent of the labels. With identical=True every draw is draw 0."""
    rng = np.random.default_rng(seed)
    z = {}
    for key, _ in COHORTS:
        draws = _cohort_draws(rng, identical)
        fixed = {}
        for s, (y, g) in enumerate(draws):
            z[f"{key}|{s}|y"], z[f"{key}|{s}|patient"] = y, g
            if identical and s > 0:
                for m in names:
                    z[f"{key}|{s}|{m}"] = z[f"{key}|0|{m}"]
                continue
            seen = {}
            noise = np.empty((len(y), len(names)))
            for i, p in enumerate(g):
                k = seen.get(p, 0); seen[p] = k + 1
                if (p, k) not in fixed:
                    fixed[(p, k)] = rng.normal(size=len(names))
                noise[i] = np.sqrt(SCORE_RHO) * fixed[(p, k)] + np.sqrt(1 - SCORE_RHO) * rng.normal(size=len(names))
            for j, m in enumerate(names):
                z[f"{key}|{s}|{m}"] = (y + 0.1 * noise[:, j]) if kind == "signal" else noise[:, j].copy()
    return z


def test_signal_intervals_above_09_and_exclude_chance():
    z = _archive("signal")
    rows = pac.archive_rows(z, ("bttr", "cnn", "hubert"), lambda m: "none", np.random.default_rng(0),
                            n_boot=N_BOOT_TEST)
    assert len(rows) == 6
    for r in rows:
        assert r["ci_lo"] > 0.9, r
        assert r["excludes_chance"] is True, r
        assert r["n_resamples"] == N_BOOT_TEST


def test_null_coverage_rate():
    miss, total = 0, 0
    for seed in range(COVERAGE_SEEDS):
        z = _archive("null", seed=1000 + seed, names=("bttr",))
        for r in pac.archive_rows(z, ("bttr",), lambda m: "none", np.random.default_rng(seed),
                                  n_boot=N_BOOT_TEST):
            total += 1
            # excludes_chance is computed on the unrounded interval: ci_lo > 0.5 or ci_hi < 0.5
            miss += int(r["excludes_chance"])
    share = miss / total
    print(f"\nnull coverage: {miss} of {total} pooled 95% intervals miss 0.5 (share {share:.3f}, "
          f"bound {COVERAGE_MAX_MISS})")
    assert total == 2 * COVERAGE_SEEDS
    assert share <= COVERAGE_MAX_MISS


def test_identical_draws_equal_single_draw_bootstrap():
    z = _archive("null", seed=2, identical=True)
    draws = pp._draws(z, "afib", ("bttr",))
    res, _ = pac.pooled_auc(draws, ("bttr",), np.random.default_rng(hubert_probe.SEED), n_boot=N_BOOT_TEST)
    d0 = draws[0]
    single = hubert_probe.boot({"bttr": d0["s"]["bttr"]}, d0["y"], d0["g"], ref="bttr", n=N_BOOT_TEST)["bttr"]
    mean, lo, hi = res["bttr"]
    assert abs(mean - single[0]) < 1e-12
    assert abs(lo - single[1]) < 1e-12
    assert abs(hi - single[2]) < 1e-12


def test_rerun_same_seed_identical_csv(tmp_path, monkeypatch):
    for src in [src for src, _, _ in pac.jobs()]:
        np.savez(tmp_path / src, **_archive("signal", seed=3))
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(pac, "N_BOOT", 100)
    out = tmp_path / "out.csv"
    pac.main(["--out", str(out)])
    first = out.read_bytes()
    pac.main(["--out", str(out)])
    assert out.read_bytes() == first
    assert first.decode().splitlines()[0] == f"# written by: python -m experiments.pooled_auroc_ci --out {out}"
    df = pd.read_csv(out, comment="#")
    assert list(df.columns) == ["cohort", "method", "checkpoint", "mean_auroc", "ci_lo", "ci_hi",
                                "excludes_chance", "n_resamples", "n_redrawn"]
    # 7 benchmark methods + 2 probes for each of base and large + 4 ablation arms, per cohort
    assert len(df) == 2 * (7 + 2 + 2 + 4)
    assert set(df.loc[df.method.isin(["hubert", "hubert_tuned"]), "checkpoint"]) == {
        "hubert-ecg-small", "hubert-ecg-base", "hubert-ecg-large"}
    assert set(df.loc[~df.method.isin(["hubert", "hubert_tuned"]), "checkpoint"]) == {"none"}
    assert (df.n_resamples == 100).all()


def test_p_boot_floor_and_identical():
    assert pp.boot_p(np.full(pp.N_BOOT, 0.1)) == (0.001, True)
    assert pp.boot_p(np.full(pp.N_BOOT, -0.1)) == (0.001, True)
    assert pp.boot_p(np.zeros(pp.N_BOOT)) == (1.0, False)
    # one resample at zero and the rest positive: share <= 0 is 1 / N_BOOT, p = 2 / N_BOOT, not at the floor
    v = np.full(pp.N_BOOT, 0.1); v[0] = 0.0
    assert pp.boot_p(v) == (2.0 / pp.N_BOOT, False)

    z = _archive("signal", seed=4)
    for k in list(z):
        if k.endswith("|b"):
            # constant scores: AUROC 0.5 on every resample, so a - b = AUROC(a) - 0.5 > 0 on every resample
            z[k] = np.zeros_like(z[k])
    for key, _ in COHORTS:
        for s in range(N_DRAWS):
            z[f"{key}|{s}|a2"] = z[f"{key}|{s}|a"].copy()
    contrasts = {"pos": ("a", "b"), "same": ("a", "a2")}
    rows = pp.pooled(z, contrasts, "contrast", np.random.default_rng(0), n_boot=N_BOOT_TEST)
    by = {(r["cohort"], r["contrast"]): r for r in rows}
    for _, tag in COHORTS:
        assert set(by[(tag, "pos")]) == {"cohort", "contrast", "mean_delta", "ci_lo", "ci_hi", "frac_positive",
                                         "p_boot", "p_boot_at_floor"}
        assert by[(tag, "pos")]["frac_positive"] == 1.0
        assert by[(tag, "pos")]["p_boot"] == round(2.0 / N_BOOT_TEST, 4)
        assert by[(tag, "pos")]["p_boot_at_floor"] is True
        assert by[(tag, "same")]["p_boot"] == 1.0
        assert by[(tag, "same")]["p_boot_at_floor"] is False


@pytest.mark.parametrize("checkpoint", [hubert_probe.DEFAULT_CHECKPOINT, "Edoardo-Coppola/hubert-ecg-base",
                                        "Edoardo-Coppola/hubert-ecg-large"])
def test_existing_columns_reproduced(tmp_path, monkeypatch, checkpoint):
    if checkpoint == hubert_probe.DEFAULT_CHECKPOINT:
        pairs = (("benchmark_draws_r3_scores.npz", "pooled_paired.csv"),
                 ("matched_ablation_scores.npz", "pooled_paired_alignment.csv"))
    else:
        pairs = ((hubert_probe.checkpoint_file("benchmark_draws_r3_scores.npz", checkpoint),
                  hubert_probe.checkpoint_file("pooled_paired.csv", checkpoint)),)
    for src, _ in pairs:
        shutil.copy(RESULTS / src, tmp_path / src)
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    pp.main(["--checkpoint", checkpoint])
    for _, dst in pairs:
        old = pd.read_csv(FIXTURES / dst, dtype=str)
        assert len(old.columns) == 6
        new = pd.read_csv(tmp_path / dst, dtype=str)
        assert list(new.columns) == list(old.columns) + ["p_boot", "p_boot_at_floor"]
        pd.testing.assert_frame_equal(new[list(old.columns)], old)
        print(f"\n{dst}: every value of the {len(old.columns)} columns of tests/fixtures/{dst} reproduced "
              f"({len(old)} rows)")
        print(new.to_string(index=False))


def test_coverage_script_tiny(tmp_path, capsys):
    z = np.load(RESULTS / pcc.SOURCE)
    draws = pcc.real_draws(z, "afib")
    assert len(draws) == N_DRAWS
    for s, d in enumerate(draws):
        assert np.array_equal(d["y"], z[f"afib|{s}|y"]) and np.array_equal(d["g"], z[f"afib|{s}|patient"])
        assert int(d["y"].sum()) == 42 and len(np.unique(d["g"][d["y"] == 1])) == 37
    rho, kappa = pcc.fixture_parameters(z, "afib")
    assert 0.5 < rho < 1 and 0 < kappa < 1
    nd = pcc.null_scores(draws, np.random.default_rng(0), rho, kappa)
    for d, n in zip(draws, nd):
        assert np.array_equal(d["y"], n["y"]) and np.array_equal(d["g"], n["g"])
    # a positive record keeps its fixed component: its scores correlate across draws
    first = np.array([d["s"]["a"][:42] for d in nd])
    assert np.corrcoef(first[0], first[1])[0, 1] > 0.3
    # the two intervals are those of pooled_auc and of pooled()'s percentiles on the same resamples
    (alo, ahi), (dlo, dhi) = pcc.intervals(nd, np.random.default_rng(5), 100)
    res, _ = pac.pooled_auc(nd, ("a",), np.random.default_rng(5), 100)
    assert (alo, ahi) == pytest.approx(res["a"][1:], abs=1e-12)
    rs, _ = pp.patient_resamples(nd, np.random.default_rng(5), 100)
    v = [pp._mean_diff(nd, idx, {"d": ("a", "b")})["d"] for idx in rs]
    assert (dlo, dhi) == pytest.approx(tuple(np.percentile(v, [2.5, 97.5])), abs=1e-12)

    out = tmp_path / "cov.csv"
    pcc.main(["--replicates", "3", "--n-boot", "50", "--jobs", "1", "--out", str(out)])
    printed = capsys.readouterr().out
    lines = out.read_text().splitlines()
    assert lines[0] == f"# written by: python -m experiments.pooled_ci_coverage --replicates 3 --n-boot 50 --jobs 1 --out {out}"
    df = pd.read_csv(out, comment="#")
    miss = ["n_miss", "n_miss_below", "n_miss_above", "miss_share", "miss_ci_lo", "miss_ci_hi"]
    assert list(df.columns) == (["cohort", "n_pos_patients", "n_pos_records", "n_patients", "n_draws", "rho", "kappa",
                                 "n_replicates", "n_boot"] + [f"auc_{c}" for c in miss] + [f"diff_{c}" for c in miss]
                                + ["nominal_miss"])
    assert list(df.n_pos_patients) == [37, 44] and list(df.n_replicates) == [3, 3]
    for pre in ("auc", "diff"):
        assert (df[f"{pre}_n_miss"] == df[f"{pre}_n_miss_below"] + df[f"{pre}_n_miss_above"]).all()
    assert "share" in printed
    print(printed)
