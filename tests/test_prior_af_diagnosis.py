"""Small local test of experiments/prior_af_diagnosis.py.

Run from code/:  python3 -m pytest -q tests/test_prior_af_diagnosis.py

- nearest_total reaches the target when a set reaches it, else the nearest total, the
  smaller one on a tie.
- On PTB-XL (skipped when ptbxl_database.csv is absent): the prior-AF removal set of each
  cohort equals confounders.prior_af_ids (AFIB {5238, 6458, 7274, 19592, 19641}, AFIB+AFLT
  those plus {26, 28}); every random removal draws no prior-AF patient, has the stated
  number of patients and the stated record total, and removes every record of its patients.
- Scores held fixed (skipped when results/benchmark_draws_r3_scores.npz is absent): with no
  record removed the value equals the ten-draw mean AUROC of results/benchmark_draws_r3.csv
  for BTTR, the ridge and CP; with a removal it equals roc_auc_score on the remaining rows.
- The refit of one random removal equals the BTTR row of confounders.benchmark_restriction
  run on the same positive set, at the three decimals of confounders_benchmark.csv (draws 0
  and 1 of both cohorts).
- Resume (skipped when the main scores are absent; the refit replaced by a fast stand-in
  that is a function of the positives kept and the draws, run in this process): a run
  stopped after k refits and rerun with the same arguments and output gives the same CSV
  as one uninterrupted run, refits on the rerun only the removals not in the partial file,
  and deletes the partial file once the CSV is written; a partial file whose removal or
  draws differ from the run's stops the run; an unfinished last line is dropped.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from core import config
from experiments import confounders as cf
from experiments import prior_af_diagnosis as pad
from experiments.harden_afsr import N_SEEDS, _afsr_frames
from experiments.hubert_probe import DEFAULT_CHECKPOINT

HAVE_PTBXL = (config.PTBXL_DIR / "ptbxl_database.csv").exists()
SCORES = config.RESULTS_DIR / pad.SCORES_NAME
needs_ptbxl = pytest.mark.skipif(not HAVE_PTBXL, reason="PTB-XL metadata absent")
needs_scores = pytest.mark.skipif(not (HAVE_PTBXL and SCORES.exists()), reason="main scores absent")
EXPECTED_PRIOR = {"afib": {5238, 6458, 7274, 19592, 19641}, "aflt": {5238, 6458, 7274, 19592, 19641, 26, 28}}


def test_nearest_total():
    assert pad.nearest_total([1, 1, 1, 2, 2], 2, 3) == 3
    assert pad.nearest_total([1, 1, 1], 2, 5) == 2          # only 2 reachable
    assert pad.nearest_total([1, 1, 3, 3], 2, 3) == 2       # 2 and 4 tie, the smaller
    assert pad.nearest_total([2, 2, 2, 1], 2, 3) == 3


@pytest.fixture(scope="module")
def db():
    from experiments.harden_afsr import load_db
    return load_db()


@needs_ptbxl
@pytest.mark.parametrize("key", list(pad.COHORT_KEYS))
def test_prior_set_and_random_removals(db, key):
    tag, pos, healthy, prior, prior_pat = pad.cohort_frames(db, key)
    inc = pad.COHORT_KEYS[key][0]
    p2, _ = _afsr_frames(db, inc)
    assert prior == cf.prior_af_ids(p2, db) == EXPECTED_PRIOR[key]
    assert set(pos.ecg_id) - set(cf.restrict_prior_af(pos, db).ecg_id) == prior
    counts = pad.eligible_counts(pos, prior_pat)
    assert not set(counts.index) & prior_pat
    k = len(prior_pat)
    total = pad.nearest_total(counts.to_numpy(), k, len(prior))
    rem = pad.random_removals(counts, k, total, 500, np.random.default_rng(pad.SEED))
    assert len(rem) == 500
    for s in rem:
        assert len(set(s)) == k
        assert not set(s) & prior_pat
        mask = pad.removal_mask(pos, patients=s)
        assert int(mask.sum()) == total
        assert set(pos.patient_id[mask]) == set(s)
        assert not pos.patient_id[~mask].isin(s).any()


@needs_scores
@pytest.mark.parametrize("key", list(pad.COHORT_KEYS))
def test_scores_fixed(db, key):
    tag, pos, healthy, prior, prior_pat = pad.cohort_frames(db, key)
    z = np.load(SCORES)
    u, nneg = pad.fixed_counts(z, key, pos, pad.FIXED_METHODS)
    main = pd.read_csv(config.RESULTS_DIR / f"benchmark_draws_r{pad.NEG_RATIO}.csv")
    counts = pad.eligible_counts(pos, prior_pat)
    total = pad.nearest_total(counts.to_numpy(), len(prior_pat), len(prior))
    s = pad.random_removals(counts, len(prior_pat), total, 1, np.random.default_rng(7))[0]
    mask = pad.removal_mask(pos, patients=s)
    for m in pad.FIXED_METHODS:
        full = pad.fixed_values(u[m], nneg, np.zeros(len(pos), bool))[0]
        ref = main[(main.cohort == tag) & (main.method == m)].auroc
        assert len(ref) == N_SEEDS
        assert abs(full - ref.mean()) < 1e-6                 # the CSV rounds each draw to 6 decimals
        got = pad.fixed_values(u[m], nneg, mask[None, :])[0]
        want = []
        for d in range(N_SEEDS):
            y = z[f"{key}|{d}|y"]; sc = z[f"{key}|{d}|{m}"]
            keep = ~np.concatenate([mask, np.zeros(len(y) - len(pos), bool)])
            want.append(roc_auc_score(y[keep], sc[keep]))
        assert abs(got - np.mean(want)) < 1e-12


@needs_ptbxl
def test_refit_equals_benchmark_restriction(db, monkeypatch):
    draws = [0, 1]
    removed, expected = {}, {}
    for key in pad.COHORT_KEYS:
        tag, pos, healthy, prior, prior_pat = pad.cohort_frames(db, key)
        counts = pad.eligible_counts(pos, prior_pat)
        total = pad.nearest_total(counts.to_numpy(), len(prior_pat), len(prior))
        s = pad.random_removals(counts, len(prior_pat), total, 1, np.random.default_rng(11))[0]
        removed[pad.COHORT_KEYS[key][0]] = s
        expected[tag] = pad.refit_value(tag, key, pos[~pos.patient_id.isin(s)], healthy, draws)

    def same_set(name, pos, db_, include_flutter):
        return pos[~pos.patient_id.isin(removed[include_flutter])]

    monkeypatch.setattr(cf, "restricted", same_set)
    bench, _ = cf.benchmark_restriction("prior_af_excluded", db, ("bttr",), draws, [DEFAULT_CHECKPOINT])
    rows = {b["cohort"]: b["auroc_mean"] for b in bench if b["method"] == "bttr"}
    assert set(rows) == set(expected)
    for tag, v in expected.items():
        assert round(v, 3) == rows[tag], (tag, v, rows[tag])


class _Stop(Exception):
    """Stands in for a run killed after a number of refits."""


def _stand_in(calls, stop_after=None):
    def fit(tag, key, pos, healthy, draws):
        if stop_after is not None and len(calls) >= stop_after:
            raise _Stop()
        calls.append(tuple(sorted(pos.ecg_id)))
        return 0.5 + (sum(int(e) for e in pos.ecg_id) % 997) / 1e4 + 1e-3 * len(draws)
    return fit


RESUME_ARGS = ["--n-fixed", "50", "--n-refit", "6", "--draws", "0", "--cohorts", "afib", "--workers", "0"]


def _rows(path):
    return pd.read_csv(path, comment="#")


@needs_scores
def test_resume_equals_uninterrupted(tmp_path, monkeypatch):
    whole = tmp_path / "whole" / "out.csv"
    calls = []
    monkeypatch.setattr(pad, "refit_value", _stand_in(calls))
    pad.main(RESUME_ARGS + ["--out", str(whole)])
    assert len(calls) == 7                                   # the prior-AF removal and 6 random ones
    assert not pad.partial_path(whole, "afib").exists()

    resumed = tmp_path / "resumed" / "out.csv"
    first = []
    monkeypatch.setattr(pad, "refit_value", _stand_in(first, stop_after=4))
    with pytest.raises(_Stop):
        pad.main(RESUME_ARGS + ["--out", str(resumed)])
    part = pad.partial_path(resumed, "afib")
    saved = pd.read_csv(part)
    assert len(saved) == 4 and list(saved.removal_index) == [-1, 0, 1, 2]
    second = []
    monkeypatch.setattr(pad, "refit_value", _stand_in(second))
    pad.main(RESUME_ARGS + ["--out", str(resumed)])
    assert len(second) == 3 and set(second).isdisjoint(first)
    assert sorted(first + second) == sorted(calls)
    assert not part.exists()
    pd.testing.assert_frame_equal(_rows(whole), _rows(resumed))


@needs_scores
def test_partial_file_mismatch_and_unfinished_line(tmp_path, monkeypatch):
    out = tmp_path / "out.csv"
    part = pad.partial_path(out, "afib")
    monkeypatch.setattr(pad, "refit_value", _stand_in([], stop_after=3))
    with pytest.raises(_Stop):
        pad.main(RESUME_ARGS + ["--out", str(out)])
    good = part.read_text()
    lines = good.splitlines(keepends=True)
    assert len(lines) == 4                                   # header, rows -1, 0, 1

    # a removal whose patients differ from this run's removal of the same index
    f = lines[2].split(",")
    f[2] = "1.0 2.0 3.0 4.0"
    part.write_text("".join(lines[:2]) + ",".join(f) + "".join(lines[3:]))
    monkeypatch.setattr(pad, "refit_value", _stand_in([]))
    with pytest.raises(RuntimeError, match="another run"):
        pad.main(RESUME_ARGS + ["--out", str(out)])

    # the same removals refit on other draws
    part.write_text(good)
    with pytest.raises(RuntimeError, match="draws"):
        pad.main(RESUME_ARGS[:-6] + ["--draws", "1"] + RESUME_ARGS[-4:] + ["--out", str(out)])

    # a run killed while writing a line: the unfinished line is dropped and that removal refit
    part.write_text(good + "afib,2,1")
    calls = []
    monkeypatch.setattr(pad, "refit_value", _stand_in(calls))
    pad.main(RESUME_ARGS + ["--out", str(out)])
    assert len(calls) == 4                                   # removals 2 to 5
    assert not part.exists()
