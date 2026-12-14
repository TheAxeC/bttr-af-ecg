"""Small local test of experiments/confounders.py.

Run from code/:  python3 -m pytest -q tests/test_confounders.py

- On a synthetic metadata frame: one positive whose patient has an AF record ten days
  before it, one whose AF record is an hour before it on the same date, one whose only
  AF record is after it, one whose AF record is an hour after it on the same date; the
  earlier-AF count is 2 and restriction A drops exactly those.
- On PTB-XL: the earlier-AF sets are AFIB {5238, 6458, 7274, 19592, 19641} and
  AFIB+AFLT those plus {26, 28}.
- one_per_patient_first keeps each patient's earliest positive record (ties to the lower
  ecg_id); one_per_patient_nearest keeps the record nearest before its AF event, ties to
  the lowest ecg_id.
- The per-patient group rows count a patient with two records once.
- Fisher's exact test on a hand-built 2 x 2 table equals scipy.stats.fisher_exact and the
  hand-computed hypergeometric p; the BH adjustment equals statsmodels' and a
  hand-computed one on four values.
- On PTB-XL (skipped when ptbxl_database.csv is absent): in each of the ten draws of
  both restricted cohorts of both cohorts, no control is drawn twice and no control
  patient is a positive patient.
- A --out-dir run that scores the HuBERT probe leaves the md5 of every file in results/
  unchanged and writes the embedding cache under the out-dir.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest
from scipy.stats import fisher_exact

from core import config
from experiments import confounders as cf
from experiments.harden_afsr import N_SEEDS, _afsr_frames, match_controls


def _rec(ecg_id, patient_id, when, codes, sex=0, age=60.0):
    return {"ecg_id": ecg_id, "patient_id": patient_id, "recording_date": pd.Timestamp(when),
            "codes": set(codes), "sex": sex, "age": age, "device": "CS-12"}


@pytest.fixture
def synthetic_db():
    rows = [
        # patient 1: AF record ten days before the positive SR record 11
        _rec(10, 1, "2000-01-01 09:00", {"AFIB"}), _rec(11, 1, "2000-01-11 09:00", {"SR"}),
        _rec(12, 1, "2000-01-16 09:00", {"AFIB"}),
        # patient 2: AF record an hour before the positive 21, on the same date
        _rec(20, 2, "2000-04-10 08:00", {"AFLT"}), _rec(21, 2, "2000-04-10 09:00", {"SR"}),
        _rec(22, 2, "2000-04-15 09:00", {"AFIB"}),
        # patient 3: the only AF record follows the positive 31
        _rec(31, 3, "2000-07-01 09:00", {"SR"}), _rec(32, 3, "2000-07-11 09:00", {"AFIB"}),
        # patient 5: two positives; 52 is nearer to the AF record 53
        _rec(51, 5, "2000-10-01 09:00", {"SR"}), _rec(52, 5, "2000-10-20 09:00", {"SR"}),
        _rec(53, 5, "2000-10-25 09:00", {"AFIB"}),
        # patient 6: two positives at the same time; the lower ecg_id 61 is kept
        _rec(61, 6, "2001-01-01 09:00", {"SR"}), _rec(62, 6, "2001-01-01 09:00", {"SR"}),
        _rec(63, 6, "2001-01-06 09:00", {"AFIB"}),
        # patient 7: the AF record 72 is an hour after the positive 71, on the same date
        _rec(71, 7, "2001-03-01 09:00", {"SR"}), _rec(72, 7, "2001-03-01 10:00", {"AFIB"}),
    ]
    rows += [_rec(100 + i, 100 + i, "2001-06-01 09:00", {"SR"}, age=50.0 + i) for i in range(30)]
    return pd.DataFrame(rows)


def test_earlier_af_count_and_restriction_a(synthetic_db):
    pos, _ = _afsr_frames(synthetic_db, include_flutter=False)
    assert set(pos.ecg_id) == {11, 21, 31, 51, 52, 61, 62, 71}
    prior = cf.prior_af_ids(pos, synthetic_db)
    assert prior == {11, 21}
    assert len(prior) == 2
    a = cf.restrict_prior_af(pos, synthetic_db)
    assert set(pos.ecg_id) - set(a.ecg_id) == {11, 21}


def test_one_per_patient_first_and_nearest(synthetic_db):
    pos, _ = _afsr_frames(synthetic_db, include_flutter=False)
    first = cf.restricted("one_per_patient_first", pos, synthetic_db, False)
    nearest = cf.restricted("one_per_patient_nearest", pos, synthetic_db, False)
    for b in (first, nearest):
        assert b.patient_id.is_unique
        assert set(b.patient_id) == set(pos.patient_id)
    assert set(first.ecg_id) == {11, 21, 31, 51, 61, 71}
    assert set(nearest.ecg_id) == {11, 21, 31, 52, 61, 71}


def test_group_rows_per_patient_count_each_patient_once():
    pos = pd.DataFrame([_rec(1, 1, "2000-01-01 09:00", {"SR", "NDT"}), _rec(2, 1, "2000-02-01 09:00", {"SR", "NDT"}),
                        _rec(3, 2, "2000-03-01 09:00", {"SR"})])
    ctrl = pd.DataFrame([_rec(10 + i, 10 + i, "2000-01-01 09:00", {"SR", "NDT"} if i == 0 else {"SR"})
                         for i in range(6)])
    rec = cf.group_rows(pos, ctrl, ["NDT"], {"NDT"}, "t", "record").set_index("variable")
    pat = cf.group_rows(pos, ctrl, ["NDT"], {"NDT"}, "t", "patient").set_index("variable")
    assert (rec.loc["NDT", "n_pos"], rec.loc["NDT", "count_pos"]) == (3, 2)
    assert (pat.loc["NDT", "n_pos"], pat.loc["NDT", "count_pos"]) == (2, 1)
    assert (pat.loc["NDT", "n_ctrl"], pat.loc["NDT", "count_ctrl"]) == (6, 1)
    assert pat.loc["CS-12", "count_pos"] == 2
    assert pat.loc["recording_date", "n_pos"] == 2
    assert set(pat.unit) == {"patient"} and set(rec.unit) == {"record"}


def test_fisher_matches_scipy_and_hand():
    has_pos = pd.Series([True, True, True, False])
    has_ctrl = pd.Series([True, False, False, False])
    row = cf.fisher_row("X", "statement", has_pos, has_ctrl)
    assert (row["count_pos"], row["count_ctrl"]) == (3, 1)
    # hypergeometric with margins 4, 4, 4, 4: P(k) = C(4,k) C(4,4-k) / 70 = 1, 16, 36, 16, 1 / 70;
    # the two-sided p of k = 3 sums the tables no more probable: (1 + 16 + 16 + 1) / 70
    assert row["p"] == pytest.approx(34 / 70, abs=1e-12)
    assert row["p"] == pytest.approx(fisher_exact([[3, 1], [1, 3]])[1], abs=1e-12)


def test_bh_matches_statsmodels_and_hand():
    from statsmodels.stats.multitest import multipletests
    p = np.array([0.01, 0.04, 0.03, 0.20])
    hand = np.array([0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.20])
    assert np.allclose(cf.bh_adjust(p), hand, atol=1e-12)
    assert np.allclose(cf.bh_adjust(p), multipletests(p, method="fdr_bh")[1], atol=1e-12)


@pytest.mark.skipif(not (config.PTBXL_DIR / "ptbxl_database.csv").exists(), reason="PTB-XL metadata absent")
def test_controls_unique_and_never_positive_patients():
    from experiments.harden_afsr import load_db
    db = load_db()
    any_af_pat = set(db[db.codes.apply(lambda k: bool(k & {"AFIB", "AFLT"}))].patient_id)
    for inc, _, _ in cf.COHORTS:
        pos, healthy = _afsr_frames(db, inc)
        for name in cf.RESTRICTIONS:
            r = cf.restricted(name, pos, db, inc)
            for seed in range(N_SEEDS):
                ctrl = match_controls(r, healthy, seed)
                assert len(ctrl) == 3 * len(r)
                assert ctrl.ecg_id.is_unique
                assert ctrl.patient_id.is_unique
                assert not set(ctrl.patient_id) & set(r.patient_id)
                assert not set(ctrl.patient_id) & any_af_pat


@pytest.mark.skipif(not (config.PTBXL_DIR / "ptbxl_database.csv").exists(), reason="PTB-XL metadata absent")
def test_earlier_af_sets_on_ptbxl():
    from experiments.harden_afsr import load_db
    db = load_db()
    afib = {5238, 6458, 7274, 19592, 19641}
    for inc, want in ((False, afib), (True, afib | {26, 28})):
        pos, _ = _afsr_frames(db, inc)
        assert cf.prior_af_ids(pos, db) == want


def _md5s(folder):
    return {p.name: hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir()) if p.is_file()}


@pytest.mark.skipif(not (config.PTBXL_DIR / "ptbxl_database.csv").exists(), reason="PTB-XL metadata absent")
def test_out_dir_run_leaves_results_untouched(tmp_path):
    from experiments import hubert_probe
    before = _md5s(config.RESULTS_DIR)
    try:
        cf.main(["--draws", "0", "--methods", "hubert", "--restrictions", "prior_af_excluded",
                 "--checkpoints", hubert_probe.DEFAULT_CHECKPOINT, "--out-dir", str(tmp_path)])
    finally:
        hubert_probe.EMB_CACHE_DIR = None
    assert _md5s(config.RESULTS_DIR) == before
    assert (tmp_path / "hubert_emb.npz").exists()
    for f in ("confounders_counts.csv", "confounders_groups.csv", "confounders_benchmark.csv", "confounders_paired.csv"):
        assert (tmp_path / f).exists()
