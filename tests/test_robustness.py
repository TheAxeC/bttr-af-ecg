"""The perturbations and the error analysis of experiments/robustness.py.

Run from code/:  python3 -m pytest -q tests/test_robustness.py

Checks, on synthetic records (no PTB-XL read):
  - alignment_shift 0, an infinite SNR, wander 0 and scale 0 give the tensor of
    preprocess.build_tensor(mode="median_beat") exactly, at every draw seed 0 to 9, and
    final_eval.oof gives the same BTTR and linear scores on it;
  - an alignment shift of j samples shifts a synthetic beat by at most j samples and keeps its length;
    every shift in [-j, j] is drawn;
  - noise at 20, 10 and 5 dB gives a measured SNR within 0.5 dB on a long synthetic signal;
  - the Youden threshold of a constructed score vector equals the hand-computed one, and
    FP + FN + TP + TN equals the record count;
  - a record's perturbed beat depends on that record and the draw seed alone (the same in
    any list order or subset, so training and test rows are perturbed alike), and a rerun
    gives identical tensors;
  - two draw seeds give different realisations for the same record at a non-null level,
    and the same draw seed gives the same;
  - pooled_delta redraws and counts a resample that would leave a draw with one class,
    with a stand-in generator that scripts the patient draws.
"""
from __future__ import annotations

import numpy as np
import pytest

from core import preprocess as pp
from core.data import Recording
from experiments import final_eval
from experiments import robustness as rb

FS = 100


def _synthetic_signal(rng, amp_t=0.3, rr=80, n=1000, leads=12):
    """A 10 s 12-lead ECG-like strip at 100 Hz: an R spike every rr samples, a T wave, a P wave, small noise."""
    t = np.arange(n)
    x = np.zeros(n)
    for p in range(40, n - 40, rr):
        x += np.exp(-0.5 * ((t - p) / 1.5) ** 2)
        x += amp_t * np.exp(-0.5 * ((t - p - 25) / 5.0) ** 2)
        x += 0.1 * np.exp(-0.5 * ((t - p + 15) / 3.0) ** 2)
    gains = np.linspace(0.5, 1.5, leads)
    return (x[:, None] * gains[None, :] + 0.01 * rng.standard_normal((n, leads))).astype(np.float32)


def _records(n=40, seed=0):
    rng = np.random.default_rng(seed)
    recs = []
    for i in range(n):
        lab = i % 4 == 0
        sig = _synthetic_signal(rng, amp_t=0.6 if lab else 0.3, rr=int(rng.integers(70, 95)))
        recs.append(Recording(sig, FS, int(lab), "afsr", str(i // 2), str(1000 + i)))
    return recs


@pytest.fixture(scope="module")
def recs():
    return _records()


def test_null_levels_give_the_unperturbed_tensor_exactly(recs):
    ref = pp.build_tensor(recs, mode="median_beat")
    assert ref.shape == (len(recs), 65, 12)
    for draw_seed in range(10):
        for kind in rb.KINDS:
            T = rb.perturbed_tensor(recs, kind, rb.NULL_LEVEL[kind], draw_seed)
            assert T.dtype == ref.dtype
            assert np.array_equal(T, ref), (kind, draw_seed)
        assert np.array_equal(rb.perturbed_tensor(recs, None, None, draw_seed), ref)


def test_null_levels_give_the_unperturbed_scores_exactly(recs):
    y = np.array([r.label for r in recs]); g = np.array([r.patient_id for r in recs])
    ref = pp.build_tensor(recs, mode="median_beat")
    for model in rb.MODELS:
        s_ref = final_eval.oof(model, recs, ref, None, y, g, fold_seed=0)
        for kind in rb.KINDS:
            T = rb.perturbed_tensor(recs, kind, rb.NULL_LEVEL[kind], 3)
            s = final_eval.oof(model, recs, T, None, y, g, fold_seed=0)
            assert np.array_equal(s, s_ref), (model, kind)


def test_alignment_shift_shifts_by_at_most_j_and_keeps_length():
    rng = np.random.default_rng(1)
    full = pp.clean(_synthetic_signal(rng, rr=80), FS, decimate_factor=1)
    base = rb.median_beat(full, FS, 0)
    assert base.shape == (65, 12)
    # a shifted alignment point moves the beat by exactly the shift
    for s in range(-3, 4):
        mb = rb.median_beat(full, FS, s)
        assert mb.shape == base.shape
        lo, hi = max(0, s), min(65, 65 + s)
        assert np.allclose(mb[lo - s:hi - s], base[lo:hi], atol=1e-2), s
    for j in (1, 2, 3):
        drawn = {rb.draw_shift(np.random.default_rng(k), j) for k in range(400)}
        assert drawn == set(range(-j, j + 1)), (j, drawn)
        for k in range(30):
            mb = rb.perturbed_beat(full, FS, "alignment_shift", j, np.random.default_rng(k))
            assert mb.shape == base.shape
            s = rb.draw_shift(np.random.default_rng(k), j)
            assert abs(s) <= j
            assert np.array_equal(mb, rb.median_beat(full, FS, s))


def test_noise_snr_is_within_half_a_db():
    rng = np.random.default_rng(2)
    t = np.arange(200_000) / FS
    x = np.column_stack([np.sin(2 * np.pi * 1.1 * t), 0.3 * np.sin(2 * np.pi * 7.0 * t) + 0.1, 2.0 * np.cos(2 * np.pi * 0.5 * t)])
    power = np.mean(x ** 2, axis=0)
    for snr in (20.0, 10.0, 5.0):
        noise = rb.add_noise(x, snr, rng) - x
        measured = 10 * np.log10(power / np.mean(noise ** 2, axis=0))
        assert np.all(np.abs(measured - snr) < 0.5), (snr, measured)
    assert np.array_equal(rb.add_noise(x, float("inf"), rng), x)


def test_youden_threshold_and_confusion_counts():
    y = np.array([0, 0, 0, 1, 1, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    # by hand: J(0.8)=0.25, J(0.7)=0.5, J(0.6)=0.25, J(0.5)=0.5, J(0.4)=0.75, J(0.3)=0.5, J(0.2)=0.25, J(0.1)=0
    thr = rb.youden_threshold(y, s)
    assert thr == pytest.approx(0.4)
    grp = rb.confusion_groups(y, s, thr)
    counts = {k: int((grp == k).sum()) for k in ("TP", "FP", "TN", "FN")}
    assert counts == {"TP": 4, "FP": 1, "TN": 3, "FN": 0}
    assert sum(counts.values()) == len(y)
    rng = np.random.default_rng(3)
    y2 = rng.integers(0, 2, 200); s2 = rng.standard_normal(200) + y2
    grp2 = rb.confusion_groups(y2, s2, rb.youden_threshold(y2, s2))
    assert sum(int((grp2 == k).sum()) for k in ("TP", "FP", "TN", "FN")) == len(y2)


def test_perturbation_depends_on_the_record_alone_and_reruns_identically(recs):
    for kind in rb.KINDS:
        level = rb.LEVELS[kind][-1]
        T = rb.perturbed_tensor(recs, kind, level, 0)
        assert np.array_equal(T, rb.perturbed_tensor(recs, kind, level, 0)), kind
        rev = rb.perturbed_tensor(recs[::-1], kind, level, 0)
        assert np.array_equal(rev[::-1], T), kind
        sub = rb.perturbed_tensor(recs[5:12], kind, level, 0)
        assert np.array_equal(sub, T[5:12]), kind
        assert not np.array_equal(T, pp.build_tensor(recs, mode="median_beat")), kind


def test_error_tables_count_every_record_and_leave_coded_ages_out_of_the_mean():
    import pandas as pd
    y = np.array([0, 0, 0, 1, 1, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    thr = rb.youden_threshold(y, s)
    grp = rb.confusion_groups(y, s, thr)
    attrs = pd.DataFrame({"ecg_id": range(1, 9), "patient_id": [str(i) for i in range(8)], "label": y,
                          "age": [60, 70, 300, 50, 55, 300, 65, 75], "sex": [0, 1] * 4, "heart_rate": 70.0,
                          "device": "CS-12", "DIG": 0, "LNGQT": 0, "PAC": 0, "LPR": 0, "ST-T": [1, 0] * 4})
    rows, err = rb.error_tables("x", attrs, s, grp, thr, "cmd")
    t = pd.DataFrame(rows)
    rec = t[t.attribute == "records"].set_index("group")["count"]
    assert rec.sum() == len(y) and rec["FP"] == 1 and rec["FN"] == 0
    tn = t[t.group == "TN"].set_index("attribute")
    assert tn.loc["age_over_89", "count"] == 1          # ecg 3 (age 300) is a true negative
    assert tn.loc["age", "mean"] == pytest.approx(65.0)  # ages 60 and 70; 300 left out
    assert list(err.error) == ["FP"] and list(err.ecg_id) == [6]


def test_draw_seeds_give_their_own_realisations(recs):
    for kind in rb.KINDS:
        level = rb.LEVELS[kind][-1]
        a = rb.perturbed_tensor(recs, kind, level, 0)
        b = rb.perturbed_tensor(recs, kind, level, 1)
        assert np.array_equal(a, rb.perturbed_tensor(recs, kind, level, 0)), kind
        differ = [not np.array_equal(a[i], b[i]) for i in range(len(recs))]
        assert all(differ) if kind != "alignment_shift" else sum(differ) >= len(recs) // 2, (kind, sum(differ))
        r0 = rb.record_rng(recs[0].record_id, kind, level, 0).random(4)
        assert np.array_equal(r0, rb.record_rng(recs[0].record_id, kind, level, 0).random(4))
        assert not np.array_equal(r0, rb.record_rng(recs[0].record_id, kind, level, 1).random(4))


class _ScriptedRng:
    """Stand-in generator: choice returns the scripted patient draws in turn."""

    def __init__(self, script):
        self.script = list(script)

    def choice(self, patients, size, replace=True):
        out = np.array(self.script.pop(0))
        assert len(out) == size and set(out) <= set(patients)
        return out


def test_pooled_delta_redraws_and_counts_a_single_class_resample():
    # two draws over patients a (positive) and b, c (negative), one record each
    g = np.array(["a", "b", "c"]); y = np.array([1, 0, 0])
    draws = [{"y": y, "g": g, "s": {"m1": np.array([0.9, 0.1, 0.2]), "m0": np.array([0.5, 0.6, 0.1])}},
             {"y": y, "g": g, "s": {"m1": np.array([0.8, 0.3, 0.1]), "m0": np.array([0.2, 0.6, 0.7])}}]
    script = [["b", "c", "c"],           # negatives only: redrawn
              ["a", "b", "c"], ["a", "a", "b"], ["a", "c", "c"]]
    out, redrawn = rb.pooled_delta(draws, {"d": ("m1", "m0")}, _ScriptedRng(script), n_boot=3)
    assert redrawn == 1
    pt, lo, hi, frac = out["d"]
    # point: draw 1 AUROC m1 1.0, m0 0.5; draw 2 m1 1.0, m0 0.0 -> mean difference 0.75
    assert pt == pytest.approx(0.75)
    assert lo <= hi and 0.0 <= frac <= 1.0
