"""An exception inside a method's evaluation stops the driver instead of dropping the method.

Run from code/:  python3 -m pytest -q tests/test_fail_loud.py

core.evaluate.evaluate_method is replaced through monkeypatch by a stand-in that raises
Boom, and the data loading by stand-ins that read no PTB-XL file, so no project code is
changed and no model is fitted:
  - experiments.harden_afsr.run_config raises Boom, and with a stand-in that returns an
    AUROC every method's mean rests on all N_SEEDS draws;
  - experiments.run main raises Boom from the main table, before results_detect.csv is
    written;
  - experiments.run main with --learning-curve raises Boom from the learning curve after
    writing the main table, before learning_curve_detect.csv is written;
  - experiments.nested_afsr main, with stand-ins for the cohort, the records, the tensor
    and the two out-of-fold fits, writes nested_afsr.csv with the columns of its docstring
    (p_boot and p_boot_at_floor, no Wilcoxon column) and a p_boot equal to
    nested_afsr.paired_p_boot on the same out-of-fold draws;
  - nested_afsr.paired_p_boot equals the p_boot of pooled_paired.pooled on the same draws,
    gives 2 / N_BOOT with p_boot_at_floor True when every resample difference is positive,
    and raises ValueError on a NaN score;
  - nested_afsr.oof_draw raises ValueError when a model's out-of-fold records are not in
    the outer test-row order record by record: two records of the same label swapped in
    one model's (row index, scores), with the labels unchanged, raise; so do labels that
    are not the labels of their records.
Every file is written to pytest's tmp_path, never to the project's results/.
"""
from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from core import config
from core import evaluate as ev
from experiments import harden_afsr, nested_afsr, pooled_paired, run


class Boom(Exception):
    """The exception the stand-in evaluate_method raises."""


def _fake_recs(n=8):
    return [SimpleNamespace(label=i % 2, patient_id=f"p{i}", record_id=str(i)) for i in range(n)]


def _raise(*args, **kwargs):
    raise Boom("raised inside evaluate_method")


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    """Globals the drivers set are restored, results go to tmp_path, no PTB-XL file is read."""
    monkeypatch.setattr(config, "TENSORISATION", config.TENSORISATION)
    monkeypatch.setattr(config, "BTTR_NFACTOR", config.BTTR_NFACTOR)
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(harden_afsr, "_build_recs", lambda pos, healthy, seed: _fake_recs())
    monkeypatch.setattr(harden_afsr.pp, "build_tensor", lambda recs, *a, **k: np.zeros((len(recs), 4, 12)))
    monkeypatch.setattr(run.datamod, "load_detection", lambda **k: _fake_recs())
    return tmp_path


def test_run_config_stops_on_exception(isolated, monkeypatch):
    monkeypatch.setattr(ev, "evaluate_method", _raise)
    with pytest.raises(Boom):
        harden_afsr.run_config(None, None, "median_beat", 8)


def test_run_config_keeps_every_draw(isolated, monkeypatch):
    calls = []

    def ok(method, recs, y, groups, seed=0, **k):
        calls.append((method, seed))
        return {"auroc": 0.5 + 0.01 * seed}

    monkeypatch.setattr(ev, "evaluate_method", ok)
    res = harden_afsr.run_config(None, None, "median_beat", 8)
    assert set(res) == {"bttr", "clinical_lr", "cp_surrogate"}
    for m, (mu, sd, v) in res.items():
        assert len(v) == harden_afsr.N_SEEDS, f"{m}: {len(v)} draws"
        assert mu == pytest.approx(np.mean([0.5 + 0.01 * s for s in range(harden_afsr.N_SEEDS)]))
    assert len(calls) == 3 * harden_afsr.N_SEEDS


def test_run_main_table_stops_on_exception(isolated, monkeypatch):
    monkeypatch.setattr(ev, "evaluate_method", _raise)
    monkeypatch.setattr(sys, "argv", ["run.py", "--task", "detect"])
    with pytest.raises(Boom):
        run.main()
    assert not (isolated / "results_detect.csv").exists()


def test_run_learning_curve_stops_on_exception(isolated, monkeypatch):
    # the main table calls without frac and succeeds; the learning curve passes frac and raises
    def evaluate(method, recs, y, groups, seed=0, tensor=None, **k):
        if "frac" in k:
            raise Boom("raised inside the learning curve")
        return {"method": method, "frac": 1.0, "auroc": 0.6, "ci_lo": 0.5, "ci_hi": 0.7, "auprc": 0.5}

    monkeypatch.setattr(ev, "evaluate_method", evaluate)
    monkeypatch.setattr(sys, "argv", ["run.py", "--task", "detect", "--learning-curve"])
    with pytest.raises(Boom):
        run.main()
    assert (isolated / "results_detect.csv").exists()
    assert not (isolated / "learning_curve_detect.csv").exists()


def _nested_recs(seed, n_ctrl=15):
    """Records of one nested_afsr draw: 5 positive patients shared by every seed, n_ctrl
    control patients drawn per seed from a pool of 40."""
    rng = np.random.default_rng(100 + seed)
    ctrl = rng.choice(np.arange(100, 140), n_ctrl, replace=False)
    return ([SimpleNamespace(label=1, patient_id=f"p{i}") for i in range(5)]
            + [SimpleNamespace(label=0, patient_id=f"p{c}") for c in ctrl])


def _nested_oof(signal):
    """Stand-in for _bttr_oof / _clinical_oof: (labels, scores) in the outer test-row order,
    and with return_index=True also the row indices; scores = signal * label + noise fixed
    per patient."""
    def oof(_x, y, groups, seed, return_index=False):
        idx = nested_afsr._outer_test_order(y, groups, seed)
        noise = np.array([(int(g[1:]) * 7919 % 101) / 101.0 for g in groups])
        out = (y[idx], (signal * y + noise)[idx])
        return out + (idx,) if return_index else out
    return oof


def _nested_draws(signal_b, signal_c, n_seeds=10):
    draws = []
    for seed in range(n_seeds):
        recs = _nested_recs(seed)
        y = np.array([r.label for r in recs]); g = np.array([r.patient_id for r in recs])
        b_oof = _nested_oof(signal_b)(None, y, g, seed, return_index=True)
        c_oof = _nested_oof(signal_c)(None, y, g, seed, return_index=True)
        draws.append(nested_afsr.oof_draw(y, g, seed, b_oof, c_oof))
    return draws


def test_nested_main_writes_p_boot(isolated, monkeypatch):
    monkeypatch.setattr(nested_afsr, "load_db", lambda: None)
    monkeypatch.setattr(nested_afsr, "_afsr_frames", lambda db, flutter: (list(range(5)), None))
    monkeypatch.setattr(nested_afsr, "_build_recs", lambda pos, healthy, seed: _nested_recs(seed))
    monkeypatch.setattr(nested_afsr, "_bttr_oof", _nested_oof(0.3))
    monkeypatch.setattr(nested_afsr, "_clinical_oof", _nested_oof(0.1))
    nested_afsr.main()
    out = isolated / "nested_afsr.csv"
    df = pd.read_csv(out)
    assert list(df.columns) == ["cohort", "n_pos", "bttr_mean", "bttr_std", "clinical_mean", "clinical_std",
                                "delta_mean", "delta_min", "p_boot", "p_boot_at_floor", "n_resamples", "n_redrawn"]
    assert list(df.cohort) == ["AFIB", "AFIB+AFLT"]
    p, at_floor, redrawn = nested_afsr.paired_p_boot(_nested_draws(0.3, 0.1),
                                                     np.random.default_rng(pooled_paired.SEED))
    for _, r in df.iterrows():
        assert r.p_boot == round(p, 4) and bool(r.p_boot_at_floor) is at_floor
        assert r.n_resamples == pooled_paired.N_BOOT and r.n_redrawn == redrawn


def test_nested_paired_p_boot_matches_pooled_and_floor():
    draws = _nested_draws(0.3, 0.1)
    z = {}
    for key, _ in pooled_paired.COHORTS:
        for s, d in enumerate(draws):
            z[f"{key}|{s}|y"], z[f"{key}|{s}|patient"] = d["y"], d["g"]
            z[f"{key}|{s}|bttr"], z[f"{key}|{s}|clinical"] = d["s"]["bttr"], d["s"]["clinical"]
    row = pooled_paired.pooled(z, {"clinical": ("bttr", "clinical")}, "baseline", np.random.default_rng(0),
                               n_draws=len(draws), n_boot=300)[0]
    p, at_floor, _ = nested_afsr.paired_p_boot(draws, np.random.default_rng(0), n_boot=300)
    assert row["p_boot"] == round(p, 4) and row["p_boot_at_floor"] is at_floor
    # BTTR scores the labels with a margin above every noise value, clinical scores noise only
    p, at_floor, _ = nested_afsr.paired_p_boot(_nested_draws(2.0, 0.0), np.random.default_rng(0), n_boot=300)
    assert (p, at_floor) == (2.0 / 300, True)
    bad = _nested_draws(0.3, 0.1)
    bad[3]["s"]["clinical"] = np.where(np.arange(len(bad[3]["y"])) == 2, np.nan, bad[3]["s"]["clinical"])
    with pytest.raises(ValueError):
        nested_afsr.paired_p_boot(bad, np.random.default_rng(0), n_boot=50)


def test_nested_oof_draw_raises_on_wrong_order():
    recs = _nested_recs(0)
    y = np.array([r.label for r in recs]); g = np.array([r.patient_id for r in recs])
    b_oof = _nested_oof(0.3)(None, y, g, 0, return_index=True)
    c_oof = _nested_oof(0.1)(None, y, g, 0, return_index=True)
    assert nested_afsr.oof_draw(y, g, 0, b_oof, c_oof)["y"].tolist() == b_oof[0].tolist()
    # two controls swapped in the clinical rows (row index and score together): labels unchanged
    cy, cs, ci = (a.copy() for a in c_oof)
    i, j = np.flatnonzero(cy == 0)[:2]
    ci[[i, j]] = ci[[j, i]]; cs[[i, j]] = cs[[j, i]]
    assert np.array_equal(cy, c_oof[0])
    with pytest.raises(ValueError, match="records are not in the outer test-row order"):
        nested_afsr.oof_draw(y, g, 0, b_oof, (cy, cs, ci))
    # labels that are not the labels of their records
    with pytest.raises(ValueError, match="labels are not the labels"):
        nested_afsr.oof_draw(y, g, 0, b_oof, (1 - c_oof[0], c_oof[1], c_oof[2]))
