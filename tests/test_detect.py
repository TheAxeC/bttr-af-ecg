"""The detection context on the 100 Hz median beat (experiments/run.py --lowres --tensorisation).

Run from code/:  python3 -m pytest -q tests/test_detect.py

Checks:
  - output_suffix: '' for the default run, '_100hz_median_beat' for --lowres with the
    median_beat tensorisation;
  - with --lowres and config.TENSORISATION = 'median_beat' (what run.py sets for
    --tensorisation median_beat), the tensor of the 10-per-class sample has shape
    (20, 65, 12) and that of the 150-per-class sample (300, 65, 12), every record at 100 Hz;
  - the record ids, patient ids, labels and their order of the 100 Hz sample equal those
    of the 500 Hz sample for the same per_class (150) and seed (0);
  - run.main without the new flags writes results_detect.csv with today's columns, and
    with --lowres --tensorisation median_beat writes results_detect_100hz_median_beat.csv
    with those columns plus the record count, patient count, rate, tensorisation and
    command, and leaves results_detect.csv unwritten. These two use stand-ins for the data
    loading, the tensor and evaluate_method, so no model is fitted;
  - zero_beat_records: on a synthetic tensor with two all-zero rows (one of them with
    nonzero RR pseudo-leads) it returns those two records; on the 150-per-class, seed-0
    sample at 100 Hz with median_beat it returns one record, 9241, a positive; run.main
    writes the count and the ids to the suffixed CSV.
The data checks read PTB-XL from config.PTBXL_DIR. Every file is written to pytest's
tmp_path, never to the project's results/.
"""
from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from core import config
from core import data as datamod
from core import evaluate as ev
from core import preprocess as pp
from experiments import run

TODAY_COLUMNS = ["task", "method", "frac", "auroc", "ci_lo", "ci_hi", "auprc", "bal_acc", "n", "n_pos"]
EXTRA_COLUMNS = ["n_records", "n_patients", "fs", "tensorisation", "n_zero_beats", "zero_beat_ids", "command"]


def _need_ptbxl():
    assert (config.PTBXL_DIR / "ptbxl_database.csv").is_file(), (
        f"PTB-XL not found at {config.PTBXL_DIR}; set PTBXL_DIR or download PTB-XL 1.0.3 (see README.md, Data)")


def test_output_suffix():
    assert run.DEFAULT_TENSORISATION == "median_beat_rr"
    assert run.output_suffix(False, "median_beat_rr") == ""
    assert run.output_suffix(True, "median_beat") == "_100hz_median_beat"
    assert run.output_suffix(True, "median_beat_rr") == "_100hz"
    assert run.output_suffix(False, "median_beat") == "_median_beat"


@pytest.mark.parametrize("per_class", [10, 150])
def test_lowres_median_beat_shape(per_class, monkeypatch):
    _need_ptbxl()
    monkeypatch.setattr(config, "TENSORISATION", "median_beat")
    recs = datamod.load_detection(per_class=per_class, lowres=True, seed=config.RANDOM_STATE)
    assert {r.fs for r in recs} == {config.LOWRES_FS}
    tensor = pp.build_tensor(recs)
    assert tensor.shape == (2 * per_class, 65, 12)
    assert np.isfinite(tensor).all()


def test_lowres_records_equal_500hz_records():
    _need_ptbxl()
    lo = datamod.load_detection(per_class=150, lowres=True, seed=config.RANDOM_STATE)
    hi = datamod.load_detection(per_class=150, lowres=False, seed=config.RANDOM_STATE)
    key = lambda recs: [(r.record_id, r.patient_id, r.label) for r in recs]
    assert key(lo) == key(hi)
    assert len(lo) == 300 and sum(r.label for r in lo) == 150
    assert {r.fs for r in lo} == {config.LOWRES_FS} and {r.fs for r in hi} == {config.PTBXL_FS}


def _fake_recs(n=8, fs=100):
    return [SimpleNamespace(label=i % 2, patient_id=f"p{i}", record_id=str(i), fs=fs) for i in range(n)]


def _fake_evaluate(method, recs, y, groups, seed=0, tensor=None, **k):
    return {"method": method, "frac": 1.0, "auroc": 0.6, "ci_lo": 0.5, "ci_hi": 0.7,
            "auprc": 0.5, "bal_acc": 0.55, "n": len(y), "n_pos": int(np.sum(y))}


@pytest.fixture
def stubbed(monkeypatch, tmp_path):
    """Globals run.main sets are restored, results go to tmp_path, no PTB-XL file is read."""
    monkeypatch.setattr(config, "TENSORISATION", config.TENSORISATION)
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    seen = {}

    def load(per_class=None, lowres=False, seed=0):
        seen.update(per_class=per_class, lowres=lowres, seed=seed)
        return _fake_recs(fs=100 if lowres else 500)

    monkeypatch.setattr(run.datamod, "load_detection", load)
    monkeypatch.setattr(run.pp, "build_tensor", lambda recs, *a, **k: np.zeros((len(recs), 4, 12)))
    monkeypatch.setattr(ev, "evaluate_method", _fake_evaluate)
    return tmp_path, seen


def test_default_run_keeps_file_and_columns(stubbed, monkeypatch):
    tmp, seen = stubbed
    monkeypatch.setattr(sys, "argv", ["run.py", "--task", "detect", "--per-class", "150"])
    run.main()
    assert sorted(p.name for p in tmp.iterdir()) == ["results_detect.csv"]
    df = pd.read_csv(tmp / "results_detect.csv")
    assert list(df.columns) == TODAY_COLUMNS
    assert list(df.method) == config.METHODS
    assert seen == {"per_class": 150, "lowres": False, "seed": config.RANDOM_STATE}
    assert config.TENSORISATION == "median_beat_rr"


def test_lowres_run_writes_suffixed_file(stubbed, monkeypatch):
    tmp, seen = stubbed
    monkeypatch.setattr(sys, "argv", ["run.py", "--task", "detect", "--per-class", "150",
                                      "--lowres", "--tensorisation", "median_beat"])
    run.main()
    assert sorted(p.name for p in tmp.iterdir()) == ["results_detect_100hz_median_beat.csv"]
    df = pd.read_csv(tmp / "results_detect_100hz_median_beat.csv")
    assert list(df.columns) == TODAY_COLUMNS + EXTRA_COLUMNS
    assert (df.n_records == 8).all() and (df.n_patients == 8).all()
    assert (df.fs.astype(str) == "100").all() and (df.tensorisation == "median_beat").all()
    assert (df.n_zero_beats == 8).all()   # the stand-in tensor is all zeros
    assert (df.zero_beat_ids == ";".join(str(i) for i in range(8))).all()
    assert (df.command == "python -m experiments.run --task detect --per-class 150 "
                          "--lowres --tensorisation median_beat").all()
    assert seen == {"per_class": 150, "lowres": True, "seed": config.RANDOM_STATE}
    assert config.TENSORISATION == "median_beat"


def test_zero_beat_records_synthetic():
    rng = np.random.default_rng(0)
    tensor = rng.normal(size=(6, 65, 15))
    tensor[1, :, :12] = 0.0
    tensor[4, :, :] = 0.0
    ids = ["a", "b", "c", "d", "e", "f"]
    labels = np.array([0, 1, 0, 1, 0, 1])
    assert run.zero_beat_records(tensor, ids, labels) == [("b", 1), ("e", 0)]
    assert run.zero_beat_records(tensor[[0, 2, 3]], ids[:3], labels[:3]) == []


def test_zero_beat_records_lowres_median_beat(monkeypatch):
    _need_ptbxl()
    monkeypatch.setattr(config, "TENSORISATION", "median_beat")
    recs = datamod.load_detection(per_class=150, lowres=True, seed=0)
    tensor = pp.build_tensor(recs)
    zero = run.zero_beat_records(tensor, [r.record_id for r in recs], [r.label for r in recs])
    assert zero == [("9241", 1)]
