"""Small local test of the rate and window parameters of core/preprocess.py and of
experiments/rate_window.py.

Run from code/:  python3 -m pytest -q tests/test_rate_window.py

- With default parameters build_tensor returns the arrays of a copy saved before the
  parameters were added (median_beat, median_beat_rr and window of the seed-0 AFIB draw),
  when RATE_WINDOW_REF names that copy; the explicit defaults give the same arrays.
- At 500 Hz the median beat has 325 samples per lead for the 650 ms window; the 400/400 ms
  window at 100 Hz has 80 (PTB-XL records, skipped when ptbxl_database.csv is absent).
- The R peak sits at the sample the window implies (25 at 100 Hz, 125 at 500 Hz, 40 for the
  400/400 ms window at 100 Hz) on a synthetic 12-lead record of Gaussian R waves, and
  time_axis_seconds is 0 at that sample.
- The notch-free cleaned signal of one 500 Hz record differs from the notched one only in the
  filter: each equals the baseline high-pass, then (only for the notched one) the 50 Hz notch,
  then the wavelet soft-threshold, computed here step by step.
- rate_window.paired_rows on both cohorts equals pooled_paired.pooled on a synthetic archive.
- The window shares of rate_window sum to 1 on the 400/400 ms axis, with the pre-atrial share.
- main_no_notch differs from main only in the skipped notch: one 100 Hz record's cleaned
  signal equals the step-by-step baseline high-pass, (notch,) wavelet soft-threshold, and the
  setting tensors are the median beats of those cleaned signals.
- The notch effect (relative L2 and maximum absolute difference of the median-beat tensors with
  and without the notch) equals a hand computation on two records, and its rows are the mean,
  minimum and maximum over the draws.
- The probes' left_out rows at 500 Hz carry the 100 Hz input definition; the CNN's 500 Hz
  auroc_mean rows carry the note on the span of each convolutional feature (16 samples, 160 ms
  at 100 Hz, 32 ms at 500 Hz) and the global average pool that then reads the whole beat.
- wide_pre_r runs only the beat-tensor methods and takes the others from the main benchmark's
  scores: on draw 0 of AFIB the labels and patients agree, and the clinical features and age,
  rerun on the wide window, equal the scores it takes (skipped when that archive is absent).
- A wide_pre_r run with only methods it takes from that archive (--methods clinical age)
  checks the archive's labels and patients against the setting's own records: it runs on the
  archive as written, and raises on a copy whose labels of draw 0 differ.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest
import pywt

from core import config
from core import preprocess as pp
from core.data import Recording
from experiments import pooled_paired
from experiments import rate_window as rw

HAVE_PTBXL = (config.PTBXL_DIR / "ptbxl_database.csv").exists()
needs_ptbxl = pytest.mark.skipif(not HAVE_PTBXL, reason="PTB-XL is not at PTBXL_DIR")


@pytest.fixture(scope="module")
def afib_draw0():
    from experiments.harden_afsr import _afsr_frames, _build_recs, load_db
    pos, healthy = _afsr_frames(load_db(), False)
    return pos, healthy, _build_recs(pos, healthy, 0)


@needs_ptbxl
def test_defaults_unchanged(afib_draw0):
    _, _, recs = afib_draw0
    ref_path = os.environ.get("RATE_WINDOW_REF")
    ref = np.load(ref_path) if ref_path else None
    if ref is not None:
        assert np.array_equal(ref["ecg_id"], [int(r.record_id) for r in recs])
    for mode in ("median_beat", "median_beat_rr", "window"):
        X = pp.build_tensor(recs, mode=mode)
        assert np.array_equal(X, pp.build_tensor(recs, mode=mode, win_ms=(250, 400), fs_out=None, notch=True))
        if ref is not None:
            assert np.array_equal(X, ref[mode]), mode
    if ref is None:
        pytest.skip("RATE_WINDOW_REF not set: the comparison with the saved copy was not run")


@needs_ptbxl
def test_beat_lengths(afib_draw0):
    from experiments.harden_afsr import _build_recs
    pos, healthy, recs = afib_draw0
    hi = _build_recs(pos.head(2), healthy, 0, lowres=False)
    assert {r.fs for r in hi} == {500}
    assert rw.setting_tensor(hi, "500hz").shape[1:] == (325, 12)
    assert rw.setting_tensor(hi, "500hz_no_notch").shape[1:] == (325, 12)
    assert rw.setting_tensor(recs[:8], "wide_pre_r").shape[1:] == (80, 12)
    assert rw.setting_tensor(recs[:8], "main").shape[1:] == (65, 12)
    assert np.array_equal(rw.setting_tensor(recs[:8], "main"), pp.build_tensor(recs[:8], mode="median_beat"))


def _gaussian_record(fs, period_s=0.8, seconds=10):
    """12 leads of low noise with a symmetric Gaussian R wave (SD 10 ms) every period_s,
    the first at 1 s; the peaks fall on samples at both rates."""
    n = int(seconds * fs)
    rng = np.random.default_rng(0)
    sig = rng.normal(0, 1e-3, (n, 12))
    k = np.arange(n)
    for p in np.arange(int(1.0 * fs), n - int(1.0 * fs), int(period_s * fs)):
        sig += np.exp(-0.5 * ((k - p) / (0.010 * fs)) ** 2)[:, None]
    return Recording(sig.astype(np.float32), fs, 0, "synthetic", "p", "1")


@pytest.mark.parametrize("fs,win,a", [(100, (250, 400), 25), (500, (250, 400), 125), (100, (400, 400), 40)])
def test_r_peak_index(fs, win, a):
    """The beat is cut so that each detected R peak sits at sample a = int(win[0] / 1000 * fs):
    build_tensor equals the median of the cuts [p - a, p + b) around the peaks detect_rpeaks
    finds on the cleaned rhythm lead, and the time axis is 0 at a. The detected peaks lie within
    15 ms of the true peaks: the detector's own offset, up to 6 samples (12 ms) at 500 Hz on this
    noisy beat, 0 at 100 Hz, is a property of detect_rpeaks and not of the window."""
    rec = _gaussian_record(fs)
    X = pp.build_tensor([rec], mode="median_beat", win_ms=win)[0]
    b = int(win[1] / 1000 * fs)
    assert X.shape[0] == a + b
    full = pp.clean(rec.signal, fs, decimate_factor=1)
    lead = config.LEAD_NAMES.index(config.RHYTHM_LEAD)
    peaks = pp.detect_rpeaks(full[:, lead], fs)
    cuts = [full[p - a:p + b] for p in peaks if p - a >= 0 and p + b <= len(full)]
    assert len(cuts) >= 5
    assert np.array_equal(X, np.median(np.stack(cuts), axis=0))
    true = np.arange(int(1.0 * fs), len(full) - int(1.0 * fs), int(0.8 * fs))
    tol = int(0.015 * fs)
    assert all(np.min(np.abs(true - p)) <= tol for p in peaks)
    assert abs(int(np.argmax(X[:, lead])) - a) <= tol
    t = pp.time_axis_seconds(X.shape[0], mode="median_beat", fs=fs, win_ms=win)
    assert t[a] == 0.0 and len(t) == X.shape[0]


def _wavelet(x):
    coeffs = pywt.wavedec(x, config.WAVELET, level=config.WAVELET_LEVEL)
    t = np.std(coeffs[-1]) * config.WAVELET_THRESHOLD
    coeffs = [c if i == 0 else pywt.threshold(c, t, mode="soft") for i, c in enumerate(coeffs)]
    return pywt.waverec(coeffs, config.WAVELET)[: len(x)]


@needs_ptbxl
def test_notch_only_difference(afib_draw0):
    from experiments.harden_afsr import _build_recs
    pos, healthy, _ = afib_draw0
    rec = _build_recs(pos.head(1), healthy, 0, lowres=False)[0]
    assert rec.fs == 500
    on = pp.clean(rec.signal, rec.fs, decimate_factor=1, normalize=False, notch=True)
    off = pp.clean(rec.signal, rec.fs, decimate_factor=1, normalize=False, notch=False)
    for lead in range(12):
        base = pp._baseline(rec.signal[:, lead], rec.fs)
        assert np.allclose(off[:, lead], _wavelet(base), rtol=0, atol=1e-12)
        assert np.allclose(on[:, lead], _wavelet(pp._notch(base, rec.fs)), rtol=0, atol=1e-12)
    assert not np.allclose(on, off)
    X_off = pp.build_tensor([rec], mode="median_beat", fs_out=500, notch=False)[0]
    assert np.array_equal(X_off, pp._median_beat(pp.clean(rec.signal, 500, decimate_factor=1, notch=False), 500))


def _synthetic_archive(seed=0, n_draws=3):
    rng = np.random.default_rng(seed)
    z = {}
    for key, _ in pooled_paired.COHORTS:
        for s in range(n_draws):
            y = np.r_[np.ones(10), np.zeros(30)].astype(int)
            g = np.r_[np.arange(10) // 2, 100 + s * 50 + np.arange(30)].astype(str)
            z[f"{key}|{s}|y"], z[f"{key}|{s}|patient"] = y, g
            z[f"{key}|{s}|bttr@a"] = y + rng.normal(0, 1.5, len(y))
            z[f"{key}|{s}|bttr@b"] = y + rng.normal(0, 2.0, len(y))
    return z


def test_paired_rows_equal_pooled():
    z = _synthetic_archive()
    contrasts = {"c": ("bttr@a", "bttr@b")}
    mine = rw.paired_rows(z, contrasts, ["afib", "aflt"], 3, np.random.default_rng(pooled_paired.SEED))
    ref = pooled_paired.pooled(z, contrasts, "contrast", np.random.default_rng(pooled_paired.SEED), n_draws=3)
    assert pd.DataFrame(mine).equals(pd.DataFrame(ref))


def test_window_shares_wide_axis():
    t = rw.setting_axis("wide_pre_r")
    assert len(t) == 80 and t[40] == 0.0
    rng = np.random.default_rng(0)
    shares = rw.window_shares(rng.normal(size=(8, 80, 12)), rng.normal(size=8), t)
    assert rw.PRE_ATRIAL in shares and abs(sum(shares.values()) - 1) < 1e-9
    counts = rw.window_counts(t)
    assert counts[rw.PRE_ATRIAL] == (15, 15 / 80)
    assert sum(n for n, _ in counts.values()) == 80
    assert rw.PRE_ATRIAL not in rw.window_counts(rw.setting_axis("500hz"))


def test_partial_run_needs_out_dir():
    with pytest.raises(SystemExit):
        rw.main(["--quick"])


@needs_ptbxl
def test_main_no_notch_only_difference(afib_draw0):
    _, _, recs = afib_draw0
    rec = recs[0]
    assert rec.fs == 100
    s_on, s_off = dict(rw.SETTINGS["main"]), dict(rw.SETTINGS["main_no_notch"])
    assert s_on.pop("notch") and not s_off.pop("notch") and s_off.pop("notch_ref") == "main"
    assert s_on == s_off
    on = pp.clean(rec.signal, rec.fs, decimate_factor=1, normalize=False, notch=True)
    off = pp.clean(rec.signal, rec.fs, decimate_factor=1, normalize=False, notch=False)
    for lead in range(12):
        base = pp._baseline(rec.signal[:, lead], rec.fs)
        assert np.allclose(off[:, lead], _wavelet(base), rtol=0, atol=1e-12)
        assert np.allclose(on[:, lead], _wavelet(pp._notch(base, rec.fs)), rtol=0, atol=1e-12)
    assert not np.allclose(on, off)
    for name, notch in (("main", True), ("main_no_notch", False)):
        X = rw.setting_tensor([rec], name)[0]
        assert np.array_equal(X, pp._median_beat(pp.clean(rec.signal, 100, decimate_factor=1, notch=notch), 100))


@needs_ptbxl
def test_notch_effect_by_hand(afib_draw0):
    _, _, recs = afib_draw0
    two = [recs[0], recs[-1]]
    sq_diff = sq_with = 0.0
    max_abs = 0.0
    for r in two:
        w = pp._median_beat(pp.clean(r.signal, 100, decimate_factor=1, notch=True), 100)
        wo = pp._median_beat(pp.clean(r.signal, 100, decimate_factor=1, notch=False), 100)
        for k in range(w.shape[0]):
            for lead in range(w.shape[1]):
                d = float(w[k, lead]) - float(wo[k, lead])
                sq_diff += d * d
                sq_with += float(w[k, lead]) ** 2
                max_abs = max(max_abs, abs(d))
    rel, mx = rw.notch_effect(rw.setting_tensor(two, "main"), rw.setting_tensor(two, "main_no_notch"))
    assert rel == pytest.approx((sq_diff / sq_with) ** 0.5, rel=1e-12, abs=0)
    assert mx == pytest.approx(max_abs, rel=1e-12, abs=0)
    assert rel > 0 and mx > 0
    rows = rw.notch_effect_rows("main_no_notch", {"afib": [(0.1, 0.5), (0.3, 0.7)]}, ["afib"])
    got = {r["quantity"]: (r["estimate"], r["min_draws"], r["max_draws"], r["n_draws"], r["method"]) for r in rows}
    assert got == {"notch_rel_l2": (0.2, 0.1, 0.3, 2, "input"), "notch_max_abs": (0.6, 0.5, 0.7, 2, "input")}


def test_probe_and_cnn_notes():
    from experiments.benchmark_draws import default_methods
    run, left_out, borrowed = rw.setting_methods("500hz", list(default_methods()))
    assert set(left_out) == set(rw.PROBES) and not borrowed and "cnn" in run
    for why in left_out.values():
        assert "12 leads x 5 s at 100 Hz" in why and "does not change with the record's rate" in why
    assert rw.cnn_receptive_field() == 16
    z = _synthetic_archive()
    for k in list(z):
        if k.endswith("|bttr@a"):
            z[k.replace("bttr@a", "cnn")] = z[k]
    rows = rw.auroc_rows("500hz", z, ["afib", "aflt"], ["cnn"], 3, rw.setting_notes("500hz", ["cnn"], []))
    assert len(rows) == 2
    for r in rows:
        assert "16 samples" in r["note"] and "160 ms at 100 Hz" in r["note"] and "32 ms at 500 Hz" in r["note"]
        assert "convolutional feature" in r["note"] and "global average pool" in r["note"]
        assert "receptive field" not in r["note"]
    assert rw.setting_notes("wide_pre_r", ["cnn"], []) == {}


MAIN_SCORES = config.RESULTS_DIR / rw.MAIN_SCORES


@needs_ptbxl
@pytest.mark.skipif(not MAIN_SCORES.exists(), reason="the main benchmark's score archive is absent")
def test_wide_pre_r_borrows_window_free_methods(afib_draw0):
    from experiments.benchmark_draws import default_methods, run_draws
    pos, healthy, _ = afib_draw0
    run, left_out, borrowed = rw.setting_methods("wide_pre_r", list(default_methods()))
    assert run == ["bttr", "cp", "linear", "cnn"] and not left_out
    assert borrowed == ["clinical", "hubert", "hubert_tuned", "age"]
    _, saved, _ = run_draws([("AFIB (primary)", "afib", pos, healthy)], ["clinical", "age"], [0],
                            make_tensor=lambda recs: rw.setting_tensor(recs, "wide_pre_r"))
    z = rw.with_borrowed({"afib|0|y": saved["afib|0|y"], "afib|0|patient": saved["afib|0|patient"]},
                         borrowed, ["afib"], [0])
    for m in ("clinical", "age"):
        assert np.allclose(z[f"afib|0|{m}"], saved[f"afib|0|{m}"], rtol=0, atol=1e-12), m
    with pytest.raises(RuntimeError):
        rw.with_borrowed({"afib|0|y": 1 - saved["afib|0|y"]}, borrowed, ["afib"], [0])
    notes = rw.setting_notes("wide_pre_r", run, borrowed)
    assert set(notes) == set(borrowed) and all("not rerun" in v for v in notes.values())


@needs_ptbxl
@pytest.mark.skipif(not MAIN_SCORES.exists(), reason="the main benchmark's score archive is absent")
def test_wide_pre_r_borrowed_only_checks_own_records(tmp_path, monkeypatch):
    argv = ["--draws", "0", "--cohorts", "afib", "--methods", "clinical", "age", "--settings", "wide_pre_r"]
    rw.main(argv + ["--out-dir", str(tmp_path / "ok")])
    df = pd.read_csv(tmp_path / "ok" / "rate_window.csv", comment="#")
    assert set(df.method) == {"clinical", "age"} and set(df.quantity) == {"auroc_mean"}
    arc = dict(np.load(MAIN_SCORES))
    arc["afib|0|y"] = arc["afib|0|y"][::-1].copy()
    fake = tmp_path / rw.MAIN_SCORES
    np.savez(fake, **arc)
    monkeypatch.setattr(rw, "main_scores_path", lambda: fake)
    with pytest.raises(RuntimeError, match="other y"):
        rw.main(argv + ["--out-dir", str(tmp_path / "bad")])
