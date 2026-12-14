"""Small local test of the maps campaign: window shares, map-stability difference and null,
per-block contributions, and the Fig. 2 drawing.

Run from code/:  python3 -m pytest -q tests/test_maps.py
Synthetic inputs only, except the figure check, which also draws the committed seed-0 npz, and the
paper.py check, which redraws every figure into a temporary folder and compares the md5 of every file
of results/ before and after; no file of results/ is written.
"""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from core import config
from core import baselines as bl
from core import preprocess as pp
from core.bttr_model import BTTRClassifier
from experiments import block_contributions as bc
from experiments import interpret
from experiments import run_analyses as ra
from experiments import weight_fractions as wf

T_BEAT = pp.time_axis_seconds(65, mode="median_beat")   # the axis of the npz files
WINDOWS = [name for name, _, _ in wf.SEGMENTS]


def _masks():
    return dict(wf.window_masks(T_BEAT))


# --------------------------------------------------------------------------- window shares
def test_window_sample_counts():
    assert [int(m.sum()) for m in _masks().values()] == [20, 10, 10, 25]
    assert [i for _, i in wf.window_starts(T_BEAT)] == [0, 20, 30, 40]


def test_uniform_map_gives_uniform_shares_and_ratio_one():
    maps = np.ones((3, 65, 12)) * np.array([1.0, -2.0, 0.5])[:, None, None]   # equal |weight| per block
    b = np.array([0.3, -1.2, 2.0])
    shares = wf.fractions_from_maps(maps, b, T_BEAT)
    tab = wf.window_table(shares, T_BEAT)
    for name in WINDOWS:
        assert np.isclose(shares[name], tab[name]["uniform_share"], atol=1e-9), name
        assert np.isclose(tab[name]["ratio"], 1.0, atol=1e-9), name
        assert np.isclose(tab[name]["weight_per_sample"], 0.25, atol=1e-9), name
    assert np.isclose(sum(t["weight_per_sample"] for t in tab.values()), 1.0)


def test_qrs_only_map():
    maps = np.zeros((2, 65, 12))
    maps[:, _masks()["QRS"], :] = np.random.default_rng(0).normal(size=(2, 10, 12))
    shares = wf.fractions_from_maps(maps, np.array([1.0, -0.5]), T_BEAT)
    tab = wf.window_table(shares, T_BEAT)
    assert np.isclose(shares["QRS"], 1.0, atol=1e-9)
    assert np.isclose(tab["QRS"]["weight_per_sample"], 1.0, atol=1e-9)
    for name in WINDOWS:
        if name != "QRS":
            assert tab[name]["weight_per_sample"] == 0.0 and shares[name] == 0.0


def test_npz_shares_unchanged():
    """The seed-0 shares of the committed npz equal the existing columns of weight_fractions.csv."""
    import pandas as pd
    csv = pd.read_csv(config.RESULTS_DIR / "weight_fractions.csv")
    for label, fname, _ in wf.COHORTS:
        fr = wf.fractions(config.RESULTS_DIR / fname)
        row = csv[csv["cohort"] == label].iloc[0]
        for name in WINDOWS:
            assert round(fr[name], 3) == row[name], (label, name)


# --------------------------------------------------------------------------- map stability
def test_identical_profiles_give_zero_difference_zero_width():
    P = np.random.default_rng(1).dirichlet(np.ones(12), size=10)
    d, lo, hi, _ = ra.stability_difference(P, P.copy(), n_boot=500)
    assert d == 0.0 and lo == 0.0 and hi == 0.0


def test_stability_difference_point_and_interval():
    rng = np.random.default_rng(2)
    base = rng.dirichlet(np.ones(12))
    A = base + 0.01 * rng.normal(size=(10, 12))      # stable profiles
    B = base + 0.10 * rng.normal(size=(10, 12))      # noisier profiles
    d, lo, hi, _ = ra.stability_difference(A, B, n_boot=500)
    assert np.isclose(d, np.mean(ra._pairwise_r(A)) - np.mean(ra._pairwise_r(B)))
    assert lo <= d <= hi and lo > 0


def test_share_above_null():
    rng = np.random.default_rng(3)
    base = rng.dirichlet(np.ones(12))
    real = base + 0.005 * rng.normal(size=(10, 12))
    null = rng.dirichlet(np.ones(12), size=10)
    share, q95 = ra.share_above_null(real, null)
    assert share == 1.0 and q95 < min(ra._pairwise_r(real))


def _planted_draws(n_draws=4, amplitude=2.0):
    """Draws of the planted-signal tensor of tests/test_baselines.py (signal in lead 3, samples 30 to 39)."""
    from tests.test_baselines import synthetic_draw
    return [synthetic_draw(n_patients=80, amplitude=amplitude, seed=10 + s) for s in range(n_draws)]


def test_permuted_null_below_unpermuted_r_planted_signal():
    """Per-lead profiles of BTTR and the ridge fit on the true and on the permuted labels (the shuffle
    of run_analyses._stab_labels) of planted-signal draws: each model's null r sits below its r."""
    class _R:
        def __init__(self, label):
            self.label = label
    out = {}
    for permute in (False, True):
        pb, pl = [], []
        for seed, (T, y, g) in enumerate(_planted_draws()):
            yy = ra._stab_labels([_R(v) for v in y], seed, permute)
            maps, b = BTTRClassifier(nfactor=4).fit(T, yy).block_maps()
            imp = np.sum(np.abs(maps) * np.abs(b)[:, None, None], axis=0).mean(axis=0)
            pb.append(imp / imp.sum())
            pl.append(bl.linear_lead_profile(bl.linear_fit(T, yy, g).coef_map_raw()))
        out[permute] = (np.mean(ra._pairwise_r(np.array(pb))), np.mean(ra._pairwise_r(np.array(pl))))
    assert out[True][0] < out[False][0], f"BTTR: null r {out[True][0]:.3f} vs r {out[False][0]:.3f}"
    assert out[True][1] < out[False][1], f"ridge: null r {out[True][1]:.3f} vs r {out[False][1]:.3f}"


def test_permuted_labels_same_for_both_models():
    class _R:
        def __init__(self, label):
            self.label = label
    recs = [_R(v) for v in [0] * 30 + [1] * 10]
    a = ra._stab_labels(recs, 3, True)
    assert np.array_equal(a, np.random.default_rng(1003).permutation(np.array([r.label for r in recs])))
    assert np.array_equal(ra._stab_labels(recs, 3, False), [r.label for r in recs])


# --------------------------------------------------------------------------- block contributions
def test_block_terms_sum_to_score_and_variance_identity():
    T, y, _ = _planted_draws(1)[0]
    clf = BTTRClassifier(nfactor=4).fit(T, y)
    maps, b = clf.block_maps()
    terms = interpret.block_terms(T, maps, b)
    score = clf.decision_function(T)
    assert np.max(np.abs(terms.sum(axis=1) - score)) < 1e-9
    C = np.cov(terms, rowvar=False, ddof=0)
    K = len(b)
    var_sum = np.trace(C)
    cov_sum = sum(C[i, j] for i in range(K) for j in range(i + 1, K))
    assert abs(var_sum + 2 * cov_sum - np.var(score)) < 1e-9
    vs, cs, vscore = bc.variance_shares(terms)
    assert abs(vscore - np.var(score)) < 1e-9
    assert abs(vs.sum() + cs.sum() - 1.0) < 1e-9
    assert abs(vs.sum() - var_sum / np.var(score)) < 1e-9


def test_hf_share_sinusoid_and_ramp():
    tt = np.arange(65) / 100.0
    sin25 = np.repeat(np.sin(2 * np.pi * 25 * tt)[:, None], 12, axis=1)
    ramp = np.repeat(np.linspace(-1, 1, 65)[:, None], 12, axis=1)
    assert bc.hf_share(sin25) > 0.95
    assert bc.hf_share(ramp) < 0.05


def test_time_split_shares_sum_to_block_share():
    T, y, _ = _planted_draws(1)[0]
    maps, b = BTTRClassifier(nfactor=4).fit(T, y).block_maps()
    rows = bc.block_table(maps, b, T)
    for r, k in zip(rows, range(len(b))):
        lo, hi = bc.split_time(maps[k])
        assert np.allclose(lo + hi, maps[k], atol=1e-12)
        total = r["score_var_share_lowpass"] + r["score_var_share_highpass"] + r["score_cross_share_low_high"]
        assert abs(total - r["score_var_share"]) < 1e-9, (k, total, r["score_var_share"])
        total_l = r["score_var_share_lead_smooth"] + r["score_var_share_lead_alt"] + r["score_cross_share_lead_smooth_alt"]
        assert abs(total_l - r["score_var_share"]) < 1e-9, (k, total_l, r["score_var_share"])


def test_time_split_of_slow_and_fast_maps():
    tt = np.arange(65) / 100.0
    slow = np.repeat(np.cos(2 * np.pi * 3 * tt)[:, None], 12, axis=1)
    fast = np.repeat(np.cos(2 * np.pi * 25 * tt)[:, None], 12, axis=1)
    lo, hi = bc.split_time(slow + fast)
    assert np.sum((lo - slow) ** 2) < 0.05 * np.sum(slow ** 2) and np.sum((hi - fast) ** 2) < 0.05 * np.sum(fast ** 2)


def test_lead_alternation():
    rng = np.random.default_rng(5)
    const = np.repeat(rng.normal(size=(65, 1)), 12, axis=1)        # the same value in every lead
    alt = const * np.array([(-1) ** l for l in range(12)])[None, :]   # sign alternating lead to lead
    assert bc.lead_alternation(const) == 0.0
    assert bc.lead_alternation(alt) > 0.99
    sm, al = bc.split_leads(const)
    assert np.allclose(al, 0) and np.allclose(sm, const)
    sm, al = bc.split_leads(alt)
    assert np.allclose(sm, 0) and np.allclose(al, alt)


def test_removal_summary():
    T, y, _ = _planted_draws(1)[0]
    maps, b = BTTRClassifier(nfactor=4).fit(T, y).block_maps()
    share, r, reduced = bc.removal_summary(T, maps, b, np.zeros_like(maps))      # nothing removed
    assert abs(share - 1.0) < 1e-12 and abs(r - 1.0) < 1e-12
    terms = interpret.block_terms(T, maps, b)
    for j in range(len(b)):                                                       # block j's whole map removed
        removed = np.zeros_like(maps); removed[j] = maps[j]
        share, _, reduced = bc.removal_summary(T, maps, b, removed)
        others = np.delete(terms, j, axis=1).sum(axis=1)
        assert np.allclose(reduced, others, atol=1e-12)
        assert abs(share - np.var(others) / np.var(terms.sum(axis=1))) < 1e-12


def test_lead_alternation_avr_inverted():
    m = np.random.default_rng(8).normal(size=(65, 12))
    m[:, bc.AVR] = 0.0
    assert config.LEAD_NAMES[bc.AVR] == "aVR"
    assert bc.lead_alternation(m, invert_avr=True) == bc.lead_alternation(m)
    m2 = m.copy(); m2[:, bc.AVR] = 1.0
    assert bc.lead_alternation(m2, invert_avr=True) != bc.lead_alternation(m2)
    assert np.array_equal(m2[:, bc.AVR], np.ones(65))                           # the input is not changed


def _synthetic_npz(tmp_path, maps, b, X):
    path = tmp_path / "blocks.npz"
    np.savez(path, maps=maps, b=b, t=T_BEAT, leads=np.array(config.LEAD_NAMES),
             block_terms=interpret.block_terms(X, maps, b))
    return np.load(path)


# --------------------------------------------------------------------------- jackknife
def test_jackknife_hand_computation():
    rng = np.random.default_rng(6)
    base = rng.dirichlet(np.ones(12))
    A = base + 0.02 * rng.normal(size=(5, 12))
    B = base + 0.08 * rng.normal(size=(5, 12))
    n = 5

    def mean_r(P, idx):
        return np.mean([np.corrcoef(P[i], P[j])[0, 1] for a, i in enumerate(idx) for j in idx[a + 1:]])
    full = mean_r(A, list(range(n))) - mean_r(B, list(range(n)))
    loo = [mean_r(A, [j for j in range(n) if j != i]) - mean_r(B, [j for j in range(n) if j != i]) for i in range(n)]
    se = np.sqrt((n - 1) / n * sum((v - np.mean(loo)) ** 2 for v in loo))
    tq = 2.7764451051977987          # 97.5th percentile of t with 4 degrees of freedom
    d, lo, hi, se_f = ra.stability_difference_jackknife(A, B)
    assert abs(d - full) < 1e-12 and abs(se_f - se) < 1e-12
    assert abs(lo - (full - tq * se)) < 1e-9 and abs(hi - (full + tq * se)) < 1e-9


# --------------------------------------------------------------------------- Fig. 2
def _check_figure(fig, t, n_blocks):
    gids = [ln.get_gid() for ax in fig.axes for ln in ax.lines]
    window_lines = {}
    dt = t[1] - t[0]
    for ax in fig.axes:
        for ln in ax.lines:
            gid = ln.get_gid() or ""
            if gid.startswith("window:"):
                window_lines.setdefault(gid[len("window:"):], set()).add(float(ln.get_xdata()[0]))
    assert sorted(window_lines) == sorted(["QRS", "ST", "T-wave"])     # the atrial window starts at the panel edge
    for name, i0 in wf.window_starts(t):
        if name in window_lines:
            assert i0 > 0 and window_lines[name] == {float(t[i0] - dt / 2)}, (name, window_lines[name])
    assert gids.count("r_peak") == n_blocks
    cbars = [ax for ax in fig.axes if ax.get_label() == "colorbar"]
    assert len(cbars) == 1
    panels = [ax for ax in fig.axes if ax.get_visible() and ax.images]
    assert len(panels) == n_blocks
    clims = {im.get_clim() for ax in panels for im in ax.images}
    assert len(clims) == 1 and np.isclose(list(clims)[0][0], -list(clims)[0][1])   # one symmetric scale
    vmax = list(clims)[0][1]
    data = np.concatenate([np.asarray(im.get_array()).ravel() for ax in panels for im in ax.images])
    cb_extend = cbars[0]._colorbar.extend
    want = {(True, True): "both", (True, False): "max", (False, True): "min", (False, False): "neither"}[
        (bool((data > vmax).any()), bool((data < -vmax).any()))]
    assert cb_extend == want, (cb_extend, want)
    assert "toward atrial fibrillation" in cbars[0].get_ylabel()
    return panels


def test_figure_synthetic():
    rng = np.random.default_rng(4)
    maps, b = rng.normal(size=(3, 65, 12)), np.array([0.5, -2.0, 1.0])
    fig = interpret.render_block_maps(maps, b, T_BEAT, list(config.LEAD_NAMES), ncols=2, suptitle=False,
                                      var_share=np.array([0.1, 0.62, 0.3]))
    panels = _check_figure(fig, T_BEAT, 3)
    assert [ax.get_title() for ax in panels] == ["block 1  |b| = 2.00\nvariance 62%", "block 2  |b| = 1.00\nvariance 30%",
                                                 "block 0  |b| = 0.50\nvariance 10%"]
    for ax, k in zip(panels, (1, 2, 0)):                         # the colour is b_k W_k
        assert np.allclose(np.asarray(ax.images[0].get_array()), (maps[k] * b[k]).T)
    plt.close(fig)


def test_figure_order_by_var_share():
    rng = np.random.default_rng(10)
    maps, b = rng.normal(size=(3, 65, 12)), np.array([0.5, -2.0, 1.0])
    vs = np.array([0.7, 0.1, 0.2])                               # order by share: 0, 2, 1 (by |b| it would be 1, 2, 0)
    fig = interpret.render_block_maps(maps, b, T_BEAT, list(config.LEAD_NAMES), ncols=2, suptitle=False, var_share=vs)
    panels = _check_figure(fig, T_BEAT, 3)
    assert [ax.get_title() for ax in panels] == ["block 0  |b| = 0.50\nvariance 70%", "block 2  |b| = 1.00\nvariance 20%",
                                                 "block 1  |b| = 2.00\nvariance 10%"]
    assert cbar_label(fig) == "$b_k W_k$ (positive: toward atrial fibrillation)"
    plt.close(fig)


def cbar_label(fig):
    return [ax for ax in fig.axes if ax.get_label() == "colorbar"][0].get_ylabel()


def test_figure_sign_flip_invariant():
    rng = np.random.default_rng(7)
    maps, b = rng.normal(size=(3, 65, 12)), np.array([0.5, -2.0, 1.0])
    flip = np.array([1.0, -1.0, 1.0])                            # negate w_1 and b_1 together
    figs = [interpret.render_block_maps(m, bb, T_BEAT, list(config.LEAD_NAMES), suptitle=False)
            for m, bb in ((maps, b), (maps * flip[:, None, None], b * flip))]
    a, c = [[np.asarray(ax.images[0].get_array()) for ax in f.axes if ax.images] for f in figs]
    assert len(a) == 3 and all(np.array_equal(x, y) for x, y in zip(a, c))
    assert [ax.get_title() for ax in figs[0].axes if ax.images] == [ax.get_title() for ax in figs[1].axes if ax.images]
    for f in figs:
        plt.close(f)


def test_figure_committed_npz():
    z = np.load(config.RESULTS_DIR / "interpret_afsr_afibonly_blocks.npz")
    fig = interpret.render_block_maps(z["maps"], z["b"], z["t"], list(z["leads"]), ncols=4, suptitle=False,
                                      lead_labels="first_col")
    _check_figure(fig, z["t"], len(z["b"]))
    plt.close(fig)


# --------------------------------------------------------------------------- paper.py --out-dir
def test_paper_out_dir_leaves_results_unchanged(tmp_path):
    import hashlib
    import subprocess
    import sys
    from pathlib import Path

    def md5s():
        return {p.name: hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(config.RESULTS_DIR.iterdir()) if p.is_file()}
    before = md5s()
    code_dir = Path(__file__).resolve().parent.parent
    subprocess.run([sys.executable, "paper.py", "--out-dir", str(tmp_path)], cwd=code_dir, check=True,
                   stdout=subprocess.DEVNULL)
    after = md5s()
    assert before == after, sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    for name in ("forest_auroc.png", "Fig1.eps", "Fig2.eps", "Fig2.tif", "manuscript/interpret_afsr_afibonly_blocks.png"):
        assert (tmp_path / name).is_file(), name
