"""Small local test of the graphical abstract: the whole-model map, the numbers printed, the wording
(no "more stable" or "best"), the colorbar label of the summed map, the method markers and Fig. 1's colours,
and the errors on a missing source row.

Run from code/:  python3 -m pytest -q tests/test_graphical_abstract.py
Synthetic result files in a temporary folder only; no file of results/ is read or written.
"""
from __future__ import annotations

import re
import warnings

warnings.filterwarnings("ignore")
import matplotlib

matplotlib.use("Agg")
import matplotlib.colors
import matplotlib.lines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from experiments import graphical_abstract as ga

K, T, L = 8, 65, 12
NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?")

AUROC = {   # cohort -> method -> (mean_auroc, ci_lo, ci_hi), three decimals as pooled_auroc_ci writes them
    "AFIB (primary)": {"bttr": (0.673, 0.574, 0.771), "linear": (0.678, 0.581, 0.766), "cp": (0.664, 0.566, 0.757)},
    "AFIB+AFLT (secondary)": {"bttr": (0.612, 0.531, 0.694), "linear": (0.633, 0.553, 0.712), "cp": (0.618, 0.537, 0.701)},
}
STAB = {"mapstab_pearson_r": (0.8573869, 0.7748, 0.9399), "mapstab_pearson_r_linear": (0.7009323, 0.5613, 0.8406),
        "mapstab_delta_bttr_minus_linear": (0.1564546, 0.0495277, 0.2495674)}


def _fit(seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(K, T, L)), rng.normal(size=K)


def _write_results(d, maps, b, drop=None):
    """Write the four inputs of the graphical abstract into folder d; drop = (file, method) leaves one row out."""
    t = np.round(np.arange(T) * 0.01 - 0.25, 2)
    np.savez(d / ga.BLOCKS_NAME, maps=maps, b=b, t=t, leads=np.array(["I"] * L))
    tt = np.arange(200) / 100.0
    np.savez(d / ga.TRACE_NAME, t=tt, x=np.sin(2 * np.pi * 1.2 * tt), ecg_id=1, command="synthetic")
    rows = []
    for cohort, ms in AUROC.items():
        for m, (mu, lo, hi) in ms.items():
            rows.append({"cohort": cohort, "method": m, "checkpoint": "none", "mean_auroc": mu, "ci_lo": lo, "ci_hi": hi,
                         "excludes_chance": True, "n_resamples": 2000, "n_redrawn": 0})
        # a probe row of another checkpoint, which the abstract must not pick up
        rows.append({"cohort": cohort, "method": "hubert", "checkpoint": "hubert-ecg-base", "mean_auroc": 0.5,
                     "ci_lo": 0.4, "ci_hi": 0.6, "excludes_chance": False, "n_resamples": 2000, "n_redrawn": 0})
    if drop and drop[0] == ga.AUROC_NAME:
        rows = [r for r in rows if not (r["method"] == drop[1] and r["cohort"] == "AFIB+AFLT (secondary)")]
    with open(d / ga.AUROC_NAME, "w") as f:
        f.write("# written by: synthetic\n")
        pd.DataFrame(rows).to_csv(f, index=False)
    arows = [{"cohort": "AFIB (primary)", "method": m, "auroc": v, "ci_lo": lo, "ci_hi": hi, "auprc": np.nan}
             for m, (v, lo, hi) in STAB.items()]
    arows.append({"cohort": "AFIB (primary)", "method": "bttr", "auroc": 0.66, "ci_lo": 0.55, "ci_hi": 0.77, "auprc": 0.4})
    if drop and drop[0] == ga.ANALYSES_NAME:
        arows = [r for r in arows if r["method"] != drop[1]]
    pd.DataFrame(arows).to_csv(d / ga.ANALYSES_NAME, index=False)


def _map_image(fig):
    ax = next(a for a in fig.axes if a.get_label() == "map")
    return np.asarray(ax.images[0].get_array(), dtype=np.float64)


def _printed_numbers(fig):
    """Every number in every drawn text of the figure (figure texts, axes texts, titles, and the tick
    labels and axis labels of every axes whose axis is drawn)."""
    fig.canvas.draw()
    texts = list(fig.texts)
    for ax in fig.axes:
        texts += list(ax.texts) + [ax.title]
        if ax.axison:
            texts += ax.get_xticklabels() + ax.get_yticklabels() + [ax.xaxis.label, ax.yaxis.label]
    out = []
    for t in texts:
        if t.get_visible():
            out += NUMBER.findall(t.get_text())
    return out


def test_whole_map_equals_sum_of_block_contributions(tmp_path):
    maps, b = _fit()
    _write_results(tmp_path, maps, b)
    fig, _ = ga.draw(tmp_path)
    expected = sum(maps[k] * b[k] for k in range(K))
    np.testing.assert_allclose(_map_image(fig), expected.T, rtol=0, atol=1e-12)
    plt.close(fig)


def test_negating_every_block_draws_the_same_map(tmp_path):
    maps, b = _fit(1)
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    _write_results(tmp_path / "a", maps, b)
    _write_results(tmp_path / "b", -maps, -b)
    fig_a, n_a = ga.draw(tmp_path / "a")
    fig_b, n_b = ga.draw(tmp_path / "b")
    assert np.array_equal(_map_image(fig_a), _map_image(fig_b))
    assert n_a["vmax"] == n_b["vmax"]
    plt.close(fig_a); plt.close(fig_b)


def test_every_printed_number_equals_its_source_row(tmp_path):
    maps, b = _fit(2)
    _write_results(tmp_path, maps, b)
    fig, _ = ga.draw(tmp_path)
    m = np.einsum("ktl,k->tl", maps, b)
    vmax = float(np.percentile(np.abs(m), 99))
    expected = [f"{v[0]:.2f}" for ms in AUROC.values() for v in ms.values()]
    expected += [f"{STAB['mapstab_pearson_r'][0]:.2f}", f"{STAB['mapstab_pearson_r_linear'][0]:.2f}"]
    expected += [f"{STAB['mapstab_delta_bttr_minus_linear'][0]:+.2f}"]   # the difference, printed without its interval
    expected += [f"{-vmax:.2g}", f"{vmax:.2g}"]
    assert sorted(_printed_numbers(fig)) == sorted(expected)
    plt.close(fig)


def _drawn_texts(fig):
    fig.canvas.draw()
    texts = list(fig.texts)
    for ax in fig.axes:
        texts += list(ax.texts) + [ax.title]
        if ax.axison:
            texts += ax.get_xticklabels() + ax.get_yticklabels() + [ax.xaxis.label, ax.yaxis.label]
    return [t.get_text() for t in texts if t.get_visible() and t.get_text()]


def test_no_text_claims_more_stable_or_best(tmp_path):
    maps, b = _fit(4)
    _write_results(tmp_path, maps, b)
    fig, _ = ga.draw(tmp_path)
    texts = _drawn_texts(fig)
    assert texts
    bad = [s for s in texts if "more stable" in s.lower() or "best" in s.lower()]
    assert bad == []
    plt.close(fig)


def test_colorbar_label_names_the_summed_map(tmp_path):
    maps, b = _fit(5)
    _write_results(tmp_path, maps, b)
    fig, _ = ga.draw(tmp_path)
    labels = [t.get_text() for t in fig.texts if t.get_gid() == "colorbar_label"]
    assert labels == [ga.MAP_LABEL]
    assert ga.MAP_LABEL == r"$\Sigma_k b_k W_k$ (positive: toward AF)"
    plt.close(fig)


def test_markers_bttr_dot_ridge_triangle_cp_square(tmp_path):
    maps, b = _fit(6)
    _write_results(tmp_path, maps, b)
    fig, _ = ga.draw(tmp_path)
    want = {"bttr": "o", "linear": "^", "cp": "s"}
    legend = {a.get_gid().split(":")[1]: a.get_marker() for a in fig.artists
              if isinstance(a, matplotlib.lines.Line2D) and (a.get_gid() or "").startswith("legend_marker:")}
    assert legend == want
    for cohort in AUROC:
        ax = next(x for x in fig.axes if x.get_label() == f"auroc:{cohort}")
        marks = {l.get_gid().split(":")[-1]: l.get_marker() for l in ax.lines if (l.get_gid() or "").startswith("marker:")}
        assert marks == want
    plt.close(fig)


def _forest_colour(label):
    """Colour plot_forest.build_figure draws the method with ytick label `label` in, read from a drawing."""
    from experiments import plot_forest
    methods = ("bttr", "hubert", "cnn", "clinical", "cp", "linear")
    df = pd.DataFrame([{"cohort": c, "method": m, "auroc": 0.6, "ci_lo": 0.5, "ci_hi": 0.7}
                       for c in AUROC for m in methods])
    fig = plot_forest.build_figure(df)
    ax = fig.axes[0]
    y = dict(zip([t.get_text() for t in ax.get_yticklabels()], ax.get_yticks()))[label]
    # the marks of a row lie wholly at its y; the chance line at 0.5 spans the axis and is left out
    cols = {matplotlib.colors.to_hex(l.get_color()) for l in ax.lines
            if len(l.get_ydata()) and all(v == y for v in l.get_ydata())}
    plt.close(fig)
    assert len(cols) == 1
    return cols.pop()


def test_colours_are_fig1_colours():
    cp = dict((m, c) for m, _, c in ga.METHODS)
    assert matplotlib.colors.to_hex(cp["cp"]) == _forest_colour("CP surrogate")
    assert matplotlib.colors.to_hex(cp["bttr"]) == _forest_colour("BTTR")
    assert matplotlib.colors.to_hex(cp["linear"]) == _forest_colour("Ridge logistic (flattened beat)")


@pytest.mark.parametrize("drop", [(ga.AUROC_NAME, "cp"), (ga.ANALYSES_NAME, "mapstab_delta_bttr_minus_linear")])
def test_missing_source_row_raises_naming_file_and_row(tmp_path, drop):
    maps, b = _fit(3)
    _write_results(tmp_path, maps, b, drop=drop)
    with pytest.raises(ValueError) as e:
        ga.draw(tmp_path)
    msg = str(e.value)
    assert drop[0] in msg and f"method = {drop[1]}" in msg
    plt.close("all")
