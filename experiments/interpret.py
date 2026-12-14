"""BTTR block maps of a whole-cohort fit: export and drawing (the paper's Fig. 2).

export() fits BTTR on every record given and saves, in results/<prefix>_blocks.npz, each block's
time-by-lead weight map w_k (maps), its coefficient b_k (b), the time axis, the lead names, each
record's term <X_n, w_k> b_k of each block in the decision score (block_terms) and the decision score
(train_score); it draws results/<prefix>_blocks.png with render_block_maps.

render_block_maps() draws each block's signed contribution map b_k W_k: a positive cell is one where a
larger signal value raises the decision score toward AF (AF is coded +1 in the fit), a negative cell one
where it lowers it. block_terms() and score_var_shares() give each block's term in the score and its
share of the score variance.
"""
from __future__ import annotations

import numpy as np

from core import config
from core import preprocess as pp
from core.bttr_model import BTTRClassifier


def block_terms(X, maps, b):
    """(N, K) term of each block in the decision score of each record: <X_n, map_k> * b_k.

    BTTR's prediction is X_(1) W b with W's columns the block maps (BTTRClassifier.block_maps
    reshapes them time by lead in BTTR's order), so the terms of a record sum to its decision score."""
    return np.einsum("ntl,ktl->nk", np.asarray(X, dtype=np.float64), np.asarray(maps, dtype=np.float64)) * np.asarray(b)[None, :]


COLORBAR_LABEL = "$b_k W_k$ (positive: toward atrial fibrillation)"   # mathtext: subscripts k


def score_var_shares(terms):
    """(K,) share of each block's term in the variance of the decision score over the records:
    Var(term_k) / Var(sum_k term_k), population variances (ddof 0)."""
    terms = np.asarray(terms, dtype=np.float64)
    return np.var(terms, axis=0) / np.var(terms.sum(axis=1))


def render_block_maps(maps, b, t, names, ncols=None, figsize=None, suptitle=True,
                      tick_fs=7, title_fs=9, xlabel_fs=None, lead_labels="all", var_share=None):
    """Draw one (time x lead) heatmap per block, the block with the largest share of the score variance
    first (var_share given), or the largest |b| first (var_share not given).

    Colour: each block's signed contribution map b_k W_k, the block's time-by-lead weight map times its
    coefficient, so that a positive cell (green) is one where a larger signal value raises the decision
    score toward AF and a negative cell (pink) one where it lowers it; the sign of w_k alone is arbitrary
    (an SVD vector), the product is not. All panels share one symmetric scale (limits +/- the 99th
    percentile of |b_k W_k| over every block) with one colorbar, whose arrows mark the values beyond the
    limits, which are clipped. Each panel is titled with its block number k (the order in which BTTR
    extracted it), |b_k| and, when var_share is given, the block's share of the variance of the training
    decision score, Var(term_k) / Var(score); these shares do not sum to 100% because the blocks' terms
    covary (the between-block covariance shares are in results/block_contributions.csv). On the
    median-beat axis (t starting before the R-peak), the windows of experiments.weight_fractions are the
    atrial window -250 to -50 ms, QRS -50 to +50 ms, ST +50 to +150 ms and T +150 to +390 ms (each start
    included, each end excluded but the last, at 10 ms samples); three dashed vertical lines mark the starts
    of the QRS, ST and T windows at the pixel edge before their first sample (-55, +45 and +145 ms), the
    atrial window running from the panel's left edge, and a triangle above the panel marks the R-peak
    (t = 0).

    The defaults reproduce the <prefix>_blocks.png layout: a single row, a suptitle, lead labels on
    every panel. ncols wraps the panels into a grid; lead_labels="first_col" labels the leads only on
    the first column of the grid. Colours, colour limits, ordering and strings do not depend on the arguments.
    Artists for checks: the window lines carry gid "window:<name>", the R-peak marker gid "r_peak", the
    colorbar's axes the label "colorbar"."""
    import matplotlib.pyplot as plt
    from matplotlib.transforms import blended_transform_factory

    from experiments.weight_fractions import window_starts

    t = np.asarray(t, dtype=float)
    b = np.asarray(b, dtype=float)
    contrib = np.asarray(maps, dtype=float) * b[:, None, None]      # b_k W_k, sign-identified
    K = contrib.shape[0]
    # the block with the largest score-variance share first (largest |b| when no shares are given)
    order = np.argsort(-np.asarray(var_share, dtype=float), kind="stable") if var_share is not None else np.argsort(-np.abs(b))
    ncols = ncols or K
    nrows = -(-K // ncols)
    figsize = figsize or (3.2 * K, 4)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    vmax = np.percentile(np.abs(contrib), 99) or 1.0
    above, below = bool((contrib > vmax).any()), bool((contrib < -vmax).any())
    extend = {(True, True): "both", (True, False): "max", (False, True): "min", (False, False): "neither"}[(above, below)]
    dt = float(t[1] - t[0]) if len(t) > 1 else 1.0
    beat_axis = t[0] < 0 < t[-1]
    starts = [(name, i0) for name, i0 in window_starts(t) if i0 > 0] if beat_axis else []
    im = None
    for i, k in enumerate(order):
        ax = axes[i // ncols][i % ncols]
        im = ax.imshow(contrib[k].T, aspect="auto", cmap="PiYG", vmin=-vmax, vmax=vmax,
                       extent=[t[0] - dt / 2, t[-1] + dt / 2, len(names) - 0.5, -0.5])
        for name, i0 in starts:
            ax.axvline(t[i0] - dt / 2, color="0.25", linestyle="--", linewidth=0.6, gid=f"window:{name}")
        if beat_axis:
            ax.plot([0.0], [1.0], marker="v", color="black", markersize=4, clip_on=False, linestyle="none",
                    transform=blended_transform_factory(ax.transData, ax.transAxes), gid="r_peak")
        ax.set_yticks(range(len(names)))
        if lead_labels == "all" or i % ncols == 0:
            ax.set_yticklabels(names, fontsize=tick_fs)
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("time (s)", **({} if xlabel_fs is None else {"fontsize": xlabel_fs}))
        title = f"block {k}  |b| = {abs(b[k]):.2f}"
        if var_share is not None:
            title += f"\nvariance {100 * var_share[k]:.0f}%"
        ax.set_title(title, fontsize=title_fs)
    for j in range(K, nrows * ncols):
        axes[j // ncols][j % ncols].set_visible(False)
    if suptitle:
        fig.suptitle("BTTR block contribution maps $b_k W_k$")
    fig.tight_layout()
    fig.subplots_adjust(right=0.86)                     # room for the colorbar and its label
    cax = fig.add_axes([0.88, 0.15, 0.012, 0.7], label="colorbar")
    cb = fig.colorbar(im, cax=cax, extend=extend)
    cb.set_label(COLORBAR_LABEL, fontsize=tick_fs)
    cb.ax.tick_params(labelsize=tick_fs)
    return fig


def export(recordings, y, out_prefix="interpret"):
    X = pp.build_tensor(recordings)
    clf = BTTRClassifier().fit(X, y)
    maps, b = clf.block_maps()                          # (K, T, L), (K,)
    T = maps.shape[1]
    t = pp.time_axis_seconds(T)

    # block_terms and train_score: the per-record term of each block and the decision score on
    # the training records, read by experiments.block_contributions
    np.savez(config.RESULTS_DIR / f"{out_prefix}_blocks.npz",
             maps=maps, b=b, t=t, leads=np.array(config.LEAD_NAMES),
             block_terms=block_terms(X, maps, b), train_score=clf.decision_function(X))

    # optional rendering (skipped headlessly if matplotlib is absent)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(f"[interpret] saved factors to {out_prefix}_blocks.npz (no matplotlib)")
        return maps, b

    fig = render_block_maps(maps, b, t, pp.lead_names(),    # includes RR pseudo-leads if used
                            var_share=score_var_shares(block_terms(X, maps, b)))
    fig.savefig(config.RESULTS_DIR / f"{out_prefix}_blocks.png", dpi=150)
    print(f"[interpret] wrote {out_prefix}_blocks.png and .npz")
    return maps, b
