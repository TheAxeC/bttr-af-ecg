"""Graphical abstract for the journal submission: 32.93 mm x 37.63 mm, portrait.

Four stacked elements, every lettering at 6 pt:
  1. one sinus-rhythm ECG trace (lead II of the first AF-in-SR positive record of the primary cohort),
     with an arrow to
  2. BTTR's whole map: the signed contribution map sum_k b_k W_k (time by lead) of the primary seed-0
     fit (results/interpret_afsr_afibonly_blocks.npz), the weight map of the decision score itself, the
     sum over every block of its map times its coefficient (each product is sign-identified, so the sum
     is too; no block is selected); colour limits +/- the 99th percentile of its absolute values, a
     horizontal colorbar with its two end values and the label MAP_LABEL, which names the summed map
     (the mathtext of Sigma_k b_k W_k, then "(positive: toward AF)"; Fig. 2's interpret.COLORBAR_LABEL names one block's
     b_k W_k and is not used here);
  3. discrimination: per cohort, the ten-draw mean AUROC of BTTR, the ridge logistic baseline and the CP
     surrogate, each with its pooled patient-bootstrap 95% CI, on one AUROC scale shared by the two
     cohorts, the mean printed beside each interval (results/pooled_auroc_ci.csv, rows cohort, method
     bttr / linear / cp, checkpoint none; columns mean_auroc, ci_lo, ci_hi); each method in its colour of
     Fig. 1 (plot_forest.build_figure: BTTR dark green, the ridge blue, CP light green), BTTR marked by a
     dot, the ridge by a triangle and CP by a square, in the legend and on the intervals, so each method
     is told from the others by shape in a grey print and by colour-blind readers;
  4. how closely the maps reproduce across the ten control draws of the AFIB (primary) cohort: the mean
     between-draw Pearson r of the per-lead profiles of BTTR and of the ridge (results/analyses.csv,
     cohort AFIB (primary), rows mapstab_pearson_r and mapstab_pearson_r_linear, value in the auroc
     column), and BTTR's minus the ridge's (row mapstab_delta_bttr_minus_linear, column auroc), the
     difference printed without its interval: that interval resamples the ten control draws with the
     positives fixed, and a bracket beside the patient-resampled AUROC CIs would read as the same kind
     of interval, which a 6 pt tag cannot explain (the interval stays in analyses.csv and the text);
then the headline "comparable discrimination; rank-constrained maps reproduce across draws", which
states the reproducibility as a property of BTTR's rank constraint and claims nothing about the label
signal being more reproducible.

Every number printed in the image is read from those files: the AUROC means, the r values and the signed
difference rounded to two decimals, the colorbar's end values to two significant digits. A missing file or
row raises, naming the file and the row.

Inputs: results/ only. The ECG trace is read from results/graphical_abstract_trace.npz, which the
compute step `python -m experiments.graphical_abstract --write-trace` cuts from PTB-XL at
config.PTBXL_DIR (see code/README.md, section Data); run_all.sh runs that step before paper.py.

Writes Graphical_Abstract_Cornelissen.tif (RGB, 600 dpi) and Graphical_Abstract_Cornelissen.pdf
(vector, fonts embedded) into the figures folder of export_journal_figures.py.

Run from code/:  python -m experiments.graphical_abstract --write-trace   (needs PTB-XL; writes the trace)
                 python -m experiments.graphical_abstract                 (draws from results/)
"""
import sys
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path

import matplotlib; matplotlib.use("Agg")
import matplotlib.lines
import matplotlib.patches
import matplotlib.pyplot as plt
import numpy as np, pandas as pd

from core import config
from experiments.export_journal_figures import FIGURES_DIR, MM, TIFF_DPI, choose_font, rc, save_tiff

NAME = "Graphical_Abstract_Cornelissen"
TRACE_NAME = "graphical_abstract_trace.npz"
TRACE_FILE = config.RESULTS_DIR / TRACE_NAME
BLOCKS_NAME = "interpret_afsr_afibonly_blocks.npz"
AUROC_NAME = "pooled_auroc_ci.csv"
ANALYSES_NAME = "analyses.csv"
W_MM, H_MM = 32.93, 37.63          # journal size at 100 percent
PT = 6.0                           # lettering, points at final size
INK = "#1a1a1a"
GREY = "#6e6e6e"
# (method in pooled_auroc_ci.csv, label, colour); the colours of the forest figure (plot_forest.build_figure
# keeps them in a local dict, so they are repeated here; tests/test_graphical_abstract.py checks them)
METHODS = (("bttr", "BTTR", "#1b7837"), ("linear", "ridge", "#2166ac"), ("cp", "CP", "#5aae61"))
# marker of each method, in the legend and at the mean of each interval: a shape per method, since BTTR
# and CP differ only in lightness and BTTR and the ridge have nearly the same grey (colour-blind readers,
# grey print)
MARKERS = {"bttr": "o", "linear": "^", "cp": "s"}
MARKER_PT = {"o": 2.6, "s": 2.3, "^": 2.8}    # marker size in points, chosen so the three look alike in area
MAP_LABEL = r"$\Sigma_k b_k W_k$ (positive: toward AF)"   # mathtext; the colorbar label of the summed map
# (\Sigma_k keeps the label one 6 pt line high; mathtext sets \sum_k with k below the sign, 4.4 mm high)
BTTR_COLOR, RIDGE_COLOR = METHODS[0][2], METHODS[1][2]
# (cohort in pooled_auroc_ci.csv, label in the image)
COHORTS = (("AFIB (primary)", "AFIB"), ("AFIB+AFLT (secondary)", "AFIB+AFLT"))
STAB_COHORT = "AFIB (primary)"     # the cohort of the map-stability rows of analyses.csv
STAB_ROWS = ("mapstab_pearson_r", "mapstab_pearson_r_linear", "mapstab_delta_bttr_minus_linear")


def _results(results_dir):
    return Path(results_dir) if results_dir is not None else config.RESULTS_DIR


def _one_row(df, path, **keys):
    """The single row of df whose columns equal keys; raise naming the file and the row otherwise."""
    sel = df
    for col, val in keys.items():
        sel = sel[sel[col].astype(str) == str(val)]
    what = ", ".join(f"{c} = {v}" for c, v in keys.items())
    if len(sel) != 1:
        raise ValueError(f"{path}: expected one row with {what}, found {len(sel)}")
    return sel.iloc[0]


def _read_csv(path, producer, **kw):
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; it is written by {producer} (run_all.sh)")
    return pd.read_csv(path, **kw)


def discrimination(results_dir=None):
    """{cohort: {method: (mean AUROC, ci_lo, ci_hi)}} of BTTR, the ridge and CP, from pooled_auroc_ci.csv."""
    path = _results(results_dir) / AUROC_NAME
    df = _read_csv(path, "python -m experiments.pooled_auroc_ci", comment="#")
    out = {}
    for cohort, _ in COHORTS:
        out[cohort] = {}
        for m, _, _ in METHODS:
            r = _one_row(df, path, cohort=cohort, method=m, checkpoint="none")
            out[cohort][m] = (float(r.mean_auroc), float(r.ci_lo), float(r.ci_hi))
    return out


def stability(results_dir=None):
    """{row: (value, ci_lo, ci_hi)} of the three map-stability rows of analyses.csv (primary cohort)."""
    path = _results(results_dir) / ANALYSES_NAME
    df = _read_csv(path, "python -m experiments.run_analyses")
    out = {}
    for method in STAB_ROWS:
        r = _one_row(df, path, cohort=STAB_COHORT, method=method)
        out[method] = (float(r.auroc), float(r.ci_lo), float(r.ci_hi))
    return out


def whole_map(z):
    """(T, L) whole-model contribution map sum_k b_k W_k of the fit in z (maps (K, T, L), b (K,)),
    its symmetric colour limit (99th percentile of the map's absolute values) and the time axis."""
    m = np.einsum("ktl,k->tl", np.asarray(z["maps"], dtype=np.float64), np.asarray(z["b"], dtype=np.float64))
    return m, float(np.percentile(np.abs(m), 99)), np.asarray(z["t"], dtype=float)


def load_map(results_dir=None):
    path = _results(results_dir) / BLOCKS_NAME
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; it is written by python -m experiments.interpret_afsr (run_all.sh)")
    return whole_map(np.load(path))


def write_trace():
    """Cut two beats of lead II, denoised, from the first AF-in-SR positive record; save (t, x, ecg_id) to TRACE_FILE."""
    from core import preprocess as pp
    from core.data import _read_signal
    from experiments.harden_afsr import _afsr_frames, load_db
    if not (config.PTBXL_DIR / "ptbxl_database.csv").exists():
        raise FileNotFoundError(f"PTB-XL not found at {config.PTBXL_DIR}; fetch it as described in code/README.md (Data) or set PTBXL_DIR")
    pos, _ = _afsr_frames(load_db(), include_flutter=False)
    row = pos.sort_values("ecg_id").iloc[0]
    sig, fs = _read_signal(row, lowres=True)
    lead = config.LEAD_NAMES.index("II")
    x = pp.clean(sig, fs, decimate_factor=1)[:, lead]
    peaks = pp.detect_rpeaks(x, fs)
    p = peaks[(peaks > int(1.0 * fs))][:3]
    a, b = p[0] - int(0.30 * fs), p[2] - int(0.30 * fs)
    t = (np.arange(a, b) - a) / fs
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(TRACE_FILE, t=t, x=x[a:b], ecg_id=int(row["ecg_id"]),
             command="python -m experiments.graphical_abstract --write-trace")
    print(f"wrote {TRACE_FILE.name}: ecg_id {int(row['ecg_id'])}, lead II, {len(t)} samples at {fs} Hz")


def ecg_trace(results_dir=None):
    """(t, x) of the trace saved by write_trace()."""
    path = _results(results_dir) / TRACE_NAME
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run run_all.sh, or python -m experiments.graphical_abstract --write-trace")
    z = np.load(path)
    return z["t"], z["x"]


def fmt_auroc(v):
    return f"{v:.2f}"


def fmt_r(v):
    return f"{v:.2f}"


def fmt_signed(v):
    return f"{v:+.2f}"


def fmt_cbar(v):
    return f"{v:.2g}"


def ax_mm(fig, x, y, w, h, label=""):
    """Axes at x, y (from the top-left corner), width w, height h, all in millimetres."""
    return fig.add_axes([x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM], label=label)


def text_mm(fig, x, y, s, **kw):
    """Text anchored at x, y (millimetres from the top-left); y is the text's vertical centre."""
    kw.setdefault("fontsize", PT)
    kw.setdefault("color", INK)
    return fig.text(x / W_MM, 1 - y / H_MM, s, ha=kw.pop("ha", "center"), va="center", **kw)


def rich_line(fig, y, parts, weight="bold"):
    """One centred line made of (string, colour) parts placed one after the other."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    items = [text_mm(fig, 0, y, s, color=c, weight=weight, ha="left") for s, c in parts]
    widths = [t.get_window_extent(rend).width / fig.dpi * MM for t in items]
    x = (W_MM - sum(widths)) / 2
    for t, w in zip(items, widths):
        t.set_x(x / W_MM)
        x += w
    return sum(widths)


def legend_line(fig, y, head, items, marker_gap=1.5):
    """One centred bold line: the text head, then for each (method, label, colour) a marker of that
    method in a gap of marker_gap mm followed by its label. The markers carry gid legend_marker:<method>."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    head_t = text_mm(fig, 0, y, head, weight="bold", ha="left")
    labs = [text_mm(fig, 0, y, lab, color=col, weight="bold", ha="left") for _, lab, col in items]
    width = lambda t: t.get_window_extent(rend).width / fig.dpi * MM
    total = width(head_t) + sum(0.5 * marker_gap + marker_gap + width(t) for t in labs)
    x = (W_MM - total) / 2
    head_t.set_x(x / W_MM)
    x += width(head_t)
    for (meth, _, col), t in zip(items, labs):
        x += 0.5 * marker_gap   # the same space before every marker, the first included
        mk = MARKERS[meth]
        fig.add_artist(matplotlib.lines.Line2D([(x + 0.45 * marker_gap) / W_MM], [1 - y / H_MM], transform=fig.transFigure,
                                               marker=mk, ms=MARKER_PT[mk], color=col, mew=0, linestyle="none",
                                               gid=f"legend_marker:{meth}"))
        x += marker_gap
        t.set_x(x / W_MM)
        x += width(t)
    return total


def arrow(fig, x0, y0, x1, y1):
    fig.add_artist(matplotlib.patches.FancyArrowPatch(
        (x0 / W_MM, 1 - y0 / H_MM), (x1 / W_MM, 1 - y1 / H_MM), transform=fig.transFigure,
        arrowstyle="-|>", mutation_scale=4.5, lw=0.6, color=GREY, shrinkA=0, shrinkB=0))


def draw(results_dir=None):
    """The figure, with the numbers it prints: (fig, {"discrimination": ..., "stability": ..., "vmax": ...})."""
    disc = discrimination(results_dir)
    stab = stability(results_dir)
    t, x = ecg_trace(results_dir)
    m, vmax, tm = load_map(results_dir)

    # whole pixels at TIFF_DPI, rounded up so the raster is at least the journal size
    px_w, px_h = int(np.ceil(W_MM / MM * TIFF_DPI)), int(np.ceil(H_MM / MM * TIFF_DPI))
    fig = plt.figure(figsize=(px_w / TIFF_DPI, px_h / TIFF_DPI), dpi=TIFF_DPI, facecolor="white")

    # 1-2. ECG trace (left), arrow, BTTR's whole map (right) with a horizontal colorbar under it;
    # the captions sit above the two panels, so the colorbar's label (wider than the map at 6 pt) has
    # nothing between it and its colorbar and nothing under or over it
    text_mm(fig, 6.9, 1.2, "sinus ECG")
    text_mm(fig, 23.85, 1.2, "BTTR whole map")
    ax = ax_mm(fig, 0.6, 2.3, 12.6, 5.4, label="trace")
    ax.plot(t, x, color=INK, lw=0.7, solid_joinstyle="round")
    pad = 0.08 * (x.max() - x.min())
    ax.set_xlim(t[0], t[-1]); ax.set_ylim(x.min() - pad, x.max() + pad)
    ax.axis("off")
    arrow(fig, 13.5, 5.0, 15.2, 5.0)
    ax = ax_mm(fig, 15.6, 2.3, 16.5, 5.4, label="map")
    dt = float(tm[1] - tm[0]) if len(tm) > 1 else 1.0
    im = ax.imshow(m.T, aspect="auto", cmap="PiYG", vmin=-vmax, vmax=vmax,
                   extent=[tm[0] - dt / 2, tm[-1] + dt / 2, m.shape[1] - 0.5, -0.5], interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.4); s.set_color(GREY)
    above, below = bool((m > vmax).any()), bool((m < -vmax).any())
    extend = {(True, True): "both", (True, False): "max", (False, True): "min", (False, False): "neither"}[(above, below)]
    cax = ax_mm(fig, 15.6, 8.1, 16.5, 0.6, label="colorbar")
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend=extend)
    cb.outline.set_linewidth(0.3)
    cb.set_ticks([-vmax, vmax])
    cb.set_ticklabels([fmt_cbar(-vmax), fmt_cbar(vmax)])
    cax.tick_params(axis="x", length=1.2, width=0.3, pad=0.6, labelsize=PT)
    lo_lab, hi_lab = cax.get_xticklabels()
    lo_lab.set_horizontalalignment("left"); hi_lab.set_horizontalalignment("right")
    # the label of the summed map, one line under the end values, right-aligned with the map's right edge
    text_mm(fig, 15.6 + 16.5, 12.5, MAP_LABEL, ha="right", gid="colorbar_label")

    # 3. discrimination: one column per cohort, one row per method, on one AUROC scale
    legend_line(fig, 14.8, "AUROC, CI:", METHODS)
    lo_all = min(v[1] for c in disc.values() for v in c.values())
    hi_all = max(v[2] for c in disc.values() for v in c.values())
    span = hi_all - lo_all if hi_all > lo_all else 0.1
    xlim = (lo_all - 0.04 * span, hi_all + 0.04 * span)
    col_w, num_w, gap = 15.6, 4.6, 0.4
    ROWS_Y, ROWS_H = 17.8, 6.0
    for i, (cohort, label) in enumerate(COHORTS):
        x0 = 0.6 + i * (col_w + 0.5)
        text_mm(fig, x0 + col_w / 2, 16.8, label, weight="bold")
        ax = ax_mm(fig, x0, ROWS_Y, col_w - num_w - gap, ROWS_H, label=f"auroc:{cohort}")
        ax.set_xlim(*xlim); ax.set_ylim(len(METHODS) - 0.5, -0.5)
        ax.axis("off")
        for j, (meth, _, col) in enumerate(METHODS):
            mean, lo, hi = disc[cohort][meth]
            ax.plot([lo, hi], [j, j], color=col, lw=0.9, solid_capstyle="butt")
            mk = MARKERS[meth]
            ax.plot([mean], [j], mk, color=col, ms=MARKER_PT[mk], mew=0, gid=f"marker:{cohort}:{meth}")
            text_mm(fig, x0 + col_w, ROWS_Y + ROWS_H * (j + 0.5) / len(METHODS), fmt_auroc(mean),
                    color=col, ha="right", weight="bold")

    # 4. how closely the maps reproduce across the control draws, BTTR vs the ridge (AFIB, the primary
    # cohort); the difference without its interval (see the module docstring)
    r_b, r_l, d = stab["mapstab_pearson_r"][0], stab["mapstab_pearson_r_linear"][0], stab["mapstab_delta_bttr_minus_linear"][0]
    rich_line(fig, 25.6, [("AFIB: map r between draws", INK)])
    rich_line(fig, 27.7, [("BTTR " + fmt_r(r_b), BTTR_COLOR), (", ", INK), ("ridge " + fmt_r(r_l), RIDGE_COLOR)])
    rich_line(fig, 29.8, [(f"difference {fmt_signed(d)}", INK)], weight="normal")

    # headline (ruling on the stability claim: a property of the rank constraint, not of the label signal)
    rich_line(fig, 32.2, [("comparable discrimination;", INK)])
    rich_line(fig, 34.3, [("rank-constrained maps", BTTR_COLOR)])
    rich_line(fig, 36.4, [("reproduce across draws", BTTR_COLOR)])
    return fig, {"discrimination": disc, "stability": stab, "vmax": vmax}


def main():
    font_name = choose_font()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(rc(font_name, PT)):
        fig, nums = draw()
        fig.savefig(FIGURES_DIR / f"{NAME}.pdf", format="pdf", facecolor="white")
        w, h = save_tiff(fig, FIGURES_DIR / f"{NAME}.tif")
    plt.close(fig)
    print(f"font: {font_name}")
    for cohort, _ in COHORTS:
        print(f"{cohort}: ten-draw mean AUROC [pooled 95% CI] " + "; ".join(
            f"{lab} {nums['discrimination'][cohort][m][0]:.3f} [{nums['discrimination'][cohort][m][1]:.3f}, "
            f"{nums['discrimination'][cohort][m][2]:.3f}]" for m, lab, _ in METHODS))
    s = nums["stability"]
    print(f"{STAB_COHORT}: map stability r BTTR {s['mapstab_pearson_r'][0]:.3f}, ridge {s['mapstab_pearson_r_linear'][0]:.3f}, "
          f"difference {s['mapstab_delta_bttr_minus_linear'][0]:+.3f} (interval over the control draws, not printed: "
          f"[{s['mapstab_delta_bttr_minus_linear'][1]:+.3f}, {s['mapstab_delta_bttr_minus_linear'][2]:+.3f}])")
    print(f"whole map colour limit +/- {nums['vmax']:.4g}")
    print(f"wrote {NAME}.tif ({w} x {h} px = {w / TIFF_DPI * MM:.2f} x {h / TIFF_DPI * MM:.2f} mm at {TIFF_DPI} dpi) and {NAME}.pdf")


if __name__ == "__main__":
    if "--write-trace" in sys.argv[1:]:
        write_trace()
    else:
        main()
