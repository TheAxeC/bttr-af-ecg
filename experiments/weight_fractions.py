"""Temporal weight-fraction breakdown of the BTTR block maps (reproducible).

Reports what fraction of the model's discriminative weight falls in each part of
the cardiac cycle, for the seed-0 whole-cohort fits written by interpret_afsr.py
(the maps of Fig. 2), and how far each window's share departs from the share a map
with equal weight at every sample would give it. The window boundaries are fixed
ECG-interval definitions relative to the R-peak at t = 0, on the -250..+390 ms
median-beat window (65 samples at 100 Hz).

Importance at time t = sum_{blocks k, leads l} |map[k,t,l]| * |b[k]|  (same weighting
as the map-stability metric). Window share = importance summed over that window /
total importance.

Segment windows (R-peak at 0 ms; standard adult ECG intervals):
  atrial (P-wave + PR segment) : [-250, -50) ms   (all pre-QRS activity)
  QRS complex                  : [ -50, +50) ms   (~100 ms around R)
  ST segment                   : [ +50, +150) ms  (J-point to T onset)
  T-wave                       : [+150, +400] ms  (repolarisation)

Columns of results/weight_fractions.csv, one row per cohort:
  <window>                     the window share of the seed-0 map of results/ (the npz of interpret_afsr.py)
  <window> n_samples           samples of the beat in the window (20, 10, 10, 25 of 65)
  <window> uniform_share       n_samples / 65: the share under equal weight at every sample
  <window> weight_per_sample   window share / n_samples, normalised so the four windows sum to 1
                               (0.25 each under equal weight)
  <window> ratio               window share / uniform_share (1 under equal weight)
  <window> share_draws_mean, _min, _max   mean and range of the window share over the BTTR
                               fits (K = 8, the whole cohort, as interpret_afsr.py) of the ten
                               matched control draws, seeds 0 to 9
  <window> ratio_draws_mean, _min, _max   the same for the ratio
  n_draws, command

Usage: python -m experiments.weight_fractions [--n-seeds N]   (reads PTB-XL for the ten-draw fits)
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from core import config

SEGMENTS = [
    ("atrial (P+PR)", -0.250, -0.050),
    ("QRS",           -0.050,  0.050),
    ("ST",             0.050,  0.150),
    ("T-wave",         0.150,  0.400),
]

COHORTS = [
    ("primary (AFIB-only)",       "interpret_afsr_afibonly_blocks.npz", False),
    ("secondary (AFIB+AFLT)",     "interpret_afsr_blocks.npz", True),
]

N_DRAWS = 10
K_BLOCKS = 8
COMMAND = "python -m experiments.weight_fractions"


def window_masks(t):
    """[(window name, boolean mask over t)] for the four SEGMENTS; the last window is closed
    on the right when its end lies beyond the axis. Every reader of the windows (the shares,
    the Fig. 2 boundaries) uses these masks."""
    t = np.asarray(t)
    out = []
    for name, lo, hi in SEGMENTS:
        m = (t >= lo) & (t < hi) if hi < t[-1] else (t >= lo) & (t <= hi)
        out.append((name, m))
    return out


def window_starts(t):
    """[(window name, index of the window's first sample)] on the axis t."""
    return [(name, int(np.flatnonzero(m)[0])) for name, m in window_masks(t)]


def fractions_from_maps(maps, b, t):
    """{window: share of the |b|-weighted |map| importance} of maps (K, T, L) with coefficients b (K,)."""
    imp_t = np.sum(np.abs(maps) * np.abs(np.asarray(b))[:, None, None], axis=(0, 2))  # (T,) per-time importance
    total = imp_t.sum() + 1e-12
    return {name: float(imp_t[m].sum() / total) for name, m in window_masks(t)}


def fractions(npz_path):
    d = np.load(npz_path)
    return fractions_from_maps(d["maps"], d["b"], d["t"])


def window_table(shares, t):
    """Per window: n_samples, uniform_share, weight_per_sample and ratio of the shares given.

    uniform_share = n_samples / len(t); weight_per_sample = (share / n_samples) normalised so
    the four windows sum to 1; ratio = share / uniform_share."""
    masks = window_masks(t)
    n = {name: int(m.sum()) for name, m in masks}
    per = {name: shares[name] / n[name] for name, _ in masks}
    per_total = sum(per.values())
    out = {}
    for name, _ in masks:
        uni = n[name] / len(t)
        out[name] = {"n_samples": n[name], "uniform_share": uni,
                     "weight_per_sample": per[name] / per_total if per_total > 0 else float("nan"),
                     "ratio": shares[name] / uni}
    return out


def draw_maps(pos, healthy, seed, k=K_BLOCKS):
    """BTTR (K blocks) fit on every record of the draw of this seed, as interpret_afsr.py fits seed 0.
    Returns maps (K, T, L), b (K,), t (T,)."""
    from core import preprocess as pp
    from core.bttr_model import BTTRClassifier
    from experiments.harden_afsr import _build_recs
    recs = _build_recs(pos, healthy, seed)
    y = np.array([r.label for r in recs])
    X = pp.build_tensor(recs, mode="median_beat")
    maps, b = BTTRClassifier(nfactor=k).fit(X, y).block_maps()
    return maps, b, pp.time_axis_seconds(maps.shape[1], mode="median_beat")


def draw_stats(include_flutter, n_draws=N_DRAWS, db=None):
    """Window shares and ratios of the BTTR maps of draws 0 .. n_draws - 1 of one cohort:
    {window: {"share": array (n_draws,), "ratio": array (n_draws,)}}."""
    from experiments.harden_afsr import _afsr_frames, load_db
    db = load_db() if db is None else db
    pos, healthy = _afsr_frames(db, include_flutter)
    per = []
    for seed in range(n_draws):
        maps, b, t = draw_maps(pos, healthy, seed)
        shares = fractions_from_maps(maps, b, t)
        tab = window_table(shares, t)
        per.append({name: (shares[name], tab[name]["ratio"]) for name in shares})
    return {name: {"share": np.array([p[name][0] for p in per]), "ratio": np.array([p[name][1] for p in per])}
            for name in per[0]}


def cohort_row(label, npz_path, stats, n_draws):
    """One CSV row: the seed-0 shares of the npz (the existing columns, values unchanged), the
    per-window uniform comparison and the ten-draw mean and range."""
    d = np.load(npz_path)
    shares = fractions_from_maps(d["maps"], d["b"], d["t"])
    tab = window_table(shares, d["t"])
    row = {"cohort": label, **{k: round(v, 3) for k, v in shares.items()}}
    for name in shares:
        row[f"{name} n_samples"] = tab[name]["n_samples"]
        row[f"{name} uniform_share"] = round(tab[name]["uniform_share"], 4)
        row[f"{name} weight_per_sample"] = round(tab[name]["weight_per_sample"], 4)
        row[f"{name} ratio"] = round(tab[name]["ratio"], 3)
    for name in shares:
        for what in ("share", "ratio"):
            v = stats[name][what]
            row[f"{name} {what}_draws_mean"] = round(float(v.mean()), 3)
            row[f"{name} {what}_draws_min"] = round(float(v.min()), 3)
            row[f"{name} {what}_draws_max"] = round(float(v.max()), 3)
    row["n_draws"] = n_draws
    row["command"] = COMMAND if n_draws == N_DRAWS else f"{COMMAND} --n-seeds {n_draws}"
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-seeds", type=int, default=N_DRAWS, help="draws for the mean and range (default 10)")
    ap.add_argument("--out", default=None, help="output CSV (default results/weight_fractions.csv; required with --n-seeds other than 10)")
    args = ap.parse_args(argv)
    if args.n_seeds != N_DRAWS and args.out is None:
        ap.error("--n-seeds other than 10 is a check run: give --out so results/weight_fractions.csv is not overwritten")
    config.TENSORISATION = "median_beat"
    from experiments.harden_afsr import load_db
    db = load_db()
    rows = []
    for label, fname, include_flutter in COHORTS:
        fr = fractions(config.RESULTS_DIR / fname)
        s = "  ".join(f"{k}={v:.3f}" for k, v in fr.items())
        print(f"{label:24s}  {s}   (sum={sum(fr.values()):.3f})")
        stats = draw_stats(include_flutter, args.n_seeds, db)
        row = cohort_row(label, config.RESULTS_DIR / fname, stats, args.n_seeds)
        for name in fr:
            print(f"    {name:14s} n={row[f'{name} n_samples']:2d} uniform={row[f'{name} uniform_share']:.3f} "
                  f"per-sample={row[f'{name} weight_per_sample']:.3f} ratio={row[f'{name} ratio']:.3f}; "
                  f"{args.n_seeds} draws: share {row[f'{name} share_draws_mean']:.3f} "
                  f"[{row[f'{name} share_draws_min']:.3f}, {row[f'{name} share_draws_max']:.3f}], ratio "
                  f"{row[f'{name} ratio_draws_mean']:.3f} [{row[f'{name} ratio_draws_min']:.3f}, {row[f'{name} ratio_draws_max']:.3f}]")
        rows.append(row)
    out = args.out or (config.RESULTS_DIR / "weight_fractions.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
