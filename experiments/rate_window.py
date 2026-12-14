"""Sensitivity of the benchmark to the sampling rate, the 50 Hz notch and the beat window.

Every setting runs the benchmark of experiments/benchmark_draws.py (run_draws: the same
cohorts, the ten matched control draws, seeds 0 to 9, outer fold seed = draw seed, each
outer fold's test scores rescaled by core.evaluate.fold_rescale before pooling) with its
own record reader and tensor builder:

  main            100 Hz records, 50 Hz notch, median beat 250 ms before to 400 ms after
                  the R peak (65 x 12): the reported setting, run here for BTTR only, as
                  the reference of the paired differences and of the window shares.
  main_no_notch   as main without the 50 Hz notch filter (preprocess.clean notch=False),
                  BTTR only, against main. It answers the notch at Nyquist on the 100 Hz
                  data, the input of every reported number: at 100 Hz the 50 Hz notch is
                  not a no-op (iirnotch(50, 30, fs=100) has b = [0.950, 1.900, 0.950]).
                  Its tensor builder also builds main's tensor of the same records and
                  keeps how much the notch changes the input (below).
  500hz           500 Hz records (records500/), 50 Hz notch, the same 650 ms window at
                  500 Hz (325 x 12). Every method of the benchmark but the two HuBERT-ECG
                  probes: the encoder's input is defined as 12 leads x 5 s at 100 Hz
                  (hubert_probe.SEC, hubert_probe.INPUT_FS), so a probe's input does not
                  change with the record's rate; they get a row with that reason. The
                  CNN's kernels are sized in samples (attia_cnn.SmallCNN), so the span of
                  each convolutional feature (cnn_receptive_field, 16 samples) is about
                  160 ms at 100 Hz and about 32 ms at 500 Hz, and the global average pool
                  then reads the whole beat; its 500 Hz AUROC mixes the rate with that
                  change of feature span; its rows carry that note.
  500hz_no_notch  as 500hz without the 50 Hz notch filter, BTTR only, against 500hz: it
                  measures the notch as a mains filter at 500 Hz, where 50 Hz lies well
                  below Nyquist.
  wide_pre_r      100 Hz records, 50 Hz notch, median beat 400 ms before to 400 ms after
                  the R peak (80 x 12). The methods that read the beat tensor (BTTR, CP,
                  the ridge "linear" and the CNN) are run on the wide window. The others
                  (the two HuBERT-ECG probes, the clinical features and age alone) do not
                  read the median beat, so the window does not enter their input and they
                  are not rerun: their rows are taken from the main benchmark's scores of
                  the same draws (results/benchmark_draws_r3_scores.npz, written by
                  experiments.benchmark_draws, which run_all.sh runs before this step),
                  after a check that the labels and patients of each draw agree, and are
                  marked so in the note column. The labels and patients of each draw
                  taken are checked against the setting's own records of that draw
                  (harden_afsr._build_recs), built here when no beat method runs.

Per setting, cohort and method: the mean AUROC over the draws (P1) and the 95% CI of the
pooled patient bootstrap (pooled_auroc_ci.pooled_auc on the patient resamples of
pooled_paired.patient_resamples). For BTTR, per setting and cohort: the window shares
of BTTR's maps as experiments/weight_fractions.py computes them (fractions_from_maps,
window_table), on the K = 8 BTTR fit to every record of each draw (as
weight_fractions.draw_maps), their mean and range over the draws, with each window's
uniform share (its samples / the beat's samples). The 400 ms pre-R window has 15
samples before -250 ms that lie in none of the four windows of weight_fractions.SEGMENTS;
their share is a fifth row, "pre-atrial (<-250 ms)".

The notch's change of the 100 Hz input, per cohort (setting main_no_notch, method
"input"): for each draw, the median-beat tensor of all the draw's records with the notch
(main) and without it (main_no_notch); notch_rel_l2 = ||with - without||_F / ||with||_F
and notch_max_abs = max |with - without| over records, samples and leads; the mean over
the draws as estimate, with the minimum and maximum over the draws.

Paired: the ten-draw mean AUROC difference of BTTR, each setting minus main (500hz,
wide_pre_r and main_no_notch), with the
pooled paired patient bootstrap of experiments/pooled_paired.py (the same resamples as
the CIs above, generator seeded with pooled_paired.SEED, cohorts in the order of
pooled_paired.COHORTS), to results/rate_window_paired.csv; the notch contrast
(500hz_no_notch minus 500hz, BTTR) by the same bootstrap, as rows of
results/rate_window.csv.

results/rate_window.csv, columns: setting, cohort, quantity (auroc_mean, window_share,
delta_vs_500hz, notch_rel_l2, notch_max_abs, left_out), method, window, estimate, ci_lo,
ci_hi, sd_draws, min_draws, max_draws, uniform_share, n_samples, n_draws, note.
results/rate_window_paired.csv, columns: cohort, contrast, method, mean_delta, ci_lo,
ci_hi, frac_positive, p_boot, p_boot_at_floor, n_draws (p_boot is pooled_paired.boot_p:
set to 2 / N_BOOT with p_boot_at_floor True when no resample lies on one side of zero,
read as p < 2 / N_BOOT).
Each CSV starts with a comment line naming the command that wrote it (read with
pandas.read_csv(path, comment="#")).

Usage: python -m experiments.rate_window [--draws 0 1 ...] [--methods bttr cp ...]
       [--cohorts afib aflt] [--settings 500hz ...] [--quick] [--out-dir DIR]
--quick is draw 0 of the AFIB cohort with BTTR, CP and linear. A run with fewer draws,
methods, cohorts or settings than the defaults writes into --out-dir, which it then
requires, and never into results/.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import warnings
warnings.filterwarnings("ignore")
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from core import config
from core import preprocess as pp
from core.bttr_model import BTTRClassifier
from experiments import hubert_probe
from experiments.attia_cnn import SmallCNN
from experiments import pooled_paired
from experiments.benchmark_draws import default_methods, run_draws
from experiments.harden_afsr import N_SEEDS, NEG_RATIO, _afsr_frames, _build_recs, load_db
from experiments.pooled_auroc_ci import pooled_auc
from experiments.weight_fractions import K_BLOCKS, SEGMENTS, fractions_from_maps, window_masks, window_table

COMMAND = "python -m experiments.rate_window"
COHORTS = {key: (inc, tag) for inc, tag, key in ((False, "AFIB (primary)", "afib"),
                                                 (True, "AFIB+AFLT (secondary)", "aflt"))}
PROBES = ("hubert", "hubert_tuned")
PROBE_REASON = ("left out: the HuBERT-ECG encoder's input is defined as 12 leads x 5 s at 100 Hz "
                "(hubert_probe.SEC, hubert_probe.INPUT_FS), so a probe's input does not change with the "
                "record's rate")
# The methods whose input is the beat tensor of make_tensor, and those whose input does not depend on it.
BEAT_METHODS = ("bttr", "cp", "linear", "cnn")
WINDOW_FREE = ("clinical", "hubert", "hubert_tuned", "age")
MAIN_SCORES = f"benchmark_draws_r{NEG_RATIO}_scores.npz"
BORROWED_NOTE = (f"not rerun: the input does not depend on the beat window; scores taken from the main "
                 f"benchmark's scores of the same draws (results/{MAIN_SCORES})")
PRE_ATRIAL = "pre-atrial (<-250 ms)"

# Each setting: the record reader's lowres flag, the beat window (ms before, ms after the R peak),
# the output rate, the notch, the beat length it implies, and the methods it scores ("bttr" = BTTR
# only; "no_probes" = every method of the benchmark but the HuBERT-ECG probes; "beat" = the methods
# of BEAT_METHODS, the others of WINDOW_FREE taken from the main benchmark's scores). notch_ref names
# the setting whose tensor, with the notch, is compared with this setting's tensor, without it.
SETTINGS = {
    "main":           dict(lowres=True,  win_ms=(250, 400), fs=100, notch=True,  T=65,  methods="bttr"),
    "main_no_notch":  dict(lowres=True,  win_ms=(250, 400), fs=100, notch=False, T=65,  methods="bttr",
                           notch_ref="main"),
    "500hz":          dict(lowres=False, win_ms=(250, 400), fs=500, notch=True,  T=325, methods="no_probes"),
    "500hz_no_notch": dict(lowres=False, win_ms=(250, 400), fs=500, notch=False, T=325, methods="bttr"),
    "wide_pre_r":     dict(lowres=True,  win_ms=(400, 400), fs=100, notch=True,  T=80,  methods="beat"),
}
PAIRED = {"500hz": ("500hz", "main"), "wide_pre_r": ("wide_pre_r", "main"),
          "main_no_notch": ("main_no_notch", "main")}
NOTCH = ("500hz_no_notch", "500hz")


def setting_methods(name, wanted):
    """Among `wanted`: the methods a setting runs, those it leaves out ({method: reason}), and
    those whose rows it takes from the main benchmark's scores."""
    kind = SETTINGS[name]["methods"]
    if kind == "bttr":
        return [m for m in wanted if m == "bttr"], {}, []
    if kind == "no_probes":
        return [m for m in wanted if m not in PROBES], {m: PROBE_REASON for m in wanted if m in PROBES}, []
    if kind == "beat":
        return [m for m in wanted if m in BEAT_METHODS], {}, [m for m in wanted if m in WINDOW_FREE]
    raise ValueError(f"{name}: unknown kind of methods {kind!r}")


def cnn_receptive_field():
    """The span in samples of each convolutional feature of the CNN (one output of its last
    convolution, attia_cnn.SmallCNN), from its Conv1d and MaxPool1d layers in order: each adds
    (kernel - 1) x the product of the strides before it. The global average pool after the last
    convolution then reads the whole beat. The kernels are in samples, so the span in ms depends
    on the rate."""
    import torch.nn as nn
    rf, jump = 1, 1
    for layer in SmallCNN(12).net:
        if isinstance(layer, (nn.Conv1d, nn.MaxPool1d)):
            k = layer.kernel_size if isinstance(layer.kernel_size, int) else layer.kernel_size[0]
            s = layer.stride if isinstance(layer.stride, int) else layer.stride[0]
            rf += (k - 1) * jump
            jump *= s
    return rf


def cnn_note(fs):
    """The note of the CNN's rows at a rate other than 100 Hz."""
    rf = cnn_receptive_field()
    return (f"the CNN's kernels are sized in samples: the span of each convolutional feature is {rf} samples, "
            f"about {rf * 1000 / 100:.0f} ms at 100 Hz and about {rf * 1000 / fs:.0f} ms at {fs} Hz, and the global "
            f"average pool then reads the whole beat; its {fs} Hz AUROC mixes the rate with that change of "
            f"feature span")


def setting_notes(name, run, borrowed):
    """{method: note} of a setting's auroc_mean rows."""
    notes = {m: BORROWED_NOTE for m in borrowed}
    if "cnn" in run and SETTINGS[name]["fs"] != 100:
        notes["cnn"] = cnn_note(SETTINGS[name]["fs"])
    return notes


def notch_effect(X_with, X_without):
    """(relative L2 difference ||with - without||_F / ||with||_F, maximum absolute difference) of
    two tensors of the same records, with and without the notch."""
    d = np.asarray(X_with, dtype=float) - np.asarray(X_without, dtype=float)
    return float(np.linalg.norm(d) / np.linalg.norm(X_with)), float(np.abs(d).max())


def main_scores_path():
    """The main benchmark's score archive, written by experiments.benchmark_draws."""
    return config.RESULTS_DIR / MAIN_SCORES


def own_labels(name, cohorts, draws):
    """The labels and patients of a setting's own records of each draw (harden_afsr._build_recs
    with the setting's lowres flag), keyed "<key>|<i>|y" and "<key>|<i>|patient" with draws
    renumbered 0 .. n-1 as run_setting does; cohorts as run_setting takes them."""
    out = {}
    for _, key, pos, healthy in cohorts:
        for i, seed in enumerate(draws):
            recs = _build_recs(pos, healthy, seed, NEG_RATIO, lowres=SETTINGS[name]["lowres"])
            out[f"{key}|{i}|y"] = np.array([r.label for r in recs])
            out[f"{key}|{i}|patient"] = np.array([r.patient_id for r in recs]).astype(str)
    return out


def with_borrowed(z, methods, keys, draws, path=None):
    """z with the scores of `methods` for draws `draws` of cohorts `keys` taken from the main
    benchmark's score archive (keys "<key>|<seed>|<name>"), renumbered 0 .. n-1 as run_setting
    does. z must hold the labels and patients of the setting's own records of each draw (from
    run_setting, or from own_labels when no beat method runs); the archive's must equal them."""
    path = Path(path) if path is not None else main_scores_path()
    if not path.exists():
        raise FileNotFoundError(f"{path}: the main benchmark's scores, written by python -m "
                                f"experiments.benchmark_draws (run_all.sh runs it before this step)")
    arc = np.load(path)
    out = dict(z)
    for key in keys:
        for i, seed in enumerate(draws):
            for what in ("y", "patient"):
                own = out.get(f"{key}|{i}|{what}")
                if own is None:
                    raise RuntimeError(f"{key} draw {seed}: no {what} of the setting's own records to check "
                                       f"{path.name} against")
                if not np.array_equal(own, arc[f"{key}|{seed}|{what}"]):
                    raise RuntimeError(f"{key} draw {seed}: {path.name} has other {what} than this setting")
            for m in methods:
                out[f"{key}|{i}|{m}"] = np.asarray(arc[f"{key}|{seed}|{m}"], dtype=np.float64)
    return out


def setting_tensor(recs, name):
    """The (N, T, 12) median-beat tensor of a setting; its length is checked against the window."""
    s = SETTINGS[name]
    if any(int(r.fs) != (100 if s["lowres"] else 500) for r in recs):
        raise RuntimeError(f"{name}: records at {sorted({int(r.fs) for r in recs})} Hz")
    X = pp.build_tensor(recs, mode="median_beat", win_ms=s["win_ms"], fs_out=s["fs"], notch=s["notch"])
    if X.shape[1] != s["T"]:
        raise RuntimeError(f"{name}: beat of {X.shape[1]} samples, the window implies {s['T']}")
    return X


def setting_axis(name):
    s = SETTINGS[name]
    return pp.time_axis_seconds(s["T"], mode="median_beat", fs=s["fs"], win_ms=s["win_ms"])


def window_shares(maps, b, t):
    """The window shares of weight_fractions.fractions_from_maps, plus the share of the samples
    before the first window (t < -250 ms; none in the 250 ms pre-R window), computed with the
    same importance, |map| weighted by |b| summed over blocks and leads."""
    shares = fractions_from_maps(maps, b, t)
    pre = np.asarray(t) < SEGMENTS[0][1]
    if pre.any():
        imp_t = np.sum(np.abs(maps) * np.abs(np.asarray(b))[:, None, None], axis=(0, 2))
        shares[PRE_ATRIAL] = float(imp_t[pre].sum() / (imp_t.sum() + 1e-12))
    return shares


def window_counts(t):
    """{window: (n_samples, uniform share)} on the axis t, the four windows of window_table and
    the pre-atrial samples when there are any."""
    tab = window_table({name: 1.0 for name, _ in window_masks(t)}, t)
    out = {name: (v["n_samples"], v["uniform_share"]) for name, v in tab.items()}
    pre = int((np.asarray(t) < SEGMENTS[0][1]).sum())
    if pre:
        out[PRE_ATRIAL] = (pre, pre / len(t))
    return out


def run_setting(name, cohorts, methods, draws):
    """run_draws for one setting, one cohort at a time. With BTTR among the methods, the tensor
    builder also fits BTTR (K_BLOCKS) to every record of each draw and keeps its window shares.
    For a setting with notch_ref, it also builds that setting's tensor of the same records and
    keeps notch_effect(theirs, this one's) per draw.
    Returns (scores keyed "<key>|<i>|<name>" with draws renumbered 0 .. n-1, per-draw AUROC rows,
    {key: [window shares per draw]}, {key: [notch effect per draw]})."""
    s = SETTINGS[name]
    make_recs = partial(_build_recs, lowres=s["lowres"])
    t = setting_axis(name)
    z, rows, shares, effects = {}, [], {}, {}
    for tag, key, pos, healthy in cohorts:
        per_draw, per_draw_effect = [], []

        def make_tensor(recs):
            X = setting_tensor(recs, name)
            if s.get("notch_ref"):
                per_draw_effect.append(notch_effect(setting_tensor(recs, s["notch_ref"]), X))
            if "bttr" in methods:
                y = np.array([r.label for r in recs])
                maps, b = BTTRClassifier(nfactor=K_BLOCKS).fit(X, y).block_maps()
                per_draw.append(window_shares(maps, b, t))
            return X

        print(f"\n=== {name}, {tag}: {len(pos)} positives, methods {', '.join(methods)} ===", flush=True)
        r, saved, _ = run_draws([(tag, key, pos, healthy)], methods, draws, make_recs=make_recs,
                                make_tensor=make_tensor)
        if "bttr" in methods and len(per_draw) != len(draws):
            raise RuntimeError(f"{name} {key}: {len(per_draw)} map fits for {len(draws)} draws")
        if s.get("notch_ref") and len(per_draw_effect) != len(draws):
            raise RuntimeError(f"{name} {key}: {len(per_draw_effect)} notch comparisons for {len(draws)} draws")
        shares[key] = per_draw
        effects[key] = per_draw_effect
        for i, seed in enumerate(draws):
            for k, v in saved.items():
                if k.startswith(f"{key}|{seed}|"):
                    z[f"{key}|{i}|{k.split('|', 2)[2]}"] = v
        rows += [dict(row, setting=name) for row in r]
    return z, rows, shares, effects


def paired_rows(z, contrasts, keys, n_draws, rng):
    """Rows of pooled_paired.pooled for the cohorts in `keys` (in the order of
    pooled_paired.COHORTS, sharing rng): point estimate, pooled paired CI, fraction positive,
    bootstrap p (with p_boot_at_floor) of each contrast (a, b) of score names in z."""
    names = sorted({n for pair in contrasts.values() for n in pair})
    rows = []
    for key, tag in pooled_paired.COHORTS:
        if key not in keys:
            continue
        draws = pooled_paired._draws(z, key, names, n_draws)
        full = [np.arange(len(d["y"])) for d in draws]
        point = pooled_paired._mean_diff(draws, full, contrasts)
        resamples, redrawn = pooled_paired.patient_resamples(draws, rng, pooled_paired.N_BOOT)
        boot = {c: [] for c in contrasts}
        for idx in resamples:
            res = pooled_paired._mean_diff(draws, idx, contrasts)
            for c in contrasts:
                boot[c].append(res[c])
        print(f"  {tag}: {pooled_paired.N_BOOT} resamples, {redrawn} redrawn")
        for c, (a, b) in contrasts.items():
            v = np.array(boot[c]); lo, hi = np.percentile(v, [2.5, 97.5])
            pb, at_floor = pooled_paired.boot_p(v)
            print(f"    {a} - {b}: {point[c]:+.3f} [{lo:+.3f}, {hi:+.3f}]  p_boot={'<' if at_floor else ''}{pb:.4f}")
            rows.append({"cohort": tag, "contrast": c, "mean_delta": round(point[c], 3),
                         "ci_lo": round(float(lo), 3), "ci_hi": round(float(hi), 3),
                         "frac_positive": round(float(np.mean(v > 0)), 3), "p_boot": round(pb, 4),
                         "p_boot_at_floor": at_floor})
    return rows


def merged_scores(zs, pairs):
    """One score dict with the BTTR scores of each setting named "bttr@<setting>", for the
    contrasts between settings; the labels and patients of every setting must agree draw by draw."""
    out = {}
    for name in {n for pair in pairs for n in pair}:
        for k, v in zs[name].items():
            key, i, what = k.split("|")
            if what in ("y", "patient"):
                prev = out.setdefault(k, v)
                if not np.array_equal(prev, v):
                    raise RuntimeError(f"{k}: {name} has other records than another setting")
            elif what == "bttr":
                out[f"{key}|{i}|bttr@{name}"] = v
    return out


def auroc_rows(name, z, keys, methods, n_draws, notes=None):
    """Per cohort and method: the mean AUROC over the draws, its SD and range, and the pooled CI;
    notes {method: text} fills the note column."""
    notes = notes or {}
    rows = []
    rng = np.random.default_rng(pooled_paired.SEED)
    for key, tag in pooled_paired.COHORTS:
        if key not in keys:
            continue
        draws = pooled_paired._draws(z, key, list(methods), n_draws)
        ci, redrawn = pooled_auc(draws, list(methods), rng)
        print(f"  {name}, {tag}: pooled CI of the {n_draws}-draw mean AUROC, {redrawn} resamples redrawn")
        for m in methods:
            per = np.array([roc_auc_score(d["y"], d["s"][m]) for d in draws])
            mu, lo, hi = ci[m]
            print(f"    {m:14s} {mu:.3f} [{lo:.3f}, {hi:.3f}]")
            rows.append({"setting": name, "cohort": tag, "quantity": "auroc_mean", "method": m,
                         "estimate": round(mu, 3), "ci_lo": round(lo, 3), "ci_hi": round(hi, 3),
                         "sd_draws": round(float(per.std()), 3), "min_draws": round(float(per.min()), 3),
                         "max_draws": round(float(per.max()), 3), "n_draws": n_draws,
                         "note": notes.get(m)})
    return rows


def share_rows(name, shares, keys):
    """Per cohort and window: BTTR's mean window share over the draws, its range, the uniform share."""
    rows = []
    counts = window_counts(setting_axis(name))
    for key, tag in pooled_paired.COHORTS:
        if key not in keys or not shares.get(key):
            continue
        for w, (n, uni) in counts.items():
            v = np.array([s[w] for s in shares[key]])
            rows.append({"setting": name, "cohort": tag, "quantity": "window_share", "method": "bttr", "window": w,
                         "estimate": round(float(v.mean()), 4), "min_draws": round(float(v.min()), 4),
                         "max_draws": round(float(v.max()), 4), "uniform_share": round(uni, 4), "n_samples": n,
                         "n_draws": len(v)})
    return rows


def notch_effect_rows(name, effects, keys):
    """Per cohort: notch_rel_l2 and notch_max_abs of the draws' notch effects, mean (estimate),
    minimum and maximum over the draws."""
    rows = []
    ref = SETTINGS[name].get("notch_ref")
    for key, tag in pooled_paired.COHORTS:
        if key not in keys or not effects.get(key):
            continue
        for j, q in enumerate(("notch_rel_l2", "notch_max_abs")):
            v = np.array([e[j] for e in effects[key]])
            rows.append({"setting": name, "cohort": tag, "quantity": q, "method": "input",
                         "estimate": round(float(v.mean()), 4), "min_draws": round(float(v.min()), 4),
                         "max_draws": round(float(v.max()), 4), "n_draws": len(v),
                         "note": f"median-beat tensor of each draw's records, {ref} (notch) against {name} "
                                 f"(no notch); mean over the draws"})
    return rows


def write_csv(df, path, command):
    with open(path, "w") as f:
        f.write(f"# written by: {command}\n")
        df.to_csv(f, index=False)
    print(f"Wrote {path}")


CSV_COLUMNS = ["setting", "cohort", "quantity", "method", "window", "estimate", "ci_lo", "ci_hi", "sd_draws",
               "min_draws", "max_draws", "uniform_share", "n_samples", "n_draws", "note"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--draws", type=int, nargs="+", default=list(range(N_SEEDS)))
    ap.add_argument("--methods", nargs="+", default=list(default_methods()))
    ap.add_argument("--cohorts", nargs="+", default=list(COHORTS), choices=list(COHORTS))
    ap.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=list(SETTINGS))
    ap.add_argument("--quick", action="store_true", help="draw 0 of AFIB with bttr, cp and linear (needs --out-dir)")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args(argv)
    if args.quick:
        args.draws, args.cohorts, args.methods = [0], ["afib"], ["bttr", "cp", "linear"]
    partial_run = (args.draws != list(range(N_SEEDS)) or args.methods != list(default_methods())
                   or args.cohorts != list(COHORTS) or args.settings != list(SETTINGS))
    if partial_run and args.out_dir is None:
        ap.error("a run with fewer draws, methods, cohorts or settings than the defaults needs --out-dir")
    out_dir = args.out_dir or config.RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.out_dir is not None:
        # a run into --out-dir reads and extends a copy of the embedding cache, never results/
        name = hubert_probe.emb_cache_path().name
        src, dst = config.RESULTS_DIR / name, out_dir / name
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
        hubert_probe.EMB_CACHE_DIR = out_dir
    command = COMMAND + ("" if not partial_run else " " + " ".join(argv if argv is not None else sys.argv[1:]))

    db = load_db()
    cohorts = [(COHORTS[k][1], k, *_afsr_frames(db, COHORTS[k][0])) for k, _ in pooled_paired.COHORTS
               if k in args.cohorts]
    n = len(args.draws)
    zs, shares, rows = {}, {}, []
    for name in args.settings:
        methods, left_out, borrowed = setting_methods(name, args.methods)
        for m, why in left_out.items():
            for tag, *_ in cohorts:
                rows.append({"setting": name, "cohort": tag, "quantity": "left_out", "method": m, "note": why})
        if not methods and not borrowed:
            continue
        z, shares[name], effects = {}, {}, {}
        if methods:
            z, _, shares[name], effects = run_setting(name, cohorts, methods, list(args.draws))
        else:
            z = own_labels(name, cohorts, list(args.draws))
        if borrowed:
            z = with_borrowed(z, borrowed, args.cohorts, list(args.draws))
        zs[name] = z
        scored = [m for m in args.methods if m in methods or m in borrowed]
        rows += auroc_rows(name, z, args.cohorts, scored, n, setting_notes(name, methods, borrowed))
        rows += share_rows(name, shares[name], args.cohorts)
        rows += notch_effect_rows(name, effects, args.cohorts)

    paired = []
    for label, (a, b) in PAIRED.items():
        if a in zs and b in zs and "bttr" in args.methods:
            print(f"\n=== BTTR, {a} minus {b} ===")
            for r in paired_rows(merged_scores(zs, [(a, b)]), {label: (f"bttr@{a}", f"bttr@{b}")},
                                 args.cohorts, n, np.random.default_rng(pooled_paired.SEED)):
                paired.append({**r, "contrast": f"{a} minus {b}", "method": "bttr", "n_draws": n})
    a, b = NOTCH
    if a in zs and b in zs and "bttr" in args.methods:
        print(f"\n=== BTTR, {a} minus {b} (the 50 Hz notch at 500 Hz) ===")
        for r in paired_rows(merged_scores(zs, [(a, b)]), {"notch": (f"bttr@{a}", f"bttr@{b}")},
                             args.cohorts, n, np.random.default_rng(pooled_paired.SEED)):
            rows.append({"setting": a, "cohort": r["cohort"], "quantity": "delta_vs_500hz", "method": "bttr",
                         "estimate": r["mean_delta"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"], "n_draws": n,
                         "note": f"{a} minus {b}; frac_positive {r['frac_positive']}, p_boot {r['p_boot']}, "
                                 f"p_boot_at_floor {r['p_boot_at_floor']}"})

    df = pd.DataFrame(rows, columns=CSV_COLUMNS)
    df[["n_samples", "n_draws"]] = df[["n_samples", "n_draws"]].astype("Int64")   # integers beside empty cells
    write_csv(df, out_dir / "rate_window.csv", command)
    write_csv(pd.DataFrame(paired, columns=["cohort", "contrast", "method", "mean_delta", "ci_lo", "ci_hi",
                                            "frac_positive", "p_boot", "p_boot_at_floor", "n_draws"]),
              out_dir / "rate_window_paired.csv", command)


if __name__ == "__main__":
    main()
