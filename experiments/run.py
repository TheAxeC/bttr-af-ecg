"""Driver for the BTTR-on-ECG study.

One CLASSIFICATION task, the detection context of the paper:
  detect : SR vs AF (the AF ECG is in AF).
The AF-in-SR cohort is built only by experiments/harden_afsr.py (_afsr_frames,
match_controls, _build_recs), which the AF-in-SR drivers import.

Produces:
  1. Main table   - AUROC (+ bootstrap 95% CI) per method, patient-grouped CV.
  2. Glass-box    - BTTR block weight maps (interpret.py): spatio-temporal AF
                    signatures. Selling point #1.
  3. Learning curve - AUROC vs training-set fraction: BTTR's data efficiency.

Output files: with the default record rate (500 Hz) and the default tensorisation
(config.TENSORISATION) the main table is results/results_detect.csv. With --lowres
(the 100 Hz record) or another --tensorisation, every file of the run carries the
suffix of output_suffix, e.g. results/results_detect_100hz_median_beat.csv, so the
default files keep their values; that table also holds the record count, the patient
count, the sampling rate, the tensorisation, the count and record ids of the rows
whose ECG leads are all zero (zero_beat_records), and the command that wrote it. The records
are those of load_detection for the same --per-class and --seed at either rate.

Usage (from code/):
  python -m experiments.run --task detect --per-class 150        # SR vs AF, 500 Hz, median_beat_rr
  python -m experiments.run --task detect --per-class 150 --lowres --tensorisation median_beat
                                                    # same records, 100 Hz median beat (65 x 12)
  python -m experiments.run --task detect --learning-curve      # add the data-efficiency sweep
  python -m experiments.run --task detect --interpret           # export BTTR block maps
  python -m experiments.run ... --results-dir <folder>          # write to <folder> instead of results/
"""
from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from core import config
from core import data as datamod
from core import evaluate as ev
from experiments import interpret as interp
from core import preprocess as pp


TENSORISATIONS = ("window", "median_beat", "median_beat_rr")
DEFAULT_TENSORISATION = config.TENSORISATION


def output_suffix(lowres: bool, tensorisation: str) -> str:
    """Suffix of every output file of a run: '' for the default run (500 Hz record,
    DEFAULT_TENSORISATION), else '_' followed by '100hz' when lowres and by the
    tensorisation when it is not the default, joined by '_'."""
    parts = (["100hz"] if lowres else []) + ([tensorisation] if tensorisation != DEFAULT_TENSORISATION else [])
    return "".join("_" + p for p in parts)


def zero_beat_records(tensor, record_ids, labels):
    """Records whose ECG leads are all zero in the tensor: the fallback of
    preprocess._median_beat when no full beat window fits around a detected R-peak.

    Only the first len(config.LEAD_NAMES) leads are tested, so the RR pseudo-leads of
    'median_beat_rr' do not hide a zero beat. The records stay in the cohort; they are
    counted and named so that the run shows how many rows carry no signal.
    Returns a list of (record_id, label), in tensor row order."""
    ecg = np.asarray(tensor)[:, :, :len(config.LEAD_NAMES)]
    zero = ~np.any(ecg != 0, axis=(1, 2))
    return [(str(record_ids[i]), int(labels[i])) for i in np.flatnonzero(zero)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["detect"], default="detect")
    ap.add_argument("--lowres", action="store_true", help="read the 100 Hz record (filename_lr) instead of the 500 Hz one")
    ap.add_argument("--tensorisation", choices=TENSORISATIONS, default=DEFAULT_TENSORISATION)
    ap.add_argument("--per-class", type=int, default=None)
    ap.add_argument("--seed", type=int, default=config.RANDOM_STATE)
    ap.add_argument("--learning-curve", action="store_true")
    ap.add_argument("--interpret", action="store_true")
    ap.add_argument("--results-dir", type=Path, default=None,
                    help="folder for the output files (default config.RESULTS_DIR)")
    args = ap.parse_args()

    # set before any tensor is built: build_tensor, interpret.export and lead_names read it
    config.TENSORISATION = args.tensorisation
    if args.results_dir is not None:
        args.results_dir.mkdir(parents=True, exist_ok=True)
        config.RESULTS_DIR = args.results_dir.resolve()
    suffix = output_suffix(args.lowres, args.tensorisation)
    command = "python -m experiments.run " + shlex.join(sys.argv[1:])

    recs = datamod.load_detection(per_class=args.per_class, lowres=args.lowres, seed=args.seed)

    y = np.array([r.label for r in recs])
    groups = np.array([r.patient_id for r in recs])
    n_patients = len(set(groups))
    fs = sorted({getattr(r, "fs", None) for r in recs} - {None})
    print(f"[{args.task}] n={len(recs)} pos={int(y.sum())} patients={n_patients} "
          f"fs={fs} tensorisation={config.TENSORISATION} BTTR_K={config.BTTR_NFACTOR}")

    tensor = pp.build_tensor(recs)        # build once; reused across methods/folds
    print(f"  tensor shape: {tensor.shape}  (N, time, leads)")
    zero_beats = zero_beat_records(tensor, [r.record_id for r in recs], y)
    print(f"  all-zero ECG rows (no full beat window found; kept in the cohort): {len(zero_beats)}"
          + "".join(f"\n    record {rid} label {lab}" for rid, lab in zero_beats))

    # ---- 1. main table ----
    rows = []
    for method in config.METHODS:
        # an exception stops the run, so no method is missing from the table
        r = ev.evaluate_method(method, recs, y, groups, seed=args.seed, tensor=tensor)
        rows.append({"task": args.task, **r})
        print(f"  {method:14s} AUROC={r['auroc']:.3f} [{r['ci_lo']:.3f},{r['ci_hi']:.3f}] "
              f"AUPRC={r['auprc']:.3f}")
    df = pd.DataFrame(rows)
    if suffix:
        # the default table keeps today's columns; a non-default run records what it read and how
        df["n_records"] = len(recs)
        df["n_patients"] = n_patients
        df["fs"] = ",".join(str(f) for f in fs)
        df["tensorisation"] = config.TENSORISATION
        df["n_zero_beats"] = len(zero_beats)
        df["zero_beat_ids"] = ";".join(rid for rid, _ in zero_beats)
        df["command"] = command
    out = config.RESULTS_DIR / f"results_{args.task}{suffix}.csv"
    df.to_csv(out, index=False)
    print(f"  wrote {out} ({command})")

    # ---- 2. interpretability ----
    if args.interpret:
        interp.export(recs, y, out_prefix=f"interpret_{args.task}{suffix}")

    # ---- 3. learning curve ----
    if args.learning_curve:
        lc = []
        for frac in config.LEARNING_CURVE_FRACS:
            for method in config.METHODS:
                # an exception stops the run, so no (fraction, method) point is missing from the curve
                r = ev.evaluate_method(method, recs, y, groups, seed=args.seed,
                                       frac=frac, tensor=tensor)
                lc.append({"task": args.task, "frac": frac, "method": method,
                           "auroc": r["auroc"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"]})
                print(f"  [lc frac={frac:.2f}] {method:14s} AUROC={r['auroc']:.3f}")
        pd.DataFrame(lc).to_csv(config.RESULTS_DIR / f"learning_curve_{args.task}{suffix}.csv", index=False)

    print(f"\nWrote results to {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
