"""Earlier AF, repeated records and group differences in the AF-in-SR cohorts.

1. Earlier AF. A positive record has earlier AF when its patient has a record coded
   AFIB or AFLT (at any likelihood) whose recording_date is strictly before the
   positive's recording_date (the timestamp, the comparison harden_afsr._afsr_frames
   makes for the event window). Per cohort: the positive records with earlier AF and
   their patients, to results/confounders_counts.csv, with the sizes of the restricted
   cohorts below.
2. Restricted cohorts, each benchmarked by benchmark_draws.run_draws exactly as the full
   cohorts (every method, the ten control draws re-matched by match_controls from the
   same control candidates, fold seed = draw seed, per-fold rescaling):
     prior_af_excluded        the positives with earlier AF removed;
     one_per_patient_first    one positive record per patient: the earliest
                              (recording_date, then ecg_id), the one-record-per-patient
                              rule of the control candidates;
     one_per_patient_nearest  one positive record per patient: the record with the
                              shortest interval to its next event record of the cohort
                              (the event records that make it a positive in
                              harden_afsr._afsr_frames), ties to the lowest ecg_id.
   The small HuBERT-ECG checkpoint is scored with every method; each other checkpoint
   (base, large) has its two probes (hubert, hubert_tuned) scored on the same draws and
   folds, as run_all.sh runs benchmark_draws --checkpoint. Per restriction, cohort,
   method and checkpoint, the ten-draw mean AUROC with the 95% CI of a pooled patient
   bootstrap (pooled_auroc_ci.pooled_auc on the patient resamples of
   pooled_paired.patient_resamples, one resample applied to every draw, a fresh
   generator per checkpoint shared over the cohorts, so the resamples are those of the
   paired differences of that checkpoint), to results/confounders_benchmark.csv; the
   pooled paired CIs, fraction positive and p_boot with p_boot_at_floor of BTTR minus
   each baseline (pooled_paired.pooled; METHOD_CONTRASTS for the small checkpoint,
   CHECKPOINT_CONTRASTS for the others), to results/confounders_paired.csv. The column
   checkpoint names the HuBERT-ECG checkpoint of a probe row and is "none" otherwise.
3. Group comparison on the full cohorts, positives against the controls of the seed-0
   draw, in two units: unit = record (each record counted) and unit = patient (each
   patient counted once: a statement or device counted when any of the patient's
   records carries it, the date of the patient's first record; a control patient has
   one record). Rows: the share carrying DIG, LNGQT, PAC, LPR, STD_, STE_ and every
   statement of diagnostic class STTC in scp_statements.csv (NDT, NST_, the ISC codes,
   ...), the STTC superclass (any STTC statement), each recording device, each at any
   likelihood, with Fisher's exact test (two-sided); the recording date with the
   Mann-Whitney U test (two-sided), its median reported as a decimal year. A statement
   or device carried by no unit of either group has no test. The Benjamini-Hochberg
   adjusted p is taken over the tested rows of each cohort and unit. To
   results/confounders_groups.csv.

Each CSV starts with a comment line naming the command that wrote it (read with
pandas.read_csv(path, comment="#")).

Usage: python -m experiments.confounders [--draws 0 1 ...] [--methods bttr cp ...]
       [--restrictions prior_af_excluded ...] [--checkpoints Edoardo-Coppola/hubert-ecg-small ...]
       [--out-dir DIR]
A run with fewer draws, methods, restrictions or checkpoints than the defaults needs
--out-dir. With --out-dir every file of the run is written there, the HuBERT-ECG
embedding caches included: the cache of each checkpoint is copied from results/ into
DIR when DIR has none, and the probes read and extend the copy, so results/ is not
touched.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu

from core import config
from experiments import hubert_probe, pooled_paired
from experiments.benchmark_draws import default_methods, run_draws
from experiments.harden_afsr import N_SEEDS, _afsr_frames, load_db, match_controls
from experiments.hubert_probe import CHECKPOINT_REVISIONS, DEFAULT_CHECKPOINT, checkpoint_file, checkpoint_name
from experiments.pooled_auroc_ci import pooled_auc

COMMAND = "python -m experiments.confounders"
COHORTS = ((False, "AFIB (primary)", "afib"), (True, "AFIB+AFLT (secondary)", "aflt"))
RESTRICTIONS = ("prior_af_excluded", "one_per_patient_first", "one_per_patient_nearest")
CHECKPOINTS = tuple(CHECKPOINT_REVISIONS)          # small (DEFAULT_CHECKPOINT), base, large
PROBES = ("hubert", "hubert_tuned")
AF_ANY = {"AFIB", "AFLT"}
NAMED_STATEMENTS = ("DIG", "LNGQT", "PAC", "LPR")
ST_T_FORM_STATEMENTS = ("STD_", "STE_")


def _event_codes(include_flutter):
    return {"AFIB", "AFLT"} if include_flutter else {"AFIB"}


def prior_af_ids(pos, db):
    """ecg_ids of the positives whose patient has an AFIB or AFLT record (any likelihood)
    with a recording_date strictly before the positive's."""
    af = db[db.codes.apply(lambda k: bool(k & AF_ANY))][["ecg_id", "patient_id", "recording_date"]]
    m = pos[["ecg_id", "patient_id", "recording_date"]].merge(af, on="patient_id", suffixes=("_sr", "_af"))
    return set(m.loc[m.recording_date_af < m.recording_date_sr, "ecg_id_sr"])


def restrict_prior_af(pos, db):
    """The positives without earlier AF (prior_af_ids)."""
    return pos[~pos.ecg_id.isin(prior_af_ids(pos, db))]


def restrict_first_per_patient(pos):
    """One positive per patient: the earliest record (recording_date, then ecg_id)."""
    keep = set(pos.sort_values(["patient_id", "recording_date", "ecg_id"]).groupby("patient_id").head(1).ecg_id)
    return pos[pos.ecg_id.isin(keep)]


def restrict_nearest_per_patient(pos, db, include_flutter):
    """One positive per patient: the record with the shortest interval (recording time to
    recording time) to its next event record, the event records being those that make it a
    positive (event code of the cohort, another ecg_id, 0 to PRED_WINDOW_DAYS days after it,
    as in harden_afsr._afsr_frames); ties to the lowest ecg_id."""
    codes = _event_codes(include_flutter)
    ev = db[db.codes.apply(lambda k: bool(k & codes))][["ecg_id", "patient_id", "recording_date"]]
    m = pos[["ecg_id", "patient_id", "recording_date"]].merge(ev, on="patient_id", suffixes=("_sr", "_af"))
    m["gap"] = m.recording_date_af - m.recording_date_sr
    m = m[(m.ecg_id_sr != m.ecg_id_af) & (m.gap.dt.days >= 0) & (m.gap.dt.days <= config.PRED_WINDOW_DAYS)]
    nearest = m.groupby("ecg_id_sr").gap.min().rename("gap").reset_index().rename(columns={"ecg_id_sr": "ecg_id"})
    missing = set(pos.ecg_id) - set(nearest.ecg_id)
    if missing:
        raise RuntimeError(f"positives without an event record in the window: {sorted(missing)}")
    k = pos.merge(nearest, on="ecg_id").sort_values(["patient_id", "gap", "ecg_id"])
    keep = set(k.groupby("patient_id").head(1).ecg_id)
    return pos[pos.ecg_id.isin(keep)]


def restricted(name, pos, db, include_flutter):
    if name == "prior_af_excluded":
        return restrict_prior_af(pos, db)
    if name == "one_per_patient_first":
        return restrict_first_per_patient(pos)
    if name == "one_per_patient_nearest":
        return restrict_nearest_per_patient(pos, db, include_flutter)
    raise ValueError(f"unknown restriction {name!r}; known: {RESTRICTIONS}")


def count_rows(db):
    """Per cohort: positives and their patients, those with earlier AF, and the sizes of the
    restricted cohorts."""
    rows = []
    for inc, tag, _ in COHORTS:
        pos, healthy = _afsr_frames(db, inc)
        prior = pos[pos.ecg_id.isin(prior_af_ids(pos, db))]
        row = {"cohort": tag, "n_pos": len(pos), "n_pos_patients": pos.patient_id.nunique(),
               "n_pos_prior_af": len(prior), "n_pos_patients_prior_af": prior.patient_id.nunique()}
        for name in RESTRICTIONS:
            r = restricted(name, pos, db, inc)
            row[f"n_pos_{name}"] = len(r)
            row[f"n_pos_patients_{name}"] = r.patient_id.nunique()
        row["n_control_candidates"] = len(healthy)
        rows.append(row)
    return rows


def _renumber(z, draws):
    """The score keys with the draws renumbered 0 .. n-1, the numbering pooled_paired reads."""
    out = {}
    for _, _, key in COHORTS:
        for i, s in enumerate(draws):
            for k, v in z.items():
                if k.startswith(f"{key}|{s}|"):
                    out[f"{key}|{i}|{k.split('|', 2)[2]}"] = v
    return out


def _ckpt_label(method, checkpoint):
    return checkpoint_name(checkpoint) if method in PROBES else "none"


def benchmark_restriction(name, db, methods, draws, checkpoints):
    """Run the methods over the draws of both restricted cohorts of one restriction: every
    method with the small checkpoint, the probes with each other checkpoint.
    Returns the benchmark rows and the paired rows."""
    cohorts = []
    for inc, tag, key in COHORTS:
        pos, healthy = _afsr_frames(db, inc)
        r = restricted(name, pos, db, inc)
        print(f"\n=== {name}, {tag}: {len(r)} positives from {r.patient_id.nunique()} patients "
              f"(full cohort {len(pos)} from {pos.patient_id.nunique()}) ===", flush=True)
        cohorts.append((tag, key, r, healthy))
    probes = tuple(m for m in methods if m in PROBES)
    runs = {}
    for ck in checkpoints:
        ck_methods = methods if ck == DEFAULT_CHECKPOINT else probes
        if not ck_methods:
            continue
        print(f"  -- {name}: {checkpoint_name(ck)}: {', '.join(ck_methods)}", flush=True)
        runs[ck] = (ck_methods, _renumber(run_draws(cohorts, ck_methods, draws, checkpoint=ck)[1], draws))
    first = next(iter(runs.values()))[1] if runs else {}
    for ck, (_, z) in runs.items():
        for k in first:
            if k.endswith("|y") or k.endswith("|patient"):
                if not np.array_equal(first[k], z[k]):
                    raise RuntimeError(f"{name}: {checkpoint_name(ck)} draws differ from the first run at {k}")

    bench, paired = [], []
    for ck, (ck_methods, z) in runs.items():
        # one generator per checkpoint over the cohorts in the order of pooled_paired.COHORTS,
        # as pooled() uses it, so each interval rests on the resamples of the paired differences
        rng = np.random.default_rng(pooled_paired.SEED)
        for key, tag in pooled_paired.COHORTS:
            d = pooled_paired._draws(z, key, list(ck_methods), len(draws))
            ci, redrawn = pooled_auc(d, list(ck_methods), rng)
            print(f"  {tag}, {checkpoint_name(ck)}: pooled CI of each method's mean AUROC over {len(draws)} "
                  f"draw(s), {pooled_paired.N_BOOT} resamples, {redrawn} redrawn")
            for m in ck_methods:
                mu, lo, hi = ci[m]
                print(f"    {m:14s} {mu:.3f} [{lo:.3f}, {hi:.3f}]")
                bench.append({"restriction": name, "cohort": tag, "method": m, "checkpoint": _ckpt_label(m, ck),
                              "auroc_mean": round(mu, 3), "ci_lo": round(lo, 3), "ci_hi": round(hi, 3)})
        if "bttr" not in methods:
            continue
        if ck == DEFAULT_CHECKPOINT:
            contrasts = {m: c for m, c in pooled_paired.METHOD_CONTRASTS.items() if m in methods}
            zc = z
        else:
            contrasts = {m: c for m, c in pooled_paired.CHECKPOINT_CONTRASTS.items() if m in ck_methods}
            small = runs[DEFAULT_CHECKPOINT][1] if DEFAULT_CHECKPOINT in runs else None
            if small is None:
                raise RuntimeError("BTTR minus another checkpoint's probe needs the small checkpoint's run")
            zc = {k: v for k, v in small.items() if k.endswith(("|y", "|patient", "|bttr"))}
            zc.update({k: v for k, v in z.items() if k.rsplit("|", 1)[1] in contrasts})
        if not contrasts:
            continue
        print(f"\n  pooled_paired.pooled, {name}, {checkpoint_name(ck)}: over {len(draws)} draw(s)", flush=True)
        rows = pooled_paired.pooled(zc, contrasts, "baseline", np.random.default_rng(pooled_paired.SEED),
                                    n_draws=len(draws))
        for r in rows:
            paired.append({"restriction": name, "cohort": r["cohort"], "baseline": r["baseline"],
                           "checkpoint": _ckpt_label(r["baseline"], ck), "mean_delta": r["mean_delta"],
                           "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"], "frac_positive": r["frac_positive"],
                           "p_boot": r["p_boot"], "p_boot_at_floor": r["p_boot_at_floor"]})
    return bench, paired


def bh_adjust(p):
    """Benjamini-Hochberg adjusted p-values, in the order given."""
    p = np.asarray(p, dtype=float); n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    adj = p[order] * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty(n); out[order] = np.minimum(adj, 1.0)
    return out


def fisher_row(variable, kind, has_pos, has_ctrl):
    """Counts, shares and the two-sided Fisher exact p of a binary attribute in the two groups
    (no test when neither group carries it)."""
    a, n1, b, n2 = int(has_pos.sum()), len(has_pos), int(has_ctrl.sum()), len(has_ctrl)
    p = fisher_exact([[a, n1 - a], [b, n2 - b]])[1] if a + b > 0 else np.nan
    return {"variable": variable, "kind": kind, "n_pos": n1, "n_ctrl": n2, "count_pos": a, "count_ctrl": b,
            "share_pos": round(a / n1, 4), "share_ctrl": round(b / n2, 4), "median_pos": np.nan,
            "median_ctrl": np.nan, "test": "fisher_exact" if a + b > 0 else "", "p": p}


def _decimal_year(d):
    d = pd.Series(d).dropna()
    start = pd.to_datetime(d.dt.year.astype(str) + "-01-01")
    length = pd.to_datetime((d.dt.year + 1).astype(str) + "-01-01") - start
    return d.dt.year + (d - start) / length


def statement_lists():
    """The SCP statements of the comparison: the named ones, then STD_, STE_ and every
    statement of diagnostic class STTC in scp_statements.csv; and the STTC statement set."""
    st = pd.read_csv(config.PTBXL_DIR / "scp_statements.csv", index_col=0)
    sttc = [c for c in st.index if st.loc[c, "diagnostic_class"] == "STTC"]
    listed = list(NAMED_STATEMENTS)
    for c in list(ST_T_FORM_STATEMENTS) + sttc:
        if c not in listed:
            listed.append(c)
    return listed, set(sttc)


def units(frame, unit):
    """The comparison units of a group of records: one per record (unit = record), or one
    per patient (unit = patient) with the union of the codes and devices of the patient's
    records and the recording_date of the patient's first record (recording_date, then
    ecg_id). Columns codes (set), devices (set), recording_date."""
    f = frame.assign(devices=frame.device.apply(lambda d: {d}))[["ecg_id", "patient_id", "codes", "devices",
                                                                   "recording_date"]]
    if unit == "record":
        return f.reset_index(drop=True)
    if unit != "patient":
        raise ValueError(f"unknown unit {unit!r}")
    f = f.sort_values(["patient_id", "recording_date", "ecg_id"])
    return f.groupby("patient_id", sort=True).agg(
        codes=("codes", lambda s: set().union(*s)), devices=("devices", lambda s: set().union(*s)),
        recording_date=("recording_date", "first")).reset_index()


def group_rows(pos, ctrl, statements, sttc, tag, unit="record"):
    """Rows of the group comparison of one cohort in one unit, with the BH-adjusted p over
    its tested rows."""
    up, uc = units(pos, unit), units(ctrl, unit)
    rows = [fisher_row(c, "statement", up.codes.apply(lambda k: c in k), uc.codes.apply(lambda k: c in k))
            for c in statements]
    rows.append(fisher_row("STTC", "superclass", up.codes.apply(lambda k: bool(k & sttc)),
                           uc.codes.apply(lambda k: bool(k & sttc))))
    for dev in sorted(set().union(*up.devices) | set().union(*uc.devices)):
        rows.append(fisher_row(dev, "device", up.devices.apply(lambda s: dev in s),
                               uc.devices.apply(lambda s: dev in s)))
    dp, dc = up.recording_date.dropna(), uc.recording_date.dropna()
    p = mannwhitneyu(dp.astype("int64"), dc.astype("int64"), alternative="two-sided").pvalue
    rows.append({"variable": "recording_date", "kind": "date", "n_pos": len(dp), "n_ctrl": len(dc),
                 "count_pos": np.nan, "count_ctrl": np.nan, "share_pos": np.nan, "share_ctrl": np.nan,
                 "median_pos": round(float(_decimal_year(dp).median()), 2),
                 "median_ctrl": round(float(_decimal_year(dc).median()), 2), "test": "mannwhitneyu", "p": p})
    df = pd.DataFrame(rows)
    tested = df.p.notna()
    df["p_bh"] = np.nan
    df.loc[tested, "p_bh"] = bh_adjust(df.loc[tested, "p"].to_numpy())
    df.insert(0, "unit", unit)
    df.insert(0, "cohort", tag)
    return df


def write_csv(df, path, command):
    with open(path, "w") as f:
        f.write(f"# written by: {command}\n")
        df.to_csv(f, index=False)
    print(f"Wrote {path}")


def use_cache_dir(out_dir, checkpoints):
    """Point the HuBERT-ECG embedding caches at out_dir: each checkpoint's cache is copied
    from results/ into out_dir when out_dir has none, and embeddings_for reads and extends
    the copy."""
    for ck in checkpoints:
        name = checkpoint_file("hubert_emb.npz", ck)
        src, dst = config.RESULTS_DIR / name, out_dir / name
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
            print(f"copied {src} to {dst}")
    hubert_probe.EMB_CACHE_DIR = out_dir


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, nargs="+", default=list(range(N_SEEDS)))
    ap.add_argument("--methods", nargs="+", default=list(default_methods()))
    ap.add_argument("--restrictions", nargs="+", default=list(RESTRICTIONS), choices=RESTRICTIONS)
    ap.add_argument("--checkpoints", nargs="+", default=list(CHECKPOINTS), choices=CHECKPOINTS)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args(argv)
    partial = (args.draws != list(range(N_SEEDS)) or args.methods != list(default_methods())
               or args.restrictions != list(RESTRICTIONS) or args.checkpoints != list(CHECKPOINTS))
    if partial and args.out_dir is None:
        ap.error("a run with fewer draws, methods, restrictions or checkpoints than the defaults needs --out-dir")
    out_dir = args.out_dir or config.RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.out_dir is not None:
        use_cache_dir(out_dir, args.checkpoints)
    command = COMMAND + ("" if not partial else " " + " ".join(argv if argv is not None else sys.argv[1:]))

    db = load_db()
    counts = pd.DataFrame(count_rows(db))
    print("\n=== positives with earlier AF (an AFIB or AFLT record with an earlier recording_date) ===")
    print(counts.to_string(index=False))
    write_csv(counts, out_dir / "confounders_counts.csv", command)

    statements, sttc = statement_lists()
    groups = []
    for inc, tag, _ in COHORTS:
        pos, healthy = _afsr_frames(db, inc)
        ctrl = match_controls(pos, healthy, 0)
        for unit in ("record", "patient"):
            groups.append(group_rows(pos, ctrl, statements, sttc, tag, unit))
    groups = pd.concat(groups, ignore_index=True)
    print("\n=== group comparison, positives against the seed-0 controls (tested rows with p < 0.1) ===")
    print(groups[groups.p < 0.1].to_string(index=False))
    write_csv(groups, out_dir / "confounders_groups.csv", command)

    bench, paired = [], []
    for name in args.restrictions:
        b, p = benchmark_restriction(name, db, tuple(args.methods), list(args.draws), args.checkpoints)
        bench += b; paired += p
    write_csv(pd.DataFrame(bench), out_dir / "confounders_benchmark.csv", command)
    write_csv(pd.DataFrame(paired), out_dir / "confounders_paired.csv", command)


if __name__ == "__main__":
    main()
