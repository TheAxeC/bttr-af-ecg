"""Robustness of BTTR and the ridge logistic baseline to perturbed input, and the
false-positive and false-negative records of BTTR.

Perturbations. Every record of a draw is perturbed the same way whether its rows fall in
a training or a test fold: the perturbed tensor is built for the whole draw before the
outer folds are cut. The random numbers of a record come from a generator seeded by
(PERTURB_SEED, the perturbation, the level, the draw seed, the record's ecg_id), so each
draw has its own realisation of the perturbation of a record (a record that appears in
several draws is perturbed anew in each), and a rerun gives identical results. The pipeline is that
of core.preprocess.build_tensor(mode="median_beat"): preprocess.clean at the record's own
rate (100 Hz), R-peaks by preprocess.detect_rpeaks on the rhythm lead, the median over the
beats of the window BEAT_WINDOW_MS around each peak (65 x 12). The perturbations:
  - alignment_shift j (1, 2, 3 samples at 100 Hz): one shift of the R-peak alignment per
    record, an integer s drawn uniformly from [-j, j]; every beat of the record is cut from
    the window around peak + s, so the median beat is shifted by s samples and keeps its
    length (one shift for the whole record; the beats are not jittered one by one);
  - noise at SNR 20, 10 and 5 dB, on the median beat: white Gaussian noise added to each
    lead with variance P / 10^(SNR / 10), P the mean square of that lead of the median
    beat; an infinite SNR adds nothing;
  - wander a (0.1, 0.2, 0.5): residual baseline wander after the 0.5 Hz high-pass of
    preprocess.clean, a 0.3 Hz sinusoid of amplitude a times the lead's peak-to-peak of
    the unperturbed median beat, with one phase per record drawn from [0, 2 pi), added to
    the cleaned record before the median beat is formed (added to the raw record, most of
    it would be removed by that high-pass);
  - scale w (0.2): a per-lead gain applied after the per-lead normalisation of
    preprocess.clean, each lead of the cleaned record multiplied by a factor drawn
    uniformly from [1 - w, 1 + w] before the median beat is formed (on raw input the
    pipeline removes any lead gain by construction, since clean normalises each lead).
alignment_shift 0, an infinite SNR, wander 0 and scale 0 give the unperturbed tensor
exactly, at every draw seed.

Models and metric. BTTR (K = 8) and the ridge logistic baseline ("linear") are scored by
experiments.final_eval.oof, the scoring of final_eval and benchmark_draws: patient-grouped
StratifiedGroupKFold(5, shuffle, fold seed = draw seed), each fold's test decision scores
z-scored by core.evaluate.fold_rescale with the same model's scores on that fold's training
rows, then pooled over the folds. On the AFIB cohort, over the ten control draws (seeds 0
to 9), for each perturbation and level: the ten-draw mean of the pooled out-of-fold AUROC;
the pooled paired 95% CI of the ten-draw mean AUROC difference perturbed minus unperturbed
for each model (the resamples of experiments.pooled_paired.patient_resamples: one patient
resample applied to every draw, N_BOOT valid resamples from a generator seeded with SEED,
a resample that leaves a draw with no rows or one class redrawn and counted; since each
draw has its own realisation of the perturbation, the interval covers both the patient
resampling and the variation between realisations); and the map similarity, the Pearson r between the
map of a fit on all records of the draw on perturbed input and the fit on unperturbed
input of the same draw, averaged over the draws. The map of BTTR is sum_k |b_k| |W_k|
(time x lead, the map whose time mean is the per-lead profile of
experiments.run_analyses.map_stability); the map of linear is |coefficient| on the
unstandardised tensor (coef_map_raw, the scale of BTTR's maps). Two r are reported: on the
per-lead profile (the time mean of the map normalised to sum 1) and on the full time by
lead map.

Errors. On the seed-0 draw of each cohort, BTTR's pooled out-of-fold scores on the
unperturbed input are thresholded at the value that maximises Youden's J = TPR - FPR (the
highest such threshold when several tie), chosen on the same pooled out-of-fold scores it
is applied to (in-sample; column threshold_note says so); a record is called positive when its score is at
or above it. The false positives (FP), false negatives (FN), true positives (TP) and true
negatives (TN) are described by age, sex (PTB-XL: 0 male, 1 female), heart rate (60 over
the mean RR interval of the R-peaks preprocess.detect_rpeaks finds on the cleaned rhythm
lead), recording device and the presence of the SCP statements DIG, LNGQT, PAC and LPR and
of any statement of the ST-T group (diagnostic_class STTC in scp_statements.csv), each
statement at any likelihood (the ST-T group contains DIG and LNGQT): counts, the share
of all records of the cohort on the rows of attribute records (column share_of_records)
and the share within the group elsewhere (column share_in_group), mean and SD of the
continuous attributes. PTB-XL codes ages above 89 as 300: those records are counted in the
row age_over_89 and left out of the age mean and SD.

Usage: python -m experiments.robustness [--quick] [--out-dir DIR]
Writes results/robustness.csv, results/robustness_errors.csv and
results/robustness_error_records.csv; each row names the command that made it.
--quick: two draws and the first level of each perturbation, for the small local test;
its rows carry the --quick command.
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from core import baselines as bl
from core import config
from core import preprocess as pp
from core.bttr_model import BTTRClassifier
from experiments import final_eval
from experiments.harden_afsr import N_SEEDS, _afsr_frames, _build_recs, load_db
from experiments.pooled_paired import N_BOOT, SEED, _mean_diff, patient_resamples

MODELS = ("bttr", "linear")
PERTURB_SEED = 20261212
WANDER_HZ = 0.3
KINDS = ("alignment_shift", "noise", "wander", "scale")
LEVELS = {"alignment_shift": (1, 2, 3), "noise": (20.0, 10.0, 5.0), "wander": (0.1, 0.2, 0.5), "scale": (0.2,)}
NULL_LEVEL = {"alignment_shift": 0, "noise": float("inf"), "wander": 0.0, "scale": 0.0}
UNITS = {"alignment_shift": "samples at 100 Hz, shift in [-j, j]", "noise": "SNR dB on the median beat",
         "wander": "0.3 Hz amplitude / beat peak-to-peak", "scale": "per-lead factor in [1 - w, 1 + w]",
         "none": ""}
NOTES = {"alignment_shift": "one shift of the R-peak alignment per record, the same for every beat of it",
         "noise": "white Gaussian noise per lead on the median beat",
         "wander": "residual wander after the 0.5 Hz high-pass: added to the cleaned record before the median beat",
         "scale": "per-lead gain applied after clean's per-lead normalisation (on raw input the pipeline "
                  "removes any lead gain by construction)",
         "none": "unperturbed median beat"}
THRESHOLD_NOTE = "Youden J on the same pooled out-of-fold scores (in-sample)"
SCP_FLAGS = ("DIG", "LNGQT", "PAC", "LPR")
AGE_CODED_OVER_89 = 300   # PTB-XL codes every age above 89 as 300
COHORTS = ((False, "AFIB (primary)", "afib"), (True, "AFIB+AFLT (secondary)", "aflt"))


# ---- perturbations ----------------------------------------------------------- #
def _window(fs):
    return int(pp.BEAT_WINDOW_MS[0] / 1000 * fs), int(pp.BEAT_WINDOW_MS[1] / 1000 * fs)


def median_beat(full, fs, shift=0):
    """Median beat of a cleaned (T, L) record with the alignment point moved by `shift`
    samples: the computation of preprocess._median_beat, each beat cut from the window
    around peak + shift. shift = 0 gives preprocess._median_beat exactly."""
    lead = config.LEAD_NAMES.index(config.RHYTHM_LEAD)
    a, b = _window(fs)
    peaks = pp.detect_rpeaks(full[:, lead], fs) + int(shift)
    beats = [full[p - a:p + b] for p in peaks if p - a >= 0 and p + b <= len(full)]
    if not beats:
        return np.zeros((a + b, full.shape[1]), dtype=full.dtype)
    return np.median(np.stack(beats, 0), axis=0)


def draw_shift(rng, j):
    """One integer drawn uniformly from [-j, j]."""
    return int(rng.integers(-int(j), int(j) + 1))


def add_noise(x, snr_db, rng):
    """x plus white Gaussian noise per lead (column) at the SNR snr_db, the signal power of
    a lead being its mean square. An infinite SNR returns x unchanged."""
    x = np.asarray(x)
    if not np.isfinite(snr_db):
        return x.copy()
    power = np.mean(x.astype(np.float64) ** 2, axis=0)
    sd = np.sqrt(power / 10.0 ** (snr_db / 10.0))
    return x + rng.standard_normal(x.shape) * sd[None, :]


def add_wander(full, fs, amp, p2p, rng):
    """full plus a WANDER_HZ sinusoid with one random phase, of amplitude amp * p2p per lead."""
    phase = rng.uniform(0.0, 2.0 * np.pi)
    t = np.arange(full.shape[0]) / fs
    return full + np.sin(2.0 * np.pi * WANDER_HZ * t + phase)[:, None] * (amp * np.asarray(p2p))[None, :]


def scale_leads(full, w, rng):
    """Each lead of full multiplied by a factor drawn uniformly from [1 - w, 1 + w]."""
    f = rng.uniform(1.0 - w, 1.0 + w, size=full.shape[1])
    return full * f[None, :]


def record_rng(record_id, kind, level, draw_seed):
    """The generator of one record under one perturbation and level in one draw: seeded by
    (PERTURB_SEED, the perturbation, the level, the draw seed, the ecg_id), so each draw has
    its own realisation and the same draw seed gives the same one."""
    key = int(round(float(level) * 1000)) if np.isfinite(float(level)) else 0
    return np.random.default_rng([PERTURB_SEED, KINDS.index(kind), key, int(draw_seed), int(record_id)])


def perturbed_beat(full, fs, kind, level, rng):
    """The (T_beat, L) median beat of one cleaned record under one perturbation."""
    if kind == "alignment_shift":
        return median_beat(full, fs, draw_shift(rng, level))
    base = median_beat(full, fs, 0)
    if kind == "noise":
        return add_noise(base, level, rng)
    if kind == "wander":
        return median_beat(add_wander(full, fs, level, np.ptp(base, axis=0), rng), fs, 0)
    if kind == "scale":
        return median_beat(scale_leads(full, level, rng), fs, 0)
    raise ValueError(f"unknown perturbation {kind!r}")


def cleaned(rec, cache=None):
    """preprocess.clean of a record at its own rate, the input of the median beat; cached by record id."""
    if cache is not None and rec.record_id in cache:
        return cache[rec.record_id]
    full = pp.clean(rec.signal, rec.fs, decimate_factor=1)
    if cache is not None:
        cache[rec.record_id] = full
    return full


def perturbed_tensor(recs, kind, level, draw_seed, cache=None):
    """(N, T_beat, L) tensor of the records under one perturbation in the draw of seed
    draw_seed; kind None is the unperturbed median beat. Each record's beat depends on that
    record and the draw seed alone."""
    mats = []
    for r in recs:
        full = cleaned(r, cache)
        mats.append(median_beat(full, r.fs, 0) if kind is None
                    else perturbed_beat(full, r.fs, kind, level, record_rng(r.record_id, kind, level, draw_seed)))
    shapes = {m.shape for m in mats}
    if len(shapes) != 1:
        raise ValueError(f"perturbed_tensor({kind!r}, {level}): beats of differing shapes {sorted(shapes)}")
    return np.stack(mats, axis=0).astype(np.float64)


# ---- maps -------------------------------------------------------------------- #
def importance_map(model, T, y, g):
    """The (time x lead) map of a fit on every record of a draw (see the module docstring)."""
    if model == "bttr":
        maps, b = BTTRClassifier(nfactor=final_eval.K).fit(T, y).block_maps()
        return np.sum(np.abs(maps) * np.abs(b)[:, None, None], axis=0)
    if model == "linear":
        return np.abs(bl.linear_fit(T, y, g).coef_map_raw())
    raise ValueError(model)


def map_similarity(m_pert, m_base):
    """(Pearson r of the per-lead profiles, Pearson r of the full maps)."""
    prof = [m.mean(axis=0) / m.mean(axis=0).sum() for m in (m_pert, m_base)]
    return (float(np.corrcoef(prof[0], prof[1])[0, 1]),
            float(np.corrcoef(m_pert.ravel(), m_base.ravel())[0, 1]))


# ---- pooled paired CI -------------------------------------------------------- #
def pooled_delta(draws, contrasts, rng, n_boot=N_BOOT):
    """Point estimate, 95% CI and fraction positive of the mean over the draws of the AUROC
    difference of each contrast, by the pooled patient bootstrap over the draws given.

    The resamples are those of experiments.pooled_paired.patient_resamples: patients drawn
    with replacement from the union of the patients of all draws, the same resample applied
    to every draw, an attempt that leaves any draw with no rows or one class redrawn and
    counted, so the interval rests on exactly n_boot valid resamples. The point estimate is
    the mean over the draws of the difference on all rows (_mean_diff); the CI is the 2.5
    and 97.5 percentile of the resampled means, the fraction the share of them above zero.
    Returns ({contrast: (point, lo, hi, fraction)}, number redrawn)."""
    point = _mean_diff(draws, [np.arange(len(d["y"])) for d in draws], contrasts)
    resamples, redrawn = patient_resamples(draws, rng, n_boot)
    boot = {c: [] for c in contrasts}
    for idx in resamples:
        res = _mean_diff(draws, idx, contrasts)
        for c in contrasts:
            boot[c].append(res[c])
    print(f"  pooled bootstrap: {n_boot} resamples over {len(draws)} draws, {redrawn} with a single-class draw redrawn")
    out = {}
    for c in contrasts:
        v = np.array(boot[c]); lo, hi = np.percentile(v, [2.5, 97.5])
        out[c] = (point[c], float(lo), float(hi), float(np.mean(v > 0)))
    return out, redrawn


# ---- errors ------------------------------------------------------------------ #
def youden_threshold(y, s):
    """The score threshold that maximises TPR - FPR (a record is positive at score >= it);
    of tied thresholds the highest."""
    fpr, tpr, thr = roc_curve(y, s, drop_intermediate=False)
    j = tpr - fpr
    return float(thr[int(np.argmax(j))])


def confusion_groups(y, s, thr):
    """TP, FP, TN or FN of each record at the threshold."""
    pred = np.asarray(s) >= thr
    y = np.asarray(y).astype(bool)
    return np.where(pred & y, "TP", np.where(pred & ~y, "FP", np.where(~pred & ~y, "TN", "FN")))


def heart_rate(full, fs):
    """60 over the mean RR interval of the R-peaks on the cleaned rhythm lead; NaN with fewer than two peaks."""
    peaks = pp.detect_rpeaks(full[:, config.LEAD_NAMES.index(config.RHYTHM_LEAD)], fs)
    return float(60.0 / np.mean(np.diff(peaks) / fs)) if len(peaks) >= 2 else float("nan")


def sttc_codes():
    st = pd.read_csv(config.PTBXL_DIR / "scp_statements.csv", index_col=0)
    return set(st.index[st.diagnostic_class == "STTC"])


def record_attributes(recs, db, cache, sttc):
    """One row per record: ecg_id, patient_id, label, age, sex, heart rate, device, the SCP flags."""
    meta = db.set_index("ecg_id")
    rows = []
    for r in recs:
        m = meta.loc[int(r.record_id)]
        row = {"ecg_id": int(r.record_id), "patient_id": r.patient_id, "label": r.label, "age": float(m.age),
               "sex": int(m.sex), "heart_rate": heart_rate(cleaned(r, cache), r.fs), "device": str(m.device).strip()}
        for code in SCP_FLAGS:
            row[code] = int(code in m.codes)
        row["ST-T"] = int(bool(m.codes & sttc))
        rows.append(row)
    return pd.DataFrame(rows)


def error_tables(tag, attrs, s, groups, thr, command):
    """Rows of robustness_errors.csv for one cohort and the FP and FN records of it."""
    attrs = attrs.assign(score=s, group=groups)
    rows = []
    for grp in ("TP", "TN", "FP", "FN"):
        sub = attrs[attrs.group == grp]
        n = len(sub)
        base = {"cohort": tag, "threshold": thr, "threshold_note": THRESHOLD_NOTE, "group": grp, "n_group": n,
                "share_of_records": np.nan, "command": command}
        rows.append({**base, "attribute": "records", "level": "", "count": n, "share_of_records": n / len(attrs),
                     "share_in_group": np.nan, "mean": np.nan, "sd": np.nan})
        coded = sub.age >= AGE_CODED_OVER_89
        c = int(coded.sum())
        rows.append({**base, "attribute": "age_over_89", "level": "coded 300", "count": c,
                     "share_in_group": c / n if n else np.nan, "mean": np.nan, "sd": np.nan})
        for col in ("age", "heart_rate"):
            v = (sub.age[~coded] if col == "age" else sub[col]).dropna()
            rows.append({**base, "attribute": col, "level": "", "count": len(v), "share_in_group": np.nan,
                         "mean": float(v.mean()) if len(v) else np.nan,
                         "sd": float(v.std(ddof=0)) if len(v) else np.nan})
        for col, levels in (("sex", sorted(attrs.sex.unique())), ("device", sorted(attrs.device.unique()))):
            for lv in levels:
                c = int((sub[col] == lv).sum())
                rows.append({**base, "attribute": col, "level": str(lv), "count": c,
                             "share_in_group": c / n if n else np.nan, "mean": np.nan, "sd": np.nan})
        for col in SCP_FLAGS + ("ST-T",):
            c = int(sub[col].sum())
            rows.append({**base, "attribute": col, "level": "present", "count": c,
                         "share_in_group": c / n if n else np.nan, "mean": np.nan, "sd": np.nan})
    order = ["cohort", "threshold", "threshold_note", "group", "n_group", "attribute", "level", "count",
             "share_of_records", "share_in_group", "mean", "sd", "command"]
    rows = [{k: r[k] for k in order} for r in rows]
    err = attrs[attrs.group.isin(["FP", "FN"])].rename(columns={"group": "error"})
    err = err.assign(cohort=tag, threshold=thr, threshold_note=THRESHOLD_NOTE, command=command)
    cols = ["cohort", "ecg_id", "patient_id", "label", "error", "score", "threshold", "threshold_note", "age", "sex", "heart_rate",
            "device", *SCP_FLAGS, "ST-T", "command"]
    return rows, err[cols]


# ---- driver ------------------------------------------------------------------ #
def conditions(quick):
    """(kind, level) of every perturbation run, the unperturbed input first."""
    out = [(None, None)]
    for kind in KINDS:
        out += [(kind, lv) for lv in (LEVELS[kind][:1] if quick else LEVELS[kind])]
    return out


def _name(model, kind, level):
    return f"{model}|{kind or 'none'}|{'' if kind is None else level}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="two draws and the first level of each perturbation")
    ap.add_argument("--out-dir", default=str(config.RESULTS_DIR), help="folder of the three CSVs")
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    command = "python -m experiments.robustness" + (" --quick" if args.quick else "")
    n_draws = 2 if args.quick else N_SEEDS
    conds = conditions(args.quick)
    config.TENSORISATION = "median_beat"
    db = load_db()
    sttc = sttc_codes()
    cache = {}

    # ---- AFIB cohort: perturbed refits over the draws
    pos, healthy = _afsr_frames(db, False)
    draws, maps_r = [], {}
    seed0 = {}
    for seed in range(n_draws):
        recs = _build_recs(pos, healthy, seed)
        y = np.array([r.label for r in recs]); g = np.array([r.patient_id for r in recs])
        d = {"y": y, "g": g, "s": {}}
        base_maps = {}
        for kind, level in conds:
            T = perturbed_tensor(recs, kind, level, seed, cache)
            if kind is None and not np.array_equal(T, pp.build_tensor(recs, mode="median_beat")):
                raise RuntimeError("the unperturbed tensor differs from preprocess.build_tensor(mode='median_beat')")
            for model in MODELS:
                name = _name(model, kind, level)
                d["s"][name] = final_eval.oof(model, recs, T, None, y, g, fold_seed=seed)
                m = importance_map(model, T, y, g)
                if kind is None:
                    base_maps[model] = m
                else:
                    maps_r.setdefault(name, []).append(map_similarity(m, base_maps[model]))
            print(f"  AFIB draw {seed} {kind or 'none'} {'' if kind is None else level}: " + "  ".join(
                f"{mo}={roc_auc_score(y, d['s'][_name(mo, kind, level)]):.3f}" for mo in MODELS), flush=True)
        draws.append(d)
        if seed == 0:
            seed0 = {"recs": recs, "y": y, "s": d["s"][_name("bttr", None, None)]}

    contrasts = {_name(mo, k, lv): (_name(mo, k, lv), _name(mo, None, None))
                 for k, lv in conds if k is not None for mo in MODELS}
    deltas, _ = pooled_delta(draws, contrasts, np.random.default_rng(SEED))
    rows = []
    for kind, level in conds:
        for model in MODELS:
            name = _name(model, kind, level)
            aucs = np.array([roc_auc_score(d["y"], d["s"][name]) for d in draws])
            base = np.array([roc_auc_score(d["y"], d["s"][_name(model, None, None)]) for d in draws])
            row = {"cohort": "AFIB (primary)", "model": model, "perturbation": kind or "none",
                   "level": np.nan if kind is None else level, "level_unit": UNITS[kind or "none"],
                   "perturbation_note": NOTES[kind or "none"],
                   "n_draws": len(draws), "auroc_mean": float(aucs.mean()), "auroc_sd": float(aucs.std(ddof=0)),
                   "auroc_mean_unperturbed": float(base.mean())}
            if kind is None:
                row.update({"delta_mean": np.nan, "delta_ci_lo": np.nan, "delta_ci_hi": np.nan,
                            "delta_frac_positive": np.nan, "map_r_profile_mean": np.nan, "map_r_profile_sd": np.nan,
                            "map_r_full_mean": np.nan, "map_r_full_sd": np.nan})
            else:
                pt, lo, hi, fr = deltas[name]
                r = np.array(maps_r[name])
                row.update({"delta_mean": pt, "delta_ci_lo": lo, "delta_ci_hi": hi, "delta_frac_positive": fr,
                            "map_r_profile_mean": float(r[:, 0].mean()), "map_r_profile_sd": float(r[:, 0].std(ddof=0)),
                            "map_r_full_mean": float(r[:, 1].mean()), "map_r_full_sd": float(r[:, 1].std(ddof=0))})
            row["command"] = command
            rows.append(row)
    rob = pd.DataFrame(rows)
    rob.to_csv(out_dir / "robustness.csv", index=False)
    print("\n" + rob.drop(columns=["cohort", "level_unit", "perturbation_note", "command"]).round(3).to_string(index=False))

    # ---- errors on the seed-0 draw of each cohort, unperturbed input, BTTR
    err_rows, err_recs = [], []
    for inc, tag, _key in COHORTS:
        if inc:
            p2, h2 = _afsr_frames(db, True)
            recs = _build_recs(p2, h2, 0)
            y = np.array([r.label for r in recs]); g = np.array([r.patient_id for r in recs])
            s = final_eval.oof("bttr", recs, perturbed_tensor(recs, None, None, 0, cache), None, y, g, fold_seed=0)
        else:
            recs, y, s = seed0["recs"], seed0["y"], seed0["s"]
        thr = youden_threshold(y, s)
        grp = confusion_groups(y, s, thr)
        attrs = record_attributes(recs, db, cache, sttc)
        rws, er = error_tables(tag, attrs, s, grp, thr, command)
        err_rows += rws; err_recs.append(er)
        counts = {k: int((grp == k).sum()) for k in ("TP", "FP", "TN", "FN")}
        print(f"\n{tag} seed 0: BTTR AUROC {roc_auc_score(y, s):.3f}, Youden threshold {thr:.3f}, {counts}")
    errs = pd.DataFrame(err_rows)
    errs.to_csv(out_dir / "robustness_errors.csv", index=False)
    pd.concat(err_recs).to_csv(out_dir / "robustness_error_records.csv", index=False)
    print(f"\nWrote {out_dir / 'robustness.csv'}, {out_dir / 'robustness_errors.csv'} and "
          f"{out_dir / 'robustness_error_records.csv'}")


if __name__ == "__main__":
    main()
