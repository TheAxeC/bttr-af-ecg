"""Small local test of the AF-in-SR data split (cohorts, matching, folds, manifests, tensors).

Run from code/:  python3 -u -m tests.test_data_split

Builds both cohorts from ~/data/ptb-xl/ptbxl_database.csv and checks:
- the counts of seeds 0 and 1;
- the positive rule, re-derived record by record independently of _afsr_frames: an
  SR-coded record with no AFIB/AFLT code of its own and an event record of another
  ecg_id dated 0 to PRED_WINDOW_DAYS days after it;
- the control rule;
- nearest-age same-sex matching, walked turn by turn in the seeded order;
- the manifests of all ten seeds against the cohort builder and the outer split of
  evaluate_method, with patient-disjoint folds;
- age alone as a score;
- the median_beat and window tensors of five 100 Hz records and the time axes.
Prints each check with PASS or FAIL, one INFO line with the R-peak alignment
measurement, and ends with ALL PASS or with the number of failed checks. Writes no file.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from core import config
from core import preprocess as pp
from experiments.harden_afsr import NEG_RATIO, N_SEEDS, _afsr_frames, _build_recs, load_db, match_controls

SEEDS = (0, 1)
EXPECTED = {False: (42, 37, 126), True: (50, 44, 150)}   # positives, positive patients, controls
COHORT = {False: "afib", True: "aflt"}
SELF_CODED_AFLT = {347, 5252, 8265, 8953, 11343}         # SR records that carry an AFLT code themselves
MANIFEST_COLS = ["seed", "ecg_id", "patient_id", "label", "age", "sex", "recording_date", "days_to_af", "fold"]
AF_ANY = {"AFIB", "AFLT"}

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        failures.append(name)


def event_records(db: pd.DataFrame, include_flutter: bool) -> dict[float, list[tuple[int, pd.Timestamp]]]:
    ev_codes = AF_ANY if include_flutter else {"AFIB"}
    events: dict[float, list[tuple[int, pd.Timestamp]]] = {}
    for eid, pid, date, codes in zip(db.ecg_id, db.patient_id, db.recording_date, db.codes):
        if codes & ev_codes:
            events.setdefault(pid, []).append((int(eid), date))
    return events


def in_window(sr_id: int, sr_date: pd.Timestamp, evs: list[tuple[int, pd.Timestamp]]) -> bool:
    return any(eid != sr_id and 0 <= (d - sr_date).days <= config.PRED_WINDOW_DAYS for eid, d in evs)


def positives_by_rule(db: pd.DataFrame, include_flutter: bool) -> set[int]:
    events = event_records(db, include_flutter)
    out = set()
    for eid, pid, date, codes in zip(db.ecg_id, db.patient_id, db.recording_date, db.codes):
        if "SR" in codes and not (codes & AF_ANY) and in_window(int(eid), date, events.get(pid, [])):
            out.add(int(eid))
    return out


def nearest_age_walk(pos: pd.DataFrame, healthy: pd.DataFrame, picked: set[int], seed: int) -> tuple[bool, str]:
    """Walk the positives in the seeded order. At each turn the NEG_RATIO controls must be
    the nearest-age unused same-sex candidates: every candidate strictly nearer than the
    NEG_RATIO-th distance is in the drawn set, and the rest come from candidates at that
    distance that are in the drawn set. Tied candidates share sex and age, so which of
    them is taken does not change any later turn."""
    order = pos.iloc[np.random.default_rng(seed).permutation(len(pos))]
    cand = healthy.set_index("ecg_id")[["sex", "age"]]
    unused = set(cand.index)
    for _, r in order.iterrows():
        pool = cand.loc[sorted(i for i in unused if cand.at[i, "sex"] == r.sex)]
        dist = (pool.age - r.age).abs()
        d_k = np.sort(dist.to_numpy())[NEG_RATIO - 1]
        nearer = set(dist[dist < d_k].index)
        if not nearer <= picked:
            return False, f"ecg_id {r.ecg_id}: a nearer candidate was not drawn"
        tied = sorted(i for i in dist[dist == d_k].index if i in picked)
        need = NEG_RATIO - len(nearer)
        if len(tied) < need:
            return False, f"ecg_id {r.ecg_id}: {need} needed at distance {d_k}, {len(tied)} drawn"
        unused -= nearer | set(tied[:need])
    used = set(cand.index) - unused
    return used == picked, f"{len(used)} walked, {len(picked)} drawn"


def outer_folds(y: np.ndarray, groups: np.ndarray, seed: int) -> np.ndarray:
    """The outer fold of each row under the split of core.evaluate.evaluate_method."""
    skf = StratifiedGroupKFold(n_splits=config.CV_N_SPLITS, shuffle=True, random_state=seed)
    fold = np.full(len(y), -1)
    for k, (_, te) in enumerate(skf.split(np.zeros(len(y)), y, groups)):
        fold[te] = k
    return fold


def main() -> int:
    db = load_db()
    any_af_pat = set(db[db.codes.apply(lambda k: bool(k & AF_ANY))].patient_id)
    first_sr = (db[db.codes.apply(lambda k: "SR" in k)].sort_values("ecg_id")
                .groupby("patient_id").ecg_id.first())
    dbi = db.set_index("ecg_id")

    for inc in (False, True):
        tag = COHORT[inc]
        pos, healthy = _afsr_frames(db, inc)
        n_pos, n_pat, n_ctrl = EXPECTED[inc]
        print(f"\n== cohort {tag} ==", flush=True)

        # positive rule
        rule = positives_by_rule(db, inc)
        check(f"{tag}: positives equal the rule re-derived record by record",
              rule == set(pos.ecg_id.astype(int)), f"{len(rule)} by rule, {len(pos)} built")
        check(f"{tag}: no positive carries an AFIB or AFLT code itself",
              not pos.codes.apply(lambda k: bool(k & AF_ANY)).any())
        events = event_records(db, inc)
        check(f"{tag}: each positive has an event record of another ecg_id 0 to {config.PRED_WINDOW_DAYS} days after it",
              all(in_window(int(e), d, events.get(p, [])) for e, p, d in zip(pos.ecg_id, pos.patient_id, pos.recording_date)))
        check(f"{tag}: none of ecg_id {sorted(SELF_CODED_AFLT)} is a positive",
              not (set(pos.ecg_id.astype(int)) & SELF_CODED_AFLT))

        # control rule
        check(f"{tag}: no control candidate patient has an AFIB or AFLT record",
              not (set(healthy.patient_id) & any_af_pat), f"{len(healthy)} candidates")
        check(f"{tag}: one candidate per patient, its lowest-ecg_id SR record",
              healthy.patient_id.is_unique
              and (healthy.set_index("patient_id").ecg_id == first_sr.loc[healthy.patient_id]).all())

        draws = {}
        for seed in SEEDS:
            neg = match_controls(pos, healthy, seed)
            draws[seed] = neg
            check(f"{tag} seed {seed}: {n_pos} positives from {n_pat} patients, {n_ctrl} controls",
                  (len(pos), pos.patient_id.nunique(), len(neg)) == (n_pos, n_pat, n_ctrl),
                  f"got {len(pos)}, {pos.patient_id.nunique()}, {len(neg)}")
            check(f"{tag} seed {seed}: controls unique records and unique patients, none with AFIB/AFLT",
                  neg.ecg_id.is_unique and neg.patient_id.is_unique and not (set(neg.patient_id) & any_af_pat))
            check(f"{tag} seed {seed}: match_controls gives the same draw twice",
                  list(match_controls(pos, healthy, seed).ecg_id) == list(neg.ecg_id))
            ok, detail = nearest_age_walk(pos, healthy, set(neg.ecg_id), seed)
            check(f"{tag} seed {seed}: each turn takes the {NEG_RATIO} nearest-age unused same-sex candidates",
                  ok, detail)
        check(f"{tag}: seeds 0 and 1 give different control draws",
              set(draws[0].ecg_id) != set(draws[1].ecg_id),
              f"{len(set(draws[0].ecg_id) & set(draws[1].ecg_id))} of {n_ctrl} shared")

        # manifests, all ten seeds
        man = pd.read_csv(config.MANIFEST_DIR / f"afsr_{tag}_draws.csv")
        check(f"{tag}: manifest has the columns {MANIFEST_COLS}", list(man.columns) == MANIFEST_COLS)
        check(f"{tag}: manifest holds seeds 0..{N_SEEDS - 1}", sorted(man.seed.unique()) == list(range(N_SEEDS)))
        rows_ok, fold_ok, disj_ok, age_ok, meta_ok, dd_ok = [], [], [], [], [], []
        for seed in range(N_SEEDS):
            ms = man[man.seed == seed].reset_index(drop=True)
            neg = match_controls(pos, healthy, seed)
            sub = pd.concat([pos.assign(label=1), neg.assign(label=0)])
            rows_ok.append(list(ms.ecg_id) == list(sub.ecg_id) and list(ms.label) == list(sub.label)
                           and list(ms.patient_id) == list(sub.patient_id.astype(int)))
            y = sub.label.to_numpy()
            fold_ok.append((ms.fold.to_numpy() == outer_folds(y, sub.patient_id.astype(str).to_numpy(), seed)).all())
            disj_ok.append((ms.groupby("patient_id").fold.nunique() == 1).all())
            age_ok.append(abs(roc_auc_score(ms.label, ms.age) - 0.5) < 5e-4)
            meta_ok.append(np.allclose(ms.age.to_numpy(), dbi.loc[ms.ecg_id, "age"].to_numpy())
                           and (ms.sex.to_numpy() == dbi.loc[ms.ecg_id, "sex"].to_numpy()).all()
                           and (ms.recording_date.to_numpy()
                                == dbi.loc[ms.ecg_id, "recording_date"].dt.strftime("%Y-%m-%d").to_numpy()).all())
            dd = ms.days_to_af
            dd_ok.append(dd[ms.label == 1].between(0, config.PRED_WINDOW_DAYS).all() and dd[ms.label == 0].isna().all())
        check(f"{tag}: manifest rows of seeds 0..9 equal pos + match_controls of that seed, in order",
              all(rows_ok), f"{sum(rows_ok)} of {N_SEEDS}")
        check(f"{tag}: manifest fold of seeds 0..9 equals the outer fold of evaluate_method",
              all(fold_ok), f"{sum(fold_ok)} of {N_SEEDS}")
        check(f"{tag}: every patient in one fold only, seeds 0..9 (train and test patients disjoint)",
              all(disj_ok), f"{sum(disj_ok)} of {N_SEEDS}")
        check(f"{tag}: age alone gives AUROC 0.500 on seeds 0..9", all(age_ok), f"{sum(age_ok)} of {N_SEEDS}")
        check(f"{tag}: manifest age, sex, recording_date equal ptbxl_database.csv, seeds 0..9", all(meta_ok))
        check(f"{tag}: manifest days_to_af in 0..{config.PRED_WINDOW_DAYS} for positives, empty for controls",
              all(dd_ok))

        recs = _build_recs(pos, healthy, 0)
        m0 = man[man.seed == 0].reset_index(drop=True)
        built = pd.DataFrame({"ecg_id": [int(r.record_id) for r in recs],
                              "patient_id": [int(float(r.patient_id)) for r in recs],
                              "label": [r.label for r in recs]})
        check(f"{tag}: manifest seed-0 rows equal _build_recs seed 0 (ecg_id, patient_id, label, order)",
              m0[["ecg_id", "patient_id", "label"]].equals(built), f"{len(m0)} vs {len(built)} rows")
        g = np.array([r.patient_id for r in recs])
        check(f"{tag}: manifest seed-0 fold equals the outer fold on _build_recs groups",
              (m0.fold.to_numpy() == outer_folds(built.label.to_numpy(), g, 0)).all())

        # tensors of five 100 Hz records
        if not inc:
            five = recs[:3] + recs[-2:]
            check("five records are at 100 Hz", all(r.fs == config.LOWRES_FS for r in five))
            X = pp.build_tensor(five, mode="median_beat")
            check("median_beat tensor of five records is (5, 65, 12)", X.shape == (5, 65, 12), f"{X.shape}")
            alone = np.stack([pp.build_tensor([r], mode="median_beat")[0] for r in five])
            check("each record's median_beat equals its tensor built alone (no cross-record statistic)",
                  np.array_equal(X, alone))
            check("median_beat rows do not depend on the order of the records",
                  np.array_equal(X, pp.build_tensor(five[::-1], mode="median_beat")[::-1]))
            W = pp.build_tensor(five, mode="window")
            check("window tensor of five 100 Hz records is (5, 1000, 12)", W.shape == (5, 1000, 12), f"{W.shape}")
            check("window tensor equals clean() at the record's own 100 Hz rate",
                  np.array_equal(W[0], pp.clean(five[0].signal, five[0].fs, decimate_factor=1)))
            tb = pp.time_axis_seconds(65, "median_beat")
            check("time_axis_seconds(65, 'median_beat') is -0.25 + k/100, ending at 0.39",
                  np.allclose(tb, -0.25 + np.arange(65) / 100) and np.isclose(tb[-1], 0.39), f"{tb[0]:.2f} .. {tb[-1]:.2f}")
            check("time_axis_seconds(65, 'median_beat_rr') equals the median_beat axis",
                  np.array_equal(pp.time_axis_seconds(65, "median_beat_rr"), tb))
            check("time_axis_seconds(325, 'median_beat') is -0.25 + k/500",
                  np.allclose(pp.time_axis_seconds(325, "median_beat"), -0.25 + np.arange(325) / 500))
            seg = [int(((tb >= lo) & (tb < hi)).sum()) for lo, hi in ((-0.25, -0.05), (-0.05, 0.05), (0.05, 0.15), (0.15, 0.40))]
            check("median_beat axis puts 20/10/10/25 samples in the atrial/QRS/ST/T windows of weight_fractions.py",
                  seg == [20, 10, 10, 25], seg)
            check("time_axis_seconds(1000, 'window') is k/100",
                  np.allclose(pp.time_axis_seconds(1000, "window"), np.arange(1000) / 100))

            # R-peak alignment, a measurement: lead-II median beat of the seed-0 draw, offset of
            # the largest absolute value within +/-100 ms (10 samples) of the alignment index 25
            Xall = pp.build_tensor(recs, mode="median_beat")[:, :, config.LEAD_NAMES.index("II")]
            off = np.abs(np.argmax(np.abs(Xall[:, 15:36]), axis=1) + 15 - 25)
            print(f"INFO  R-peak alignment, seed-0 afib draw: largest |lead II| within +/-100 ms of the "
                  f"alignment point lies within 1 sample (10 ms) for {int((off <= 1).sum())} of {len(off)} "
                  f"records, within 2 samples for {int((off <= 2).sum())}", flush=True)

    print()
    if failures:
        print(f"{len(failures)} FAILED: " + "; ".join(failures))
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
