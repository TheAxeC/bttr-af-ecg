"""Small local test of the baselines: train/test separation of each fit, the seed-0 AUROCs,
and the HuBERT-ECG checkpoints.

Run from code/:  python3 -u -m tests.test_baselines

Everything runs on a temporary copy of results/; the test ends by checking that every file
of the project's results/ is byte-identical to before (sha256).

On the seed-0 AFIB draw (fold seed 0), through the code that wrote results/final_table.csv
(experiments.final_eval.oof, experiments.attia_cnn.cnn_oof):
  - every scaler, logistic regression, CP decomposition and BTTR fit receives only rows of
    the training part of its outer fold (rows are traced back to records by their values);
  - the tuned HuBERT probe's inner CV fits and scores only training rows, holds no test
    patient, and picks C from {0.001, 0.01, 0.1, 1};
  - the CNN's validation split is carved from the training part, grouped by patient, and
    the standardisation statistics come from the training records only (all five folds);
  - the clinical features of a record are the same computed alone or in any batch;
  - BTTRClassifier calls bttrlib BTTR with nFactor 8 and enforce_rank_1;
  - refitting BTTR, the CP surrogate, clinical features, the C = 0.1 probe and the CNN gives
    the P2 AUROC of results/final_table.csv, and the refitted scores equal the saved seed-0
    out-of-fold scores of results/benchmark_draws_r3_scores.npz; final_eval with no
    argument rewrites final_table.csv byte-identical.
HuBERT-ECG:
  - all 168 records are embedded again with the frozen small encoder at its pinned revision
    and compared with the cached embeddings; the cache records checkpoint, revision and the
    preprocessing fingerprint, and a cache with that record is reused;
  - the small, base and large checkpoints are named Edoardo-Coppola/hubert-ecg-* with
    pinned revisions; loading raises on a missing or unexpected key other than the
    pretraining heads; an unpinned checkpoint raises before its cache is read;
  - with a stand-in model: another checkpoint writes its own cache and leaves the small
    cache unchanged, and a cache whose recorded revision differs is embedded again;
  - final_eval --checkpoint Edoardo-Coppola/hubert-ecg-base writes its own file and leaves
    every small-probe file byte-identical (base weights from the Hugging Face cache or
    downloaded at the pinned revision; the large weights are not downloaded).
  - experiments.hubert_probe.boot, on a synthetic draw of 4 patients with 2 records each
    that forces single-class resamples: such a resample is redrawn and counted, 2000 valid
    resamples remain, whole patients are resampled, a perfect score gives 1.0 and a
    constant score 0.5 on the original scores, and a rerun gives the same intervals.
Ends with ALL PASS when every check passes.

The ridge logistic baseline ("linear", core.baselines.linear_fit) has pytest cases, the
functions test_linear_*, run from code/ with:
    python3 -m pytest -q tests/test_baselines.py -k linear
  - in each outer fold the scaler, the inner search of C and the fit see only that fold's
    training rows: replacing the fold's test records by large constants leaves the chosen C
    and the coefficients of that fold unchanged;
  - the inner StratifiedGroupKFold(5) is grouped by patient: no patient on both sides of an
    inner split; the grid is 17 log-spaced C from 1e-6 to 1e2; the model is L2-regularised;
  - the chosen C is the grid value with the highest pooled inner AUROC, ties to the smaller C,
    and a recomputation of the pooled inner AUROC of each C on the same inner splits, each
    inner fold's logits z-scored by its inner training logits, agrees;
  - a planted label-correlated signal in one lead and time window gives an out-of-fold AUROC
    above 0.9 and the largest absolute coefficients in that window and lead;
  - labels independent of the signal give an out-of-fold AUROC within 0.15 of 0.5;
  - the per-lead profile has 12 entries summing to 1, and two identical fits give r = 1;
  - the profile on the raw-tensor coefficients has 12 entries summing to 1; with lead 3 of
    the tensor scaled by 10, the raw and standardised profiles differ while the
    out-of-fold AUROC (fit on standardised inputs) is unchanged;
  - core.evaluate.fold_rescale keeps the AUROC of every outer fold of BTTR and linear on the
    seed-0 AFIB draw (test_rescale_keeps_per_fold_auroc_seed0_afib);
  - after the full run, results/benchmark_draws_r3.csv holds 20 rows of linear and
    results/pooled_paired.csv a linear row for each cohort.
The synthetic tensors have the shape of the median beat at 100 Hz, (N, 65, 12).
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import re
import shutil
import tempfile
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from core import baselines as bl
from core import bttr_model
from core import config
from core import preprocess as pp
from experiments import attia_cnn, final_eval, hubert_probe, paired_test
from experiments.harden_afsr import _afsr_frames, _build_recs, load_db

RESULTS = []
LOG = []                 # (event, fold (tr, te) or None, payload)
STATE = {"fold": None}
PROJECT_FINAL_TABLE = []  # bytes of the project's final_table.csv


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)


def row_index(mat):
    """Map each row's bytes to its record index; rows must be unique."""
    mat = np.ascontiguousarray(mat)
    keys = {mat[i].tobytes(): i for i in range(len(mat))}
    return keys, len(keys) == len(mat)


def rows_to_idx(rows, keys):
    rows = np.ascontiguousarray(rows)
    return [keys.get(r.tobytes(), -1) for r in rows]


# --------------------------------------------------------------------------- #
# Spies                                                                        #
# --------------------------------------------------------------------------- #
class FoldTracker:
    """Stands in for StratifiedGroupKFold in final_eval and records the current outer fold."""

    def __init__(self, *a, **k):
        self._sk = StratifiedGroupKFold(*a, **k)

    def split(self, *a, **k):
        for tr, te in self._sk.split(*a, **k):
            STATE["fold"] = (tr, te)
            yield tr, te
        STATE["fold"] = None


def make_spy_scaler(tag):
    class SpyScaler(StandardScaler):
        def fit(self, X, y=None, sample_weight=None):
            LOG.append((f"{tag}:scaler_fit", STATE["fold"], np.array(X, copy=True)))
            return super().fit(X, y, sample_weight)

        def transform(self, X, copy=None):
            LOG.append((f"{tag}:scaler_transform", STATE["fold"], np.array(X, copy=True)))
            return super().transform(X, copy=copy)
    return SpyScaler


def is_l2(lr):
    """True when the logistic regression is L2-regularised (sklearn 1.8 spells the
    default penalty='deprecated' with l1_ratio=0, which is L2)."""
    if lr.penalty == "l2":
        return lr.l1_ratio in (None, 0, 0.0)
    return lr.penalty == "deprecated" and lr.l1_ratio in (0, 0.0) and lr.C != np.inf


def make_spy_lr(tag):
    class SpyLR(LogisticRegression):
        def fit(self, X, y, sample_weight=None):
            LOG.append((f"{tag}:lr_fit", STATE["fold"], (np.asarray(X).shape[0], np.array(y, copy=True), self.C, is_l2(self))))
            return super().fit(X, y, sample_weight)
    return SpyLR


class SpyBTTR(bttr_model.BTTR):
    def train(self, X, Y, nFactor, **kw):
        LOG.append(("bttr:train", STATE["fold"], (np.array(X, copy=True), nFactor, kw.get("enforce_rank_1"))))
        return super().train(X, Y, nFactor, **kw)


_real_fit_cp = bl._fit_cp


def spy_fit_cp(tensor, rank, seed):
    LOG.append(("cp:fit", STATE["fold"], (np.array(tensor, copy=True), rank)))
    return _real_fit_cp(tensor, rank, seed)


def events(prefix):
    return [e for e in LOG if e[0].startswith(prefix)]


def check_boot():
    """experiments.hubert_probe.boot on a synthetic draw of 4 patients with 2 records each:
    patient 0 holds both positives, so about a third of resamples are single-class."""
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0]); g = np.repeat(np.array(["p0", "p1", "p2", "p3"]), 2)
    scores = {"perfect": y.astype(float), "constant": np.full(8, 0.3), "trace": np.arange(8, dtype=float)}
    calls = []
    real_auc = hubert_probe.roc_auc_score

    def spy_auc(yy, ss):
        calls.append((np.array(yy, copy=True), np.array(ss, copy=True)))
        return real_auc(yy, ss)

    buf = io.StringIO()
    hubert_probe.roc_auc_score = spy_auc
    try:
        with contextlib.redirect_stdout(buf):
            out1 = hubert_probe.boot(scores, y, g, ref="perfect", n=2000)
        n_calls = len(calls)
        with contextlib.redirect_stdout(io.StringIO()):
            out2 = hubert_probe.boot(scores, y, g, ref="perfect", n=2000)
    finally:
        hubert_probe.roc_auc_score = real_auc
    printed = buf.getvalue()
    m = re.search(r"(\d+) resamples, (\d+) single-class resamples redrawn", printed)
    redrawn = int(m.group(2)) if m else -1
    # trace scores are the record indices: in each resample both records of a drawn patient appear equally often
    traces = [c[1] for c in calls[:3 * 2000][2::3]]   # per resample the methods are scored in dict order
    whole = all(np.array_equal(np.bincount(t.astype(int), minlength=8)[0::2], np.bincount(t.astype(int), minlength=8)[1::2])
                for t in traces)
    resample_calls = n_calls - 3                      # 3 point estimates on the original scores
    check("boot: a single-class resample is redrawn and the count printed; exactly 2000 valid resamples",
          m is not None and redrawn > 0 and resample_calls == 3 * 2000, f"printed: {printed.strip()!r}")
    check("boot: each resample keeps both records of every drawn patient", whole and len(traces) == 2000,
          f"{len(traces)} traced resamples")
    check("boot: AUROC is the point estimate on the original scores (perfect 1.0, constant 0.5)",
          out1["perfect"][0] == 1.0 and out1["constant"][0] == 0.5 and out1["perfect"][1] == 1.0 and out1["constant"][2] == 0.5,
          f"perfect {out1['perfect'][:3]}, constant {out1['constant'][:3]}")
    check("boot: a rerun with the same seed gives the same intervals", out1 == out2)


def sha_map(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(folder).iterdir()) if p.is_file()}


def main():
    t0 = time.time()
    print(f"device={attia_cnn.DEV}", flush=True)
    project_results = config.RESULTS_DIR
    project_before = sha_map(project_results)
    scratch = Path(tempfile.mkdtemp())
    work = scratch / "results"
    shutil.copytree(project_results, work)
    # The checkpoint cases start from a results folder with no file of another checkpoint,
    # whether or not a full run has already written the base and large files.
    for f in work.glob("*_hubert-ecg-*"):
        f.unlink()
    PROJECT_FINAL_TABLE[:] = [(project_results / "final_table.csv").read_bytes()]
    config.RESULTS_DIR = work
    print(f"results/ copied to {work}; every write goes there", flush=True)
    try:
        run_checks(work)
    finally:
        config.RESULTS_DIR = project_results
        after = sha_map(project_results)
        check("the project's results/ files are byte-identical before and after (sha256)",
              after == project_before, f"{len(after)} files")
        shutil.rmtree(scratch, ignore_errors=True)
    print(f"elapsed {time.time() - t0:.0f} s")
    print("ALL PASS" if all(RESULTS) else f"FAILED {RESULTS.count(False)} of {len(RESULTS)}")


def run_checks(work):
    check_boot()

    # ---------------- seed-0 AFIB draw ---------------- #
    db = load_db()
    pos, healthy = _afsr_frames(db, include_flutter=False)
    recs = _build_recs(pos, healthy, 0)
    y = np.array([r.label for r in recs]); g = np.array([r.patient_id for r in recs])
    check("seed-0 AFIB draw: 42 positives from 37 patients, 126 controls",
          int(y.sum()) == 42 and len(set(g[y == 1])) == 37 and int((y == 0).sum()) == 126,
          f"pos={int(y.sum())} pos_patients={len(set(g[y == 1]))} controls={int((y == 0).sum())}")
    config.TENSORISATION = "median_beat"
    T = pp.build_tensor(recs, mode="median_beat")
    # item 6 of brief 2: every record embedded again with the pinned small encoder, compared with the cache
    small_cache = hubert_probe.emb_cache_path()
    z = np.load(small_cache)
    old = dict(zip(z["ecg_id"].tolist(), z["emb"]))
    # The working copy of the cache is written back without its record, so the next call must embed
    # every record again, whether or not the project's cache already carries a record.
    np.savez(small_cache, ecg_id=z["ecg_id"], emb=z["emb"])
    old_emb = np.stack([old[int(r.record_id)] for r in recs])
    t1 = time.time()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        emb = hubert_probe.embeddings_for(recs)
    print(buf.getvalue().rstrip(), flush=True)
    d_all = float(np.max(np.abs(emb - old_emb)))
    check("a cache without a checkpoint, revision and preprocessing record is not reused (line printed)",
          "not reused" in buf.getvalue() and hubert_probe.DEFAULT_CHECKPOINT in hubert_probe._MODELS)
    check("all 168 records re-embedded with the frozen pinned small encoder equal the earlier cache",
          emb.shape == (168, 512) and d_all < 1e-5, f"max |diff| {d_all:.2e}, {time.time() - t1:.1f} s")
    zr = np.load(small_cache)
    rec_ok = {k: str(zr[k]) for k in ("checkpoint", "revision", "preprocessing") if k in zr.files} == hubert_probe.cache_record(hubert_probe.DEFAULT_CHECKPOINT)
    sha1 = hashlib.sha256(small_cache.read_bytes()).hexdigest()
    emb2 = hubert_probe.embeddings_for(recs)
    check("item 4 of brief 2: the new cache records checkpoint, revision and preprocessing fingerprint, and is reused unchanged",
          rec_ok and np.array_equal(emb2, emb) and hashlib.sha256(small_cache.read_bytes()).hexdigest() == sha1,
          f"record {hubert_probe.cache_record(hubert_probe.DEFAULT_CHECKPOINT)['revision'][:12]} / "
          f"{hubert_probe.preprocessing_fingerprint()[:12]}")

    saved = np.load(config.RESULTS_DIR / "benchmark_draws_r3_scores.npz")
    same_draw = np.array_equal(saved["afib|0|y"], y) and np.array_equal(saved["afib|0|patient"], g.astype(str))
    check("saved seed-0 out-of-fold scores belong to the same records in the same order", same_draw)
    table = pd.read_csv(config.RESULTS_DIR / "final_table.csv")
    table = table[table.cohort == "AFIB (primary)"].set_index("method").auroc

    t_keys, t_unique = row_index(T)
    e_keys, e_unique = row_index(emb)
    clin_alone = np.array([bl.clinical_features([r])[0] for r in recs])
    clin_keys, c_unique = row_index(np.nan_to_num(clin_alone))
    check("records are traceable by their rows (tensor, embedding, clinical rows unique)",
          t_unique and e_unique and c_unique)

    # item 6: per-record clinical features
    batch = bl.clinical_features(recs)
    rev = bl.clinical_features(recs[::-1])[::-1]
    sub = bl.clinical_features(recs[5:20])
    check("item 6: clinical features of a record are the same alone, in the full batch, reversed and in a sub-batch",
          np.array_equal(batch, clin_alone, equal_nan=True) and np.array_equal(rev, clin_alone, equal_nan=True)
          and np.array_equal(sub, clin_alone[5:20], equal_nan=True))

    # ---------------- install spies ---------------- #
    originals = [(final_eval, "StratifiedGroupKFold"), (final_eval, "StandardScaler"), (final_eval, "LogisticRegression"),
                 (paired_test, "StandardScaler"), (paired_test, "LogisticRegression"), (bttr_model, "BTTR"), (bl, "_fit_cp"),
                 (attia_cnn, "_standardize"), (attia_cnn, "_train_one")]
    originals = [(mod, name, getattr(mod, name)) for mod, name in originals]
    final_eval.StratifiedGroupKFold = FoldTracker
    final_eval.StandardScaler = make_spy_scaler("outer")
    final_eval.LogisticRegression = make_spy_lr("outer")
    paired_test.StandardScaler = make_spy_scaler("inner")
    paired_test.LogisticRegression = make_spy_lr("inner")
    bttr_model.BTTR = SpyBTTR
    bl._fit_cp = spy_fit_cp

    scores = {}
    for m in ("bttr", "cp", "clinical", "hubert", "hubert_tuned"):
        LOG.clear()
        t1 = time.time()
        scores[m] = final_eval.oof(m, recs, T, emb, y, g, fold_seed=0)
        log = list(LOG)
        bad, n_fits, detail = [], 0, ""
        for ev, fold, pay in log:
            tr, te = fold
            trs, tes = set(tr.tolist()), set(te.tolist())
            test_pats = set(g[te])
            if ev == "bttr:train":
                X, nf, r1 = pay; idx = rows_to_idx(X, t_keys); n_fits += 1
                if set(idx) != trs or nf != 8 or r1 is not True:
                    bad.append((ev, nf, r1))
            elif ev == "cp:fit":
                X, rank = pay; idx = rows_to_idx(X, t_keys); n_fits += 1
                if set(idx) != trs or rank != 8:
                    bad.append((ev, rank))
            elif ev == "outer:scaler_fit":
                n_fits += 1
                keys = e_keys if m.startswith("hubert") else clin_keys if m == "clinical" else None
                if keys is not None:
                    if set(rows_to_idx(pay, keys)) != trs:
                        bad.append(ev)
                elif len(pay) != len(tr):
                    bad.append(ev)
            elif ev == "outer:lr_fit":
                n, yy, c, pen = pay; n_fits += 1
                if n != len(tr) or not np.array_equal(yy, y[tr]) or not pen:
                    bad.append(ev)
            elif ev.startswith("inner:"):
                if ev.endswith("lr_fit"):
                    n_fits += 1
                    if pay[2] not in paired_test.C_GRID:
                        bad.append((ev, pay[2]))
                    continue
                idx = rows_to_idx(pay, e_keys)
                if ev.endswith("scaler_fit"):
                    n_fits += 1
                if not set(idx) <= trs or set(g[idx]) & test_pats:
                    bad.append(ev)
        if m == "bttr":
            detail = f"{n_fits} BTTR fits, nFactor=8, enforce_rank_1=True"
            check("items 1 and 7: each BTTR fit gets exactly the training rows of its fold, K = 8, rank-1",
                  not bad and n_fits == 5, detail)
        elif m == "cp":
            check("items 1 and 5: each CP decomposition (rank 8), scaler and LR fit gets only training rows; test rows are projected",
                  not bad and n_fits == 15, f"{n_fits} fits")
        elif m == "clinical":
            check("item 1: each clinical scaler and LR fit gets exactly the training rows of its fold",
                  not bad and n_fits == 10, f"{n_fits} fits")
        elif m == "hubert":
            cs = sorted({pay[2] for ev, _, pay in log if ev == "outer:lr_fit"})
            check("items 1 and 3: C = 0.1 probe, scaler and L2 LR fit on exactly the training embeddings of each fold",
                  not bad and n_fits == 10 and cs == [0.1], f"C used {cs}")
        else:
            inner = [e for e in log if e[0].startswith("inner:")]
            sc_ev = [e for e in inner if e[0] != "inner:lr_fit"]       # fit(a), transform(a), transform(b) per inner fold
            overlap = 0
            for i in range(0, len(sc_ev), 3):
                fa = set(g[rows_to_idx(sc_ev[i][2], e_keys)]); fb = set(g[rows_to_idx(sc_ev[i + 2][2], e_keys)])
                overlap += len(fa & fb)
            check("item 2: tuned probe's inner 3-fold CV is grouped by patient (no patient on both sides of an inner split)",
                  overlap == 0 and len(sc_ev) == 3 * 3 * 4 * 5, f"{len(sc_ev) // 3} inner splits, {overlap} shared patients")
            outer_cs = [pay[2] for ev, _, pay in log if ev == "outer:lr_fit"]
            check("item 2 and case: tuned probe's inner CV fits and scores only training rows; no inner split holds a test patient",
                  not bad and len(inner) > 0, f"{sum(1 for e in inner if e[0] == 'inner:scaler_fit')} inner fits")
            check("item 2: tuned C is taken from {0.001, 0.01, 0.1, 1} per fold",
                  all(c in paired_test.C_GRID for c in outer_cs) and len(outer_cs) == 5, f"C per fold {outer_cs}")
        print(f"      {m}: {time.time() - t1:.1f} s; offending fits {bad[:5]}", flush=True)

    # ---------------- AUROC against final_table.csv ---------------- #
    for m, ref in (("bttr", "bttr"), ("cp", "cp"), ("clinical", "clinical"), ("hubert", "hubert")):
        a = roc_auc_score(y, scores[m])
        diff = float(np.max(np.abs(scores[m] - saved[f"afib|0|{m}"])))
        check(f"case: {m} seed-0 AFIB AUROC equals final_table.csv",
              round(a, 3) == round(float(table[ref]), 3),
              f"refit {a:.4f}, table {table[ref]:.3f}; max |score - saved score| {diff:.2e}")
    a_t = roc_auc_score(y, scores["hubert_tuned"])
    a_ts = roc_auc_score(y, saved["afib|0|hubert_tuned"])
    check("tuned probe seed-0 AUROC equals the saved seed-0 out-of-fold scores", round(a_t, 6) == round(a_ts, 6),
          f"refit {a_t:.4f}, saved {a_ts:.4f}")

    # ---------------- CNN, all five outer folds ---------------- #
    cnn_log = []
    real_std, real_train = attia_cnn._standardize, attia_cnn._train_one

    def spy_std(Xtr, Xte):
        cnn_log.append(("std", np.array(Xtr, copy=True), np.array(Xte, copy=True)))
        return real_std(Xtr, Xte)

    def spy_train(Xtr, ytr, Xva, yva, n_leads, seed):
        cnn_log.append(("train", Xtr.dtype, Xva.dtype, len(ytr), len(yva)))
        model = real_train(Xtr, ytr, Xva, yva, n_leads, seed)
        cnn_log.append(("params", {p.dtype for p in model.parameters()}, {p.device.type for p in model.parameters()}))
        return model

    attia_cnn._standardize, attia_cnn._train_one = spy_std, spy_train
    Xcnn = np.transpose(T, (0, 2, 1)).astype(np.float32)
    c_keys, c_unique = row_index(Xcnn.reshape(len(Xcnn), -1))
    t1 = time.time()
    s_cnn = attia_cnn.cnn_oof(Xcnn, y, g, fold_seed=0)
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(np.zeros(len(y)), y, g))
    std_ev = [e for e in cnn_log if e[0] == "std"]
    sep, sizes = c_unique and len(std_ev) == 2 * len(folds), []
    for k, (tr0, te0) in enumerate(folds):
        (_, a1, b1), (_, a2, b2) = std_ev[2 * k], std_ev[2 * k + 1]
        tri = rows_to_idx(a1.reshape(len(a1), -1), c_keys)
        tes = rows_to_idx(b1.reshape(len(b1), -1), c_keys)
        vai = rows_to_idx(b2.reshape(len(b2), -1), c_keys)
        sep = sep and (set(tes) == set(te0.tolist()) and set(tri) | set(vai) == set(tr0.tolist())
                       and not set(tri) & set(vai) and not set(g[tri]) & set(g[vai])
                       and not (set(g[tri]) | set(g[vai])) & set(g[te0]) and np.array_equal(a1, a2))
        sizes.append(f"{len(tri)}/{len(vai)}/{len(tes)}")
    check("item 4: CNN trains and early-stops on training records only; validation split grouped by patient; standardisation from training records",
          sep, f"train/validation/test per fold {sizes}")
    tr_ev = [e for e in cnn_log if e[0] == "train"]
    pr_ev = [e for e in cnn_log if e[0] == "params"]
    check("item 4: CNN inputs and parameters are float32 on the device",
          len(tr_ev) == 15 and all(e[1] == np.float32 and e[2] == np.float32 for e in tr_ev)
          and all(e[1] == {torch.float32} and e[2] == {attia_cnn.DEV.type} for e in pr_ev),
          f"{len(tr_ev)} fits (5 folds x 3 seeds) on {attia_cnn.DEV.type}")
    src = Path(attia_cnn.__file__).read_text()
    check("item 4: CNN uses class-weighted BCE (pos_weight) and Adam",
          "BCEWithLogitsLoss(pos_weight=pos_w)" in src and "torch.optim.Adam(" in src)
    print(f"      cnn: {time.time() - t1:.1f} s", flush=True)
    a_new = roc_auc_score(y, s_cnn)
    diff = float(np.max(np.abs(s_cnn - saved["afib|0|cnn"])))
    check("case: cnn seed-0 AFIB AUROC equals final_table.csv",
          round(a_new, 3) == round(float(table["cnn"]), 3),
          f"rerun {a_new:.4f}, table {table['cnn']:.3f}; max |score - saved score| {diff:.2e}")

    for mod, name, obj in originals:
        setattr(mod, name, obj)

    # ---------------- HuBERT encoder and checkpoints ---------------- #
    revs = hubert_probe.CHECKPOINT_REVISIONS
    names = [f"Edoardo-Coppola/hubert-ecg-{s}" for s in ("small", "base", "large")]
    check("items 3 and 3 of brief 2: small, base and large are named Edoardo-Coppola/hubert-ecg-* with pinned 40-hex revisions",
          sorted(revs) == sorted(names) and hubert_probe.DEFAULT_CHECKPOINT == names[0]
          and all(re.fullmatch(r"[0-9a-f]{40}", v) for v in revs.values()))
    hub = Path.home() / ".cache/huggingface/hub"
    new_snap = hub / "models--Edoardo-Coppola--hubert-ecg-small" / "snapshots" / revs[names[0]] / "model.safetensors"
    old_snap = hub / "models--Edoardo-BS--hubert-ecg-small" / "snapshots" / revs[names[0]] / "model.safetensors"
    same_blob = new_snap.exists() and (not old_snap.exists() or new_snap.resolve().name == old_snap.resolve().name)
    check("small weights under the new name are the pinned commit, with the same content blob as under the old name",
          same_blob, f"blob {new_snap.resolve().name[:12] if new_snap.exists() else 'absent'}")
    model = hubert_probe._MODELS[hubert_probe.DEFAULT_CHECKPOINT]
    frozen = not model.training and not any(p.requires_grad for p in model.parameters())
    check("item 3: the small encoder is frozen (eval mode, no parameter requires grad)", frozen)

    # item 5 of brief 2: a key other than the pretraining heads, missing or unexpected, raises
    import safetensors.torch as st
    real_load_file = st.load_file
    outcomes = {}
    for case, change in (("unexpected", lambda sd: {**sd, "encoder.extra.weight": torch.zeros(1)}),
                         ("missing", lambda sd: {k: v for k, v in sd.items()
                                                 if k != next(n for n in sd if not n.startswith(hubert_probe.PRETRAINING_HEADS))})):
        st.load_file = lambda path, device="cpu", _c=change: _c(real_load_file(path, device=device))
        try:
            hubert_probe.load_hubert()
            outcomes[case] = "loaded"
        except RuntimeError as e:
            outcomes[case] = "raised" if case in str(e) else f"other: {e}"
        finally:
            st.load_file = real_load_file
    check("item 5 of brief 2: loading raises on an unexpected key and on a missing key", set(outcomes.values()) == {"raised"},
          str(outcomes))

    unknown = "Edoardo-Coppola/hubert-ecg-unknown"
    (work / "hubert_emb_hubert-ecg-unknown.npz").write_bytes(b"not an npz")
    try:
        hubert_probe.embeddings_for(recs[:2], unknown)
        raised = "no error"
    except KeyError:
        raised = "KeyError"
    except Exception as e:
        raised = type(e).__name__
    check("item 4 of brief 2: an unpinned checkpoint raises before its cache is read", raised == "KeyError", raised)

    class StubOut:
        def __init__(self, h):
            self.last_hidden_state = h

    calls = []

    class Stub(torch.nn.Module):
        def forward(self, input_values):
            calls.append(1)
            return StubOut(torch.ones(1, 7, 768, device=input_values.device) * input_values.mean())

    loaded = []
    real_load = hubert_probe.load_hubert
    small_digest = hashlib.sha256(small_cache.read_bytes()).hexdigest()
    base = names[1]
    try:
        hubert_probe.load_hubert = lambda ckpt=hubert_probe.DEFAULT_CHECKPOINT: (loaded.append(ckpt), Stub().to(hubert_probe.DEV))[1]
        out = hubert_probe.embeddings_for(recs[:3], base)
        base_path = hubert_probe.emb_cache_path(base)
        check("case: another checkpoint name writes its own cache file and does not reuse the small embeddings",
              loaded == [base] and base_path.name == "hubert_emb_hubert-ecg-base.npz" and base_path.exists()
              and out.shape == (3, 768) and np.load(base_path)["emb"].shape == (3, 768),
              f"cache {base_path.name}, embedding {out.shape}, model loaded for {loaded}")
        check("case: the small checkpoint's cache is unchanged by the other checkpoint's run",
              hashlib.sha256(small_cache.read_bytes()).hexdigest() == small_digest)
        zb = np.load(base_path)
        np.savez(base_path, **{k: zb[k] for k in zb.files if k != "revision"}, revision=np.array("0" * 40))
        calls.clear()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            hubert_probe.embeddings_for(recs[:3], base)
        zb2 = np.load(base_path)
        check("case: a cache whose recorded revision differs is not reused; every record is embedded again (line printed)",
              len(calls) == 3 and "revision" in buf.getvalue() and "not reused" in buf.getvalue()
              and str(zb2["revision"]) == revs[base],
              buf.getvalue().strip())
    finally:
        hubert_probe.load_hubert = real_load
        hubert_probe._MODELS.pop(base, None)
        for f in (work / "hubert_emb_hubert-ecg-base.npz", work / "hubert_emb_hubert-ecg-unknown.npz"):
            f.unlink(missing_ok=True)

    # ---------------- the drivers, default and --checkpoint base ---------------- #
    t1 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        final_eval.main([])
    new_lines = (work / "final_table.csv").read_text().splitlines()
    old_lines = PROJECT_FINAL_TABLE[0].decode().splitlines()
    afib_new = [l for l in new_lines if l.startswith(("cohort,", "AFIB (primary),"))]
    afib_old = [l for l in old_lines if l.startswith(("cohort,", "AFIB (primary),"))]
    check("case: final_eval with no argument rewrites the AFIB rows of final_table.csv byte-identical",
          afib_new == afib_old and len(afib_new) == 7, f"{time.time() - t1:.0f} s")
    aflt_new = [l for l in new_lines if l.startswith("AFIB+AFLT")]
    aflt_old = [l for l in old_lines if l.startswith("AFIB+AFLT")]
    check("case: final_eval with no argument rewrites the AFIB+AFLT rows of final_table.csv byte-identical",
          aflt_new == aflt_old and len(aflt_new) == 6)
    small_files = sha_map(work)
    t1 = time.time()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        final_eval.main(["--checkpoint", base])
    ft = pd.read_csv(work / "final_table_hubert-ecg-base.csv")
    after = sha_map(work)
    unchanged = all(after.get(k) == v for k, v in small_files.items())
    new_files = sorted(set(after) - set(small_files))
    check("case: final_eval --checkpoint base writes final_table_hubert-ecg-base.csv and leaves every small-probe file byte-identical",
          unchanged and new_files == ["final_table_hubert-ecg-base.csv", "hubert_emb_hubert-ecg-base.npz"]
          and list(ft.method) == ["hubert", "hubert_tuned"] * 2,
          f"new files {new_files}; {time.time() - t1:.0f} s")
    for _, r in ft.iterrows():
        print(f"      base {r.cohort:22s} {r.method:12s} AUROC {r.auroc:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]")


# --------------------------------------------------------------------------- #
# The ridge logistic baseline (pytest: -k linear)                             #
# --------------------------------------------------------------------------- #
SYN_T, SYN_L = 65, 12               # the median beat at 100 Hz: 65 samples by 12 leads
PLANT_LEAD, PLANT_WIN = 3, (30, 40)  # planted signal: lead index 3, samples 30 to 39


def synthetic_draw(n_patients=60, records_per_patient=2, pos_fraction=0.25, amplitude=0.0, seed=0):
    """(N, 65, 12) Gaussian tensor with patient-level labels; positives get +amplitude in the
    planted lead and window. Returns T, y, g (patient ids as strings)."""
    rng = np.random.default_rng(seed)
    n_pos = int(round(n_patients * pos_fraction))
    lab = np.zeros(n_patients, dtype=int); lab[:n_pos] = 1; rng.shuffle(lab)
    y = np.repeat(lab, records_per_patient)
    g = np.repeat(np.array([f"p{i:03d}" for i in range(n_patients)]), records_per_patient)
    T = rng.normal(size=(len(y), SYN_T, SYN_L))
    T[y == 1, PLANT_WIN[0]:PLANT_WIN[1], PLANT_LEAD] += amplitude
    return T, y, g


def _outer_folds(y, g, seed=0):
    return list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, g))


def _record_linear_fits():
    """Wrap bl.linear_fit so every fit made through final_eval.oof is recorded; returns (log, restore)."""
    log, real = [], bl.linear_fit

    def spy(tensor, y, groups):
        fit = real(tensor, y, groups)
        log.append(fit)
        return fit
    bl.linear_fit = spy
    return log, lambda: setattr(bl, "linear_fit", real)


def test_linear_outer_fold_sees_only_training_rows():
    T, y, g = synthetic_draw(amplitude=1.0, seed=1)
    folds = _outer_folds(y, g)
    log, restore = _record_linear_fits()
    try:
        final_eval.oof("linear", None, T, None, y, g, fold_seed=0)
        base = list(log)
        assert len(base) == 5
        for k, (tr, te) in enumerate(folds):
            Tk = T.copy(); Tk[te] = 1e6
            log.clear()
            final_eval.oof("linear", None, Tk, None, y, g, fold_seed=0)
            a, b = base[k], log[k]
            assert a.c == b.c, f"fold {k}: C {a.c} vs {b.c} with the test records replaced"
            assert np.array_equal(a.coef_map(), b.coef_map()), f"fold {k}: coefficients change with the test records"
            assert np.array_equal(a.scaler.mean_, b.scaler.mean_) and np.array_equal(a.scaler.scale_, b.scaler.scale_)
            assert a.inner_auroc == b.inner_auroc, f"fold {k}: inner search scores change with the test records"
    finally:
        restore()


def test_linear_inner_folds_grouped_by_patient():
    T, y, g = synthetic_draw(amplitude=0.5, seed=2)
    tr, _ = _outer_folds(y, g)[0]
    seen, real = [], bl.StratifiedGroupKFold

    class Recorder:
        def __init__(self, *a, **k):
            seen.append(k)
            self._sk = real(*a, **k)

        def split(self, X, yy, groups):
            for itr, iva in self._sk.split(X, yy, groups):
                seen.append((np.asarray(groups)[itr], np.asarray(groups)[iva], len(yy)))
                yield itr, iva
    bl.StratifiedGroupKFold = Recorder
    try:
        fit = bl.linear_fit(T[tr], y[tr], g[tr])
    finally:
        bl.StratifiedGroupKFold = real
    kwargs = [e for e in seen if isinstance(e, dict)]
    splits = [e for e in seen if isinstance(e, tuple)]
    assert kwargs == [{"shuffle": True, "random_state": bl.LINEAR_INNER_SEED}], kwargs
    assert len(splits) == 5 and all(n == len(tr) for _, _, n in splits)
    for gi, gv, _ in splits:
        assert not set(gi) & set(gv), f"patients on both sides of an inner split: {sorted(set(gi) & set(gv))}"
        assert set(gi) | set(gv) == set(g[tr])
    grid = np.array(bl.LINEAR_C_GRID)
    assert len(grid) >= 17 and np.isclose(grid.min(), 1e-6) and np.isclose(grid.max(), 1e2)
    assert np.allclose(np.diff(np.log10(grid)), np.log10(grid[1]) - np.log10(grid[0]))
    assert fit.c in bl.LINEAR_C_GRID and set(fit.inner_auroc) == set(bl.LINEAR_C_GRID)
    assert all(len(v) == 5 for v in fit.inner_fold_auroc.values())
    best = max(fit.inner_auroc.values())
    assert fit.c == min(c for c, v in fit.inner_auroc.items() if v == best)   # highest pooled AUROC, smaller C on a tie
    # the pooled inner AUROC of each C, recomputed on the same inner splits: each inner fold's
    # validation logits z-scored by the mean and SD (ddof 0) of the inner training logits
    Xtr, ytr, gtr = bl.linear_flatten(T[tr]), y[tr], g[tr]
    for c in (bl.LINEAR_C_GRID[0], fit.c, bl.LINEAR_C_GRID[-1]):
        s = np.full(len(ytr), np.nan)
        for itr, iva in bl.linear_inner_splits(ytr, gtr):
            sc = StandardScaler().fit(Xtr[itr])
            lr = bl._linear_model(c).fit(sc.transform(Xtr[itr]), ytr[itr])
            d_tr, d_va = lr.decision_function(sc.transform(Xtr[itr])), lr.decision_function(sc.transform(Xtr[iva]))
            s[iva] = (d_va - d_tr.mean()) / d_tr.std()
        assert np.isclose(roc_auc_score(ytr, s), fit.inner_auroc[c]), f"pooled inner AUROC of C = {c}"
    assert is_l2(fit.model)
    assert bl.linear_fit(T[tr], y[tr], g[tr]).c == fit.c       # fixed inner seed: same C on a rerun


def test_linear_planted_signal_recovered():
    # amplitude 2 noise SDs in each of the 10 planted cells: a signal that 160 records of 780 features can carry
    T, y, g = synthetic_draw(n_patients=80, amplitude=2.0, seed=3)
    s = final_eval.oof("linear", None, T, None, y, g, fold_seed=0)
    auc = roc_auc_score(y, s)
    assert auc > 0.9, f"out-of-fold AUROC {auc:.3f}"
    fit = bl.linear_fit(T, y, g)
    m = np.abs(fit.coef_map())
    n_win = PLANT_WIN[1] - PLANT_WIN[0]
    top = np.argsort(-m.ravel())[:n_win]
    t_idx, l_idx = np.unravel_index(top, m.shape)
    assert np.all(l_idx == PLANT_LEAD) and np.all((t_idx >= PLANT_WIN[0]) & (t_idx < PLANT_WIN[1])), \
        f"top {n_win} |coef| at (time, lead) {list(zip(t_idx.tolist(), l_idx.tolist()))}"
    assert np.allclose(fit.coef_map().ravel(), fit.model.coef_[0])   # time by lead, the order of linear_flatten


def test_linear_null_labels_near_chance():
    # 200 patients: with 80 the out-of-fold AUROC under null labels spreads from 0.43 to 0.66 over
    # seeds at any fixed C, wider than the case's tolerance; this test holds |AUROC - 0.5| <= 0.15
    T, y, g = synthetic_draw(n_patients=200, amplitude=0.0, seed=4)
    s = final_eval.oof("linear", None, T, None, y, g, fold_seed=0)
    auc = roc_auc_score(y, s)
    assert abs(auc - 0.5) <= 0.15, f"out-of-fold AUROC {auc:.3f} with labels independent of the signal"


def test_linear_lead_profile():
    T, y, g = synthetic_draw(amplitude=1.0, seed=5)
    p1 = bl.linear_lead_profile(bl.linear_fit(T, y, g).coef_map())
    p2 = bl.linear_lead_profile(bl.linear_fit(T, y, g).coef_map())
    assert p1.shape == (12,) and np.isclose(p1.sum(), 1.0)
    assert np.isclose(np.corrcoef(p1, p2)[0, 1], 1.0)
    assert np.argmax(p1) == PLANT_LEAD


def test_linear_raw_profile_and_lead_scaling():
    T, y, g = synthetic_draw(n_patients=80, amplitude=2.0, seed=6)
    fit = bl.linear_fit(T, y, g)
    p_raw = bl.linear_lead_profile(fit.coef_map_raw())
    assert p_raw.shape == (12,) and np.isclose(p_raw.sum(), 1.0)
    assert np.allclose(fit.coef_map_raw(), fit.coef_map() / fit.scaler.scale_.reshape(fit.shape))
    T10 = T.copy(); T10[:, :, PLANT_LEAD] *= 10
    fit10 = bl.linear_fit(T10, y, g)
    p_raw10 = bl.linear_lead_profile(fit10.coef_map_raw())
    p_std10 = bl.linear_lead_profile(fit10.coef_map())
    assert np.allclose(p_std10, bl.linear_lead_profile(fit.coef_map()), atol=1e-6)   # standardised: unchanged
    assert not np.allclose(p_raw10, p_std10, atol=1e-3)                                # raw and standardised differ
    assert p_raw10[PLANT_LEAD] < p_raw[PLANT_LEAD]                                    # lead 3 weights shrink by 10 on the raw scale
    a = roc_auc_score(y, final_eval.oof("linear", None, T, None, y, g, fold_seed=0))
    a10 = roc_auc_score(y, final_eval.oof("linear", None, T10, None, y, g, fold_seed=0))
    assert abs(a - a10) < 1e-9, f"AUROC {a:.6f} vs {a10:.6f} with lead 3 scaled by 10"


def test_rescale_keeps_per_fold_auroc_seed0_afib():
    """fold_rescale is strictly increasing within a fold: on the seed-0 AFIB draw the AUROC of
    every outer fold is the same before and after rescaling, for BTTR and for linear."""
    db = load_db()
    pos, healthy = _afsr_frames(db, include_flutter=False)
    recs = _build_recs(pos, healthy, 0)
    y = np.array([r.label for r in recs]); g = np.array([r.patient_id for r in recs])
    T = pp.build_tensor(recs, mode="median_beat")
    for m in ("bttr", "linear"):
        info = {}
        s = final_eval.oof(m, recs, T, None, y, g, fold_seed=0, info=info)
        assert len(info["folds"]) == 5
        for k, (_, te) in enumerate(info["folds"]):
            a_raw, a_new = roc_auc_score(y[te], info["raw"][te]), roc_auc_score(y[te], s[te])
            assert a_raw == a_new, f"{m} fold {k}: AUROC {a_raw} before and {a_new} after rescaling"
            assert np.all(np.diff(s[te][np.argsort(info["raw"][te], kind="stable")]) >= 0)


def test_linear_rows_in_full_run_results():
    """Holds once the full run (run_all.sh) has rewritten the project's results/."""
    bd = pd.read_csv(config.RESULTS_DIR / "benchmark_draws_r3.csv")
    lin = bd[bd.method == "linear"]
    assert len(lin) == 20 and sorted(lin.groupby("cohort").seed.apply(sorted).tolist()) == [list(range(10))] * 2, \
        f"{len(lin)} linear rows in benchmark_draws_r3.csv; the full run writes 20 (2 cohorts by 10 draws)"
    pp_csv = pd.read_csv(config.RESULTS_DIR / "pooled_paired.csv")
    assert sorted(pp_csv[pp_csv.baseline == "linear"].cohort) == ["AFIB (primary)", "AFIB+AFLT (secondary)"], \
        "pooled_paired.csv lacks a linear row for each cohort; the full run writes them"


if __name__ == "__main__":
    main()
