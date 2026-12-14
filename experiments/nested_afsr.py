"""Nested-CV, honest 'tune as hard as possible' estimate for AF-in-SR.

The flat K sweep in harden_afsr.py is optimistically biased (K chosen by looking at
the same CV it is scored on). Here K is chosen by an INNER CV on each outer-train
fold only; the OUTER CV scores the tuned pipeline on never-touched test rows. This
is the unbiased estimate of 'BTTR with K tuned per fold'. Tensorisation is fixed a
priori to morphology-only median_beat (RR irregularity is absent in SR by
construction). Multi-seed varies outer folds + the healthy-control draw.

Also computes a paired BTTR-vs-clinical comparison: per seed, AUROC(bttr) -
AUROC(clinical) on identical folds, the mean and the minimum over the seeds, and the
two-sided pooled patient-bootstrap p of the mean difference (p_boot with
p_boot_at_floor, pooled_paired.boot_p: one resample of patients applied to every seed's
out-of-fold scores, the resamples of pooled_paired.patient_resamples). No test over the
ten per-seed differences is reported: the seeds share every positive record, so such a
test ignores patient sampling.

results/nested_afsr.csv, columns: cohort, n_pos, bttr_mean, bttr_std, clinical_mean,
clinical_std, delta_mean, delta_min, p_boot, p_boot_at_floor, n_resamples, n_redrawn.

Out-of-fold scores, outer and inner, are pooled over the folds after
core.evaluate.fold_rescale: each fold's test decision scores are z-scored by the mean and
SD of the same model's scores on that fold's training rows.
"""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from core import baselines as bl
from core import config
from core import preprocess as pp
from core.bttr_model import BTTRClassifier
from core.evaluate import fold_rescale
from experiments import pooled_paired
from experiments.harden_afsr import _afsr_frames, _build_recs, load_db

N_SEEDS = 10
K_GRID = (6, 8, 12, 16)
OUTER, INNER = 5, 3


def _bttr_oof(tensor, y, groups, seed, return_index=False):
    """Outer CV with inner-CV K selection. Returns pooled (y, score) over outer test, and
    with return_index=True also the row index of each returned record."""
    outer = StratifiedGroupKFold(OUTER, shuffle=True, random_state=seed)
    oy, os_, oi = [], [], []
    for tr, te in outer.split(np.zeros(len(y)), y, groups):
        # inner CV to pick K on the outer-train rows only
        gtr = groups[tr]
        best_k, best_auc = K_GRID[0], -1.0
        inner = StratifiedGroupKFold(INNER, shuffle=True, random_state=seed)
        for K in K_GRID:
            iy, is_ = [], []
            for itr, ite in inner.split(np.zeros(len(tr)), y[tr], gtr):
                clf = BTTRClassifier(nfactor=K).fit(tensor[tr][itr], y[tr][itr])
                is_.append(fold_rescale(clf.decision_function(tensor[tr][itr]), clf.decision_function(tensor[tr][ite])))
                iy.append(y[tr][ite])
            iy, is_ = np.concatenate(iy), np.concatenate(is_)
            auc = roc_auc_score(iy, is_) if len(np.unique(iy)) == 2 else 0.5
            if auc > best_auc:
                best_auc, best_k = auc, K
        clf = BTTRClassifier(nfactor=best_k).fit(tensor[tr], y[tr])
        os_.append(fold_rescale(clf.decision_function(tensor[tr]), clf.decision_function(tensor[te]))); oy.append(y[te])
        oi.append(te)
    if return_index:
        return np.concatenate(oy), np.concatenate(os_), np.concatenate(oi)
    return np.concatenate(oy), np.concatenate(os_)


def _clinical_oof(recs, y, groups, seed, return_index=False):
    """Outer CV of the clinical-feature logistic regression. Returns pooled (y, score) over
    outer test, and with return_index=True also the row index of each returned record."""
    outer = StratifiedGroupKFold(OUTER, shuffle=True, random_state=seed)
    oy, os_, oi = [], [], []
    for tr, te in outer.split(np.zeros(len(y)), y, groups):
        Xtr = np.nan_to_num(bl.clinical_features([recs[i] for i in tr]))
        Xte = np.nan_to_num(bl.clinical_features([recs[i] for i in te]))
        sc = StandardScaler().fit(Xtr)
        Ztr = sc.transform(Xtr)
        lr = LogisticRegression(max_iter=1000, random_state=seed).fit(Ztr, y[tr])
        os_.append(fold_rescale(lr.decision_function(Ztr), lr.decision_function(sc.transform(Xte)))); oy.append(y[te])
        oi.append(te)
    if return_index:
        return np.concatenate(oy), np.concatenate(os_), np.concatenate(oi)
    return np.concatenate(oy), np.concatenate(os_)


def _outer_test_order(y, groups, seed):
    """Row indices in the order the outer folds return their test rows: the order of the
    (y, score) arrays of _bttr_oof and _clinical_oof, whose outer split is the same
    StratifiedGroupKFold(OUTER, shuffle=True, random_state=seed)."""
    outer = StratifiedGroupKFold(OUTER, shuffle=True, random_state=seed)
    return np.concatenate([te for _, te in outer.split(np.zeros(len(y)), y, groups)])


def oof_draw(y, groups, seed, b_oof, c_oof):
    """One draw for pooled_paired: labels, patient ids and the BTTR and clinical out-of-fold
    scores, all in the outer test-row order. b_oof and c_oof are the (labels, scores, row
    index) triples of _bttr_oof and _clinical_oof with return_index=True. Raises ValueError
    when either model's row index differs, record by record, from the outer test-row order,
    or its labels from the labels of those rows."""
    idx = _outer_test_order(y, groups, seed)
    for name, (oy, _, oi) in (("BTTR", b_oof), ("clinical", c_oof)):
        if not np.array_equal(np.asarray(oi), idx):
            raise ValueError(f"nested_afsr seed {seed}: the {name} out-of-fold records are not in the outer test-row order")
        if not np.array_equal(np.asarray(oy), y[idx]):
            raise ValueError(f"nested_afsr seed {seed}: the {name} out-of-fold labels are not the labels of their records")
    return {"y": y[idx], "g": groups[idx], "s": {"bttr": np.asarray(b_oof[1]), "clinical": np.asarray(c_oof[1])}}


def paired_p_boot(draws, rng, n_boot=pooled_paired.N_BOOT):
    """Two-sided pooled patient-bootstrap p-value of the mean over the draws of
    AUROC(bttr) - AUROC(clinical): the resamples of pooled_paired.patient_resamples (one
    resample of patients applied to every draw, single-class resamples redrawn) and
    pooled_paired.boot_p. Returns (p_boot, p_boot_at_floor, n_redrawn). A NaN score
    raises ValueError in roc_auc_score."""
    contrast = {"delta": ("bttr", "clinical")}
    resamples, redrawn = pooled_paired.patient_resamples(draws, rng, n_boot)
    v = np.array([pooled_paired._mean_diff(draws, idx, contrast)["delta"] for idx in resamples])
    p, at_floor = pooled_paired.boot_p(v)
    return p, at_floor, redrawn


def main():
    config.TENSORISATION = "median_beat"
    db = load_db()
    rows = []
    for include_flutter in (False, True):
        pos, healthy = _afsr_frames(db, include_flutter)
        tag = "AFIB+AFLT" if include_flutter else "AFIB"
        b_aucs, c_aucs, draws = [], [], []
        for seed in range(N_SEEDS):
            recs = _build_recs(pos, healthy, seed)
            y = np.array([r.label for r in recs]); groups = np.array([r.patient_id for r in recs])
            tensor = pp.build_tensor(recs)
            b_oof = _bttr_oof(tensor, y, groups, seed, return_index=True)
            c_oof = _clinical_oof(recs, y, groups, seed, return_index=True)
            b_aucs.append(roc_auc_score(b_oof[0], b_oof[1])); c_aucs.append(roc_auc_score(c_oof[0], c_oof[1]))
            draws.append(oof_draw(y, groups, seed, b_oof, c_oof))
        b_aucs, c_aucs = np.array(b_aucs), np.array(c_aucs)
        diff = b_aucs - c_aucs
        # one generator per cohort, seeded with pooled_paired.SEED
        p, at_floor, redrawn = paired_p_boot(draws, np.random.default_rng(pooled_paired.SEED))
        print(f"\n[{tag}] n_pos={len(pos)} nested-CV (K tuned in {K_GRID})")
        print(f"  BTTR     {b_aucs.mean():.3f} +/- {b_aucs.std():.3f}")
        print(f"  clinical {c_aucs.mean():.3f} +/- {c_aucs.std():.3f}")
        print(f"  paired delta = {diff.mean():+.3f} (min {diff.min():+.3f}, all_positive={bool((diff>0).all())}) "
              f"p_boot={'<' if at_floor else ''}{p:.4f} ({pooled_paired.N_BOOT} resamples, {redrawn} redrawn)")
        rows.append({"cohort": tag, "n_pos": len(pos),
                     "bttr_mean": b_aucs.mean(), "bttr_std": b_aucs.std(),
                     "clinical_mean": c_aucs.mean(), "clinical_std": c_aucs.std(),
                     "delta_mean": diff.mean(), "delta_min": diff.min(), "p_boot": round(p, 4),
                     "p_boot_at_floor": at_floor, "n_resamples": pooled_paired.N_BOOT, "n_redrawn": redrawn})
    pd.DataFrame(rows).to_csv(config.RESULTS_DIR / "nested_afsr.csv", index=False)
    print(f"\nWrote {config.RESULTS_DIR / 'nested_afsr.csv'}")


if __name__ == "__main__":
    main()
