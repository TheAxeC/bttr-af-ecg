"""Patient-grouped evaluation: AUROC + bootstrap CI per method, plus the
data-efficiency learning curve that backs the small-data selling point.

Every method is fit on the training fold only:
  * bttr         -> BTTRClassifier (inductive by construction)
  * clinical_lr  -> clinical features (computed per-record) + LogisticRegression
  * cp_surrogate -> CP fit on train tensor, test projected onto fixed factors, + LR
All scalers/decompositions are fit on train rows alone.

Out-of-fold scores are pooled over the folds only after fold_rescale: each fold's test
scores are z-scored by the mean and SD of the same model's scores on that fold's
training rows, so folds whose models put scores on different scales are pooled on one
scale and no test score enters the statistics.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from core import baselines as bl
from core import config
from core import preprocess as pp
from core.bttr_model import BTTRClassifier


def fold_rescale(train_scores, test_scores):
    """Z-score one fold's test scores by that fold's training-row scores.

    Returns (test_scores - mean(train_scores)) / sd(train_scores), with the SD of the
    training-row scores (ddof 0). The rule: the statistics come from the training rows of
    the same fold only, scored by the model fit on them; no test score enters them. The
    scores are the method's real-valued decision scores before any sigmoid. Within a fold
    the map is strictly increasing, so the fold's AUROC is unchanged; across folds it puts
    every fold's scores on the scale of its own training rows before they are pooled.
    Raises ValueError when the training-row SD is zero or not finite (a constant model)."""
    tr = np.asarray(train_scores, dtype=np.float64).ravel()
    te = np.asarray(test_scores, dtype=np.float64)
    mu, sd = float(np.mean(tr)), float(np.std(tr))
    # a constant vector can give an SD of order 1e-17 from rounding, so constancy is tested exactly by the range
    if not (np.isfinite(mu) and np.isfinite(sd)) or sd == 0.0 or np.ptp(tr) == 0.0:
        raise ValueError(f"fold_rescale: training-row scores have SD {sd} and mean {mu}; "
                         "a fold whose model gives constant or non-finite scores cannot be rescaled")
    return (te - mu) / sd


def patient_bootstrap_aucs(scores, y, groups, n=None, seed=0):
    """AUROC of each score vector on `n` paired patient resamples.

    Each resample draws patients with replacement (one `rng.choice` call per
    resample) and keeps every record of each drawn patient, so a patient drawn
    twice contributes its records twice. Every score vector is scored on the same
    resample, so a difference of two rows is a paired difference. A resample whose
    records hold a single class is redrawn, so each array holds exactly `n` valid
    resamples; the count of redrawn resamples is printed. The generator is seeded
    with `seed`, so a rerun gives the same arrays.
    scores: dict name -> score array aligned with y and groups.
    Returns dict name -> array of `n` AUROCs.
    """
    n = n or config.BOOTSTRAP_N
    rng = np.random.default_rng(seed)
    y, groups = np.asarray(y), np.asarray(groups)
    if len(np.unique(y)) < 2:
        raise ValueError("patient_bootstrap_aucs needs both classes in y")
    scores = {m: np.asarray(s) for m, s in scores.items()}
    pats = np.unique(groups)
    rows_of = {p: np.where(groups == p)[0] for p in pats}
    aucs = {m: [] for m in scores}
    done, redrawn = 0, 0
    while done < n:
        chosen = rng.choice(pats, len(pats), replace=True)
        b = np.concatenate([rows_of[p] for p in chosen])
        if len(np.unique(y[b])) < 2:
            redrawn += 1
            continue
        for m, s in scores.items():
            aucs[m].append(roc_auc_score(y[b], s[b]))
        done += 1
    print(f"    patient bootstrap: {n} resamples, {redrawn} single-class resamples redrawn", flush=True)
    return {m: np.array(v) for m, v in aucs.items()}


def bootstrap_auroc_ci(y, score, groups, n=None, seed=0):
    """Patient-level bootstrap 95% CI of the AUROC of one score vector.

    The resamples are those of `patient_bootstrap_aucs` (patients with replacement,
    all records of a drawn patient kept, single-class resamples redrawn and counted).
    The point estimate is the AUROC on the original scores; the bootstrap gives only
    the 2.5th to 97.5th percentile interval. Returns (auroc, ci_lo, ci_hi).
    """
    aucs = patient_bootstrap_aucs({"score": score}, y, groups, n=n, seed=seed)["score"]
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return float(roc_auc_score(np.asarray(y), np.asarray(score))), float(lo), float(hi)


def _scores_for_fold(method, recs, tensor, tr, te, y, seed):
    """Return the out-of-fold decision scores of the test rows of one fold, rescaled by
    fold_rescale with the same model's scores on the training rows."""
    if method == "bttr":
        clf = BTTRClassifier().fit(tensor[tr], y[tr])
        return fold_rescale(clf.decision_function(tensor[tr]), clf.decision_function(tensor[te]))

    if method == "clinical_lr":
        Xtr = bl.clinical_features([recs[i] for i in tr])
        Xte = bl.clinical_features([recs[i] for i in te])

    elif method == "cp_surrogate":
        Xtr, Xte = bl.cp_train_test_features(tensor[tr], tensor[te], seed=seed)

    else:
        raise ValueError(method)

    sc = StandardScaler().fit(np.nan_to_num(Xtr))
    Xtr, Xte = sc.transform(np.nan_to_num(Xtr)), sc.transform(np.nan_to_num(Xte))
    lr = LogisticRegression(max_iter=1000, random_state=seed).fit(Xtr, y[tr])
    return fold_rescale(lr.decision_function(Xtr), lr.decision_function(Xte))


def evaluate_method(method, recs, y, groups, seed=0, frac=1.0, tensor=None):
    """Patient-grouped CV. `frac` subsamples each TRAIN fold (learning curve)."""
    if tensor is None:
        tensor = pp.build_tensor(recs)
    skf = StratifiedGroupKFold(n_splits=config.CV_N_SPLITS, shuffle=True, random_state=seed)
    rng = np.random.default_rng(seed)
    oof_y, oof_s, oof_g = [], [], []
    for tr, te in skf.split(np.zeros(len(y)), y, groups):
        if frac < 1.0:
            keep = max(4, int(len(tr) * frac))
            # subsample train while keeping both classes present
            tr = _stratified_subsample(tr, y, keep, rng)
        oof_s.append(_scores_for_fold(method, recs, tensor, tr, te, y, seed))
        oof_y.append(y[te])
        oof_g.append(np.asarray(groups)[te])
    oof_y, oof_s = np.concatenate(oof_y), np.concatenate(oof_s)
    oof_g = np.concatenate(oof_g)
    auc, lo, hi = bootstrap_auroc_ci(oof_y, oof_s, oof_g, seed=seed)
    return {
        "method": method, "frac": frac,
        "auroc": auc, "ci_lo": lo, "ci_hi": hi,
        "auprc": average_precision_score(oof_y, oof_s),
        "bal_acc": balanced_accuracy_score(oof_y, (oof_s >= np.median(oof_s)).astype(int)),
        "n": int(len(oof_y)), "n_pos": int(oof_y.sum()),
    }


def _stratified_subsample(tr, y, keep, rng):
    pos = tr[y[tr] == 1]; neg = tr[y[tr] == 0]
    kp = max(2, int(keep * len(pos) / len(tr)))
    kn = max(2, keep - kp)
    sel = np.concatenate([rng.choice(pos, min(kp, len(pos)), replace=False),
                          rng.choice(neg, min(kn, len(neg)), replace=False)])
    return sel
