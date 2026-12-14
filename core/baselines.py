"""Baselines: the clinical yardstick and the thesis's CP-features surrogate.

`clinical_lr`  - interpretable RR/P-wave/QRS features + logistic regression. For
                 SR-vs-AF this should sit near the achievable ceiling from a handful
                 of numbers; it is what BTTR's interpretable blocks are measured against.
`cp_surrogate` - exactly what the thesis did: fit one CP/PARAFAC on the TRAINING
                 tensor, use the sample-mode factor as features, logistic regression.
                 Made inductive here (CP fit on train; test projected onto the fixed
                 factors) so the comparison to BTTR is fair rather than leaky.
`linear_fit`   - the ridge logistic baseline: an L2-regularised logistic regression on
                 the flattened aligned median beat (the tensor BTTR receives), standardised
                 and with C tuned by the pooled AUROC of an inner patient-grouped CV (the
                 rule of the tuned HuBERT probe, inner logits rescaled per inner fold by
                 core.evaluate.fold_rescale), all on the training rows
                 given. Its coefficients reshape to one (time x lead) map.
"""
from __future__ import annotations

import numpy as np
import tensorly as tl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from tensorly.decomposition import parafac

from core import config
from core import preprocess as pp


# --------------------------------------------------------------------------- #
# Clinical features                                                           #
# --------------------------------------------------------------------------- #
def _clinical_one(rec):
    lead = config.LEAD_NAMES.index(config.RHYTHM_LEAD)
    sig = pp.clean(rec.signal, rec.fs, decimate_factor=1)
    fs = rec.fs
    peaks = pp.detect_rpeaks(sig[:, lead], fs)
    if len(peaks) < 3:
        return [0, 0, 0, 0, 0, 0, float(np.median(np.ptp(sig, 0)))]
    rr = np.diff(peaks) / fs
    drr = np.diff(rr)
    # P-wave energy proxy in the PR segment relative to QRS
    a, bb, q = int(0.20 * fs), int(0.08 * fs), int(0.05 * fs)
    pr, qrs = [], []
    for r in peaks:
        if r - a >= 0 and r + q <= len(sig):
            pr.append(np.sum(sig[r - a:r - bb, lead] ** 2))
            qrs.append(np.sum(sig[r - q:r + q, lead] ** 2) + 1e-9)
    pwave = float(np.mean(pr) / np.mean(qrs)) if pr else 0.0
    return [rr.mean(), rr.std(), np.sqrt(np.mean(drr ** 2)),      # rr_mean, rr_std, rmssd
            rr.std() / rr.mean() if rr.mean() else 0,             # rr_cv
            float(np.mean(np.abs(drr) > 0.05)),                   # pNN50
            pwave, float(np.median(np.ptp(sig, 0)))]              # pwave proxy, qrs amp


def clinical_features(recordings):
    return np.array([_clinical_one(r) for r in recordings], dtype=float)


# --------------------------------------------------------------------------- #
# CP-features surrogate (the thesis pipeline, made inductive)                  #
# --------------------------------------------------------------------------- #
def _fit_cp(tensor, rank, seed):
    (w, factors) = parafac(tl.tensor(tensor), rank=rank, n_iter_max=100, tol=1e-7,
                           init="svd", svd="truncated_svd", normalize_factors=True,
                           l2_reg=1e-3, random_state=seed)
    A, B, C = factors
    return A * w[None, :], B, C


def cp_train_test_features(train_tensor, test_tensor, rank=8, seed=0):
    """Fit CP on TRAIN only; project TEST onto the fixed (B,C) factors via
    Khatri-Rao least squares (so the surrogate is inductive, not leaky)."""
    A, B, C = _fit_cp(train_tensor, rank, seed)
    T, R = B.shape
    L = C.shape[0]
    kr = np.einsum("lr,tr->tlr", C, B).reshape(T * L, R)
    pinv = np.linalg.pinv(kr)
    Xtr = train_tensor.reshape(len(train_tensor), T * L) @ pinv.T   # == A up to lstsq
    Xte = test_tensor.reshape(len(test_tensor), T * L) @ pinv.T
    return Xtr, Xte


# --------------------------------------------------------------------------- #
# Ridge logistic regression on the flattened median beat                      #
# --------------------------------------------------------------------------- #
# C grid of the inner search: 17 log-spaced values from 1e-6 to 1e2, half a decade apart.
LINEAR_C_GRID = tuple(float(c) for c in np.logspace(-6, 2, 17))
LINEAR_INNER_FOLDS = 5
LINEAR_INNER_SEED = 0      # random_state of the inner StratifiedGroupKFold, fixed so the chosen C is reproducible
LINEAR_MAX_ITER = 5000


def linear_flatten(tensor):
    """(N, T, L) -> (N, T * L), each record flattened time by lead (row-major, lead fastest)."""
    return np.asarray(tensor, dtype=np.float64).reshape(len(tensor), -1)


def _linear_model(c):
    return LogisticRegression(C=c, max_iter=LINEAR_MAX_ITER, random_state=LINEAR_INNER_SEED)


def linear_inner_splits(y, groups):
    """Inner StratifiedGroupKFold(5) splits, grouped by patient, of the rows given."""
    inner = StratifiedGroupKFold(LINEAR_INNER_FOLDS, shuffle=True, random_state=LINEAR_INNER_SEED)
    return list(inner.split(np.zeros(len(y)), y, groups))


def linear_tune_c(X, y, groups):
    """Choose C over LINEAR_C_GRID on the rows given by the rule of the tuned HuBERT probe
    (experiments.paired_test._hubert_tuned_c).

    Each inner split fits its own scaler and model on its inner training rows and scores
    its inner validation rows by the logit (decision_function), z-scored by
    core.evaluate.fold_rescale with the same model's logits on the inner training rows;
    for each C the rescaled inner out-of-fold scores of the five inner folds are pooled and
    scored by one AUROC, the rule the outer evaluation uses. The C with the highest pooled
    AUROC is returned, the smaller C on a tie.
    Returns (C, {C: pooled inner AUROC}, {C: per-fold inner AUROCs})."""
    from core.evaluate import fold_rescale   # core.evaluate imports this module
    splits = linear_inner_splits(y, groups)
    pooled, folds = {}, {}
    for c in LINEAR_C_GRID:
        s = np.full(len(y), np.nan); aucs = []
        for itr, iva in splits:
            sc = StandardScaler().fit(X[itr])
            Xi = sc.transform(X[itr])
            lr = _linear_model(c).fit(Xi, y[itr])
            s[iva] = fold_rescale(lr.decision_function(Xi), lr.decision_function(sc.transform(X[iva])))
            aucs.append(roc_auc_score(y[iva], s[iva]))
        pooled[c] = float(roc_auc_score(y, s)); folds[c] = np.array(aucs)
    best = max(LINEAR_C_GRID, key=lambda c: (pooled[c], -c))
    return best, pooled, folds


class LinearFit:
    """An L2-regularised logistic regression on the flattened median beat, fit by linear_fit."""

    def __init__(self, scaler, model, c, shape, inner_auroc, inner_fold_auroc):
        self.scaler, self.model, self.c, self.shape = scaler, model, c, shape
        self.inner_auroc, self.inner_fold_auroc = inner_auroc, inner_fold_auroc

    def predict_proba(self, tensor):
        """Probability of the positive class for each record of an (N, T, L) tensor."""
        return self.model.predict_proba(self.scaler.transform(linear_flatten(tensor)))[:, 1]

    def decision_function(self, tensor):
        """The logit of each record of an (N, T, L) tensor: the score out-of-fold pooling rescales."""
        return self.model.decision_function(self.scaler.transform(linear_flatten(tensor)))

    def coef_map(self):
        """(T, L) coefficients on the standardised inputs: the weight of each time and lead."""
        return self.model.coef_.reshape(self.shape)

    def coef_map_raw(self):
        """(T, L) coefficients on the unstandardised tensor (coefficient / feature SD): the
        scale on which BTTR's block maps are weights, since BTTR is fit on the tensor itself."""
        return (self.model.coef_[0] / self.scaler.scale_).reshape(self.shape)


def linear_fit(tensor, y, groups):
    """Fit the tuned ridge logistic baseline on the records given, and only on them.

    The scaler is fit on these records; C is chosen on these records by linear_tune_c
    (inner StratifiedGroupKFold(5) grouped by patient, pooled inner AUROC); the model
    is then refit on all of them with that C."""
    X = linear_flatten(tensor)
    y = np.asarray(y); groups = np.asarray(groups)
    c, inner, inner_folds = linear_tune_c(X, y, groups)
    sc = StandardScaler().fit(X)
    lr = _linear_model(c).fit(sc.transform(X), y)
    return LinearFit(sc, lr, c, tuple(np.asarray(tensor).shape[1:]), inner, inner_folds)


def linear_lead_profile(coef_map):
    """Per-lead profile of a (T, L) map: mean over time of |coefficient|, normalised to sum 1."""
    imp = np.abs(np.asarray(coef_map, dtype=np.float64)).mean(axis=0)
    total = imp.sum()
    if not total > 0:
        raise ValueError("linear_lead_profile: the map is all zero; a profile cannot be normalised")
    return imp / total   # no additive epsilon: at small C the coefficients are of order 1e-6
