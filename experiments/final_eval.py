"""Unified, consistent benchmark table: BTTR vs CP vs CNN vs HuBERT-ECG (foundation
model) vs clinical vs the ridge logistic regression on the flattened median beat, ALL
under identical patient-grouped 5-fold + patient-bootstrap CIs. HuBERT uses the saved
embeddings from hubert_probe.py. The ridge logistic baseline ("linear") is fit by
core.baselines.linear_fit on the training part of each outer fold only: scaler, inner
patient-grouped 5-fold search of C by the pooled inner AUROC (the rule of the tuned
HuBERT probe) and the refit with that C. Every method's out-of-fold scores are pooled
over the folds after core.evaluate.fold_rescale: each fold's test decision scores are
z-scored by the mean and SD of the same model's scores on that fold's training rows.

Usage: python -m experiments.final_eval [--checkpoint Edoardo-Coppola/hubert-ecg-base]
With no argument: every method with the small HuBERT-ECG probe, to
results/final_table.csv. With --checkpoint: the probe of that checkpoint (C = 0.1 and
the tuned C) on the same seed-0 draws, folds and bootstrap, to
results/final_table_<name>.csv (hubert_probe.checkpoint_file).
"""
from __future__ import annotations

import argparse
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from core import baselines as bl
from core import config
from core import preprocess as pp
from core.evaluate import fold_rescale
from experiments.attia_cnn import cnn_oof
from experiments.hubert_probe import DEFAULT_CHECKPOINT, add_checkpoint_argument, checkpoint_file, embeddings_for
from experiments.paired_test import _hubert_tuned_c
from core.bttr_model import BTTRClassifier
from experiments.harden_afsr import _afsr_frames, _build_recs, load_db

K, SEED = 8, 0


def oof(method, recs, T, emb, y, g, fold_seed=SEED, info=None):
    """Out-of-fold scores of one method under StratifiedGroupKFold(5, shuffle, fold_seed).

    Each fold's test scores are the model's decision scores (BTTR's decision_function,
    the logit of every logistic regression), z-scored by core.evaluate.fold_rescale with
    the same model's scores on that fold's training rows, then pooled over the folds.
    With a dict as info, the outer folds are appended to info["folds"] as (tr, te), the
    pooled scores before rescaling are kept in info["raw"] and, for the tuned methods
    (hubert_tuned, linear), the C chosen in each fold is appended to info["c"]."""
    s = np.full(len(y), np.nan); raw = np.full(len(y), np.nan)
    sk = StratifiedGroupKFold(5, shuffle=True, random_state=fold_seed)
    for tr, te in sk.split(np.zeros(len(y)), y, g):
        if info is not None:
            info.setdefault("folds", []).append((tr, te))
        if method == "bttr":
            clf = BTTRClassifier(nfactor=K).fit(T[tr], y[tr])
            s_tr, s_te = clf.decision_function(T[tr]), clf.decision_function(T[te])
        elif method == "cp":
            Xtr, Xte = bl.cp_train_test_features(T[tr], T[te], rank=8, seed=SEED)
            sc = StandardScaler().fit(np.nan_to_num(Xtr))
            Ztr = sc.transform(np.nan_to_num(Xtr))
            lr = LogisticRegression(max_iter=1000, random_state=SEED).fit(Ztr, y[tr])
            s_tr, s_te = lr.decision_function(Ztr), lr.decision_function(sc.transform(np.nan_to_num(Xte)))
        elif method == "clinical":
            Xtr = np.nan_to_num(bl.clinical_features([recs[i] for i in tr]))
            Xte = np.nan_to_num(bl.clinical_features([recs[i] for i in te]))
            sc = StandardScaler().fit(Xtr)
            Ztr = sc.transform(Xtr)
            lr = LogisticRegression(max_iter=1000, random_state=SEED).fit(Ztr, y[tr])
            s_tr, s_te = lr.decision_function(Ztr), lr.decision_function(sc.transform(Xte))
        elif method in ("hubert", "hubert_tuned"):
            c = 0.1 if method == "hubert" else _hubert_tuned_c(emb, y, g, tr)
            if info is not None and method == "hubert_tuned":
                info.setdefault("c", []).append(c)
            sc = StandardScaler().fit(emb[tr])
            Ztr = sc.transform(emb[tr])
            lr = LogisticRegression(max_iter=2000, C=c, random_state=SEED).fit(Ztr, y[tr])
            s_tr, s_te = lr.decision_function(Ztr), lr.decision_function(sc.transform(emb[te]))
        elif method == "linear":
            fit = bl.linear_fit(T[tr], y[tr], g[tr])
            s_tr, s_te = fit.decision_function(T[tr]), fit.decision_function(T[te])
            if info is not None:
                info.setdefault("c", []).append(fit.c)
        else:
            raise ValueError(f"unknown method {method!r}")
        raw[te] = s_te
        s[te] = fold_rescale(s_tr, s_te)
    if info is not None:
        info["raw"] = raw
    return s


def boot(scores, y, g, n=2000):
    """Patient bootstrap 95% CI of the AUROC of each method (Table 1, P2).

    Uses core.evaluate.patient_bootstrap_aucs with seed SEED: patients resampled
    with replacement, all records of a drawn patient kept, every method scored on
    the same resample, a single-class resample redrawn so each interval rests on
    exactly n valid resamples, and the redrawn count printed. Returns per method
    (AUROC on the original out-of-fold scores, 2.5th percentile, 97.5th percentile).
    """
    from core.evaluate import patient_bootstrap_aucs
    coll = patient_bootstrap_aucs(scores, y, g, n=n, seed=SEED)
    return {m: (float(roc_auc_score(y, scores[m])), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for m, v in coll.items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    add_checkpoint_argument(ap)
    checkpoint = ap.parse_args(argv).checkpoint
    small = checkpoint == DEFAULT_CHECKPOINT
    methods = ("bttr", "cp", "cnn", "hubert", "clinical", "linear") if small else ("hubert", "hubert_tuned")
    db = load_db(); rows = []
    for inc, tag in ((False, "AFIB (primary)"), (True, "AFIB+AFLT (secondary)")):
        pos, healthy = _afsr_frames(db, inc); recs = _build_recs(pos, healthy, SEED)
        y = np.array([r.label for r in recs]); g = np.array([r.patient_id for r in recs])
        config.TENSORISATION = "median_beat"; T = pp.build_tensor(recs)
        emb = embeddings_for(recs, checkpoint)
        if small:
            Xcnn = np.transpose(T, (0, 2, 1)).astype(np.float32)
            scores = {"bttr": oof("bttr", recs, T, emb, y, g),
                      "cp": oof("cp", recs, T, emb, y, g),
                      "hubert": oof("hubert", recs, T, emb, y, g),
                      "clinical": oof("clinical", recs, T, emb, y, g),
                      "cnn": cnn_oof(Xcnn, y, g),
                      "linear": oof("linear", recs, T, emb, y, g)}
        else:
            scores = {m: oof(m, recs, T, emb, y, g) for m in methods}
        ci = boot(scores, y, g)
        print(f"\n=== {tag}  n={len(y)} pos={int(y.sum())}" + ("" if small else f"  HuBERT-ECG {checkpoint}") + " ===")
        for m in methods:
            mu, lo, hi = ci[m]; ap_ = average_precision_score(y, scores[m])
            print(f"  {m:9s} AUROC={mu:.3f} [{lo:.3f},{hi:.3f}]  AUPRC={ap_:.3f}")
            rows.append({"cohort": tag, "method": m, "auroc": round(mu, 3), "ci_lo": round(lo, 3), "ci_hi": round(hi, 3), "auprc": round(ap_, 3)})
    out = config.RESULTS_DIR / checkpoint_file("final_table.csv", checkpoint)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
