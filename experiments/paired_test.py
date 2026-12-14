"""Paired BTTR-minus-baseline AUROC differences (Table 2).

For each cohort, every method is scored out-of-fold on the seed-0 draw under the
same patient-grouped 5-fold split. For each baseline the script reports the point
estimate of the difference (BTTR AUROC minus baseline AUROC on the pooled
out-of-fold scores), the 95% percentile interval of the paired patient-level
bootstrap (patients resampled with replacement, both methods scored on the same
resample), and the fraction of resamples in which BTTR is higher.

The ridge logistic regression on the flattened median beat ("linear") is fit by
core.baselines.linear_fit on the training part of each outer fold only, with C chosen
by the pooled AUROC of an inner patient-grouped 5-fold CV over
core.baselines.LINEAR_C_GRID, the rule _hubert_tuned_c below applies to the probe.

Every method's out-of-fold scores are pooled over the folds after
core.evaluate.fold_rescale: each fold's test decision scores are z-scored by the mean
and SD of the same model's scores on that fold's training rows.

The HuBERT-ECG probe is reported twice: with its fixed C=0.1, and with C chosen
by an inner patient-grouped 3-fold CV inside each training fold, so that no
setting of any baseline is chosen on test data.

Usage: python -m experiments.paired_test [--checkpoint Edoardo-Coppola/hubert-ecg-base]
With no argument: BTTR minus every baseline with the small HuBERT-ECG probe, to
results/paired_test.csv. With --checkpoint: BTTR minus the probe of that checkpoint
(C = 0.1 and the tuned C) on the same seed-0 draws, folds and bootstrap, to
results/paired_test_<name>.csv (hubert_probe.checkpoint_file).
"""
from __future__ import annotations
import argparse
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from core import config, preprocess as pp
from core.evaluate import fold_rescale
from experiments.attia_cnn import cnn_oof
from experiments.hubert_probe import DEFAULT_CHECKPOINT, add_checkpoint_argument, checkpoint_file, embeddings_for
from experiments.harden_afsr import _afsr_frames, _build_recs, load_db
K, SEED = 8, 0
C_GRID = (0.001, 0.01, 0.1, 1.0)


def _hubert_tuned_c(emb, y, g, tr):
    """Inner patient-grouped 3-fold CV on the training rows only; returns the best C.

    Each inner fold's validation logits are z-scored by fold_rescale with the same model's
    logits on the inner training rows before the inner folds are pooled and scored by one
    AUROC, the rule of the outer evaluation."""
    best_c, best = C_GRID[0], -1.0
    inner = StratifiedGroupKFold(3, shuffle=True, random_state=SEED)
    for c in C_GRID:
        iy, isx = [], []
        for itr, ite in inner.split(np.zeros(len(tr)), y[tr], g[tr]):
            a, b = tr[itr], tr[ite]
            sc = StandardScaler().fit(emb[a])
            Za = sc.transform(emb[a])
            lr = LogisticRegression(max_iter=2000, C=c, random_state=SEED).fit(Za, y[a])
            isx.append(fold_rescale(lr.decision_function(Za), lr.decision_function(sc.transform(emb[b])))); iy.append(y[b])
        auc = roc_auc_score(np.concatenate(iy), np.concatenate(isx))
        if auc > best:
            best, best_c = auc, c
    return best_c

def oof(method, recs, T, emb, y, g):
    """Out-of-fold scores on the seed-0 split: experiments.final_eval.oof with fold seed SEED,
    so Table 2 and Table 1 score every method by one code path (rescaled per fold)."""
    from experiments.final_eval import oof as _oof   # final_eval imports this module
    return _oof(method, recs, T, emb, y, g, fold_seed=SEED)

def paired(scores,y,g,ref="bttr",n=2000):
    """Paired patient bootstrap of the AUROC difference ref minus each other method.

    Each resample draws patients with replacement (all records of a drawn patient kept,
    with multiplicity) and scores every method on that same resample. A single-class
    resample is redrawn, so the interval rests on exactly n valid resamples, and the
    count of redrawn resamples is printed. The generator is seeded with SEED.
    Returns per method (point difference on the original scores, 2.5th percentile,
    97.5th percentile, fraction of resamples with a positive difference).
    """
    rng=np.random.default_rng(SEED); pats=np.unique(g); idx={p:np.where(g==p)[0] for p in pats}
    diffs={m:[] for m in scores if m!=ref}; redrawn=0
    while len(diffs[next(iter(diffs))])<n:
        ch=rng.choice(pats,len(pats),True); ii=np.concatenate([idx[p] for p in ch])
        if len(np.unique(y[ii]))<2: redrawn+=1; continue
        a={m:roc_auc_score(y[ii],s[ii]) for m,s in scores.items()}
        for m in diffs: diffs[m].append(a[ref]-a[m])
    print(f"  paired patient bootstrap: {n} resamples, {redrawn} single-class resamples redrawn")
    pt={m:roc_auc_score(y,scores[ref])-roc_auc_score(y,scores[m]) for m in diffs}
    return {m:(float(pt[m]),float(np.percentile(d,2.5)),float(np.percentile(d,97.5)),float(np.mean(np.array(d)>0))) for m,d in diffs.items()}

def main(argv=None):
    ap=argparse.ArgumentParser(); add_checkpoint_argument(ap)
    checkpoint=ap.parse_args(argv).checkpoint; small=checkpoint==DEFAULT_CHECKPOINT
    db=load_db(); rows=[]
    for inc,tag in ((False,"AFIB (primary)"),(True,"AFIB+AFLT (secondary)")):
        pos,healthy=_afsr_frames(db,inc); recs=_build_recs(pos,healthy,SEED)
        y=np.array([r.label for r in recs]); g=np.array([r.patient_id for r in recs])
        config.TENSORISATION="median_beat"; T=pp.build_tensor(recs)
        emb=embeddings_for(recs,checkpoint)
        methods=("bttr","hubert","hubert_tuned","clinical","cp","linear") if small else ("bttr","hubert","hubert_tuned")
        scores={m:oof(m,recs,T,emb,y,g) for m in methods}
        if small: scores["cnn"]=cnn_oof(np.transpose(T,(0,2,1)).astype(np.float32),y,g)
        print(f"\n=== {tag}: paired BTTR - baseline AUROC difference (patient bootstrap)"+("" if small else f", HuBERT-ECG {checkpoint}")+" ===")
        pd_=paired(scores,y,g,"bttr")
        for m,(pt,lo,hi,pg) in pd_.items():
            print(f"  BTTR - {m:12s} delta={pt:+.3f} [{lo:+.3f},{hi:+.3f}]  P(BTTR>{m})={pg:.2f}")
            rows.append({"cohort":tag,"baseline":m,"delta":round(pt,3),"ci_lo":round(lo,3),"ci_hi":round(hi,3),"frac_bttr_higher":round(pg,2)})
    out=config.RESULTS_DIR/checkpoint_file("paired_test.csv",checkpoint)
    pd.DataFrame(rows).to_csv(out,index=False)
    print(f"\nWrote {out}")


if __name__=="__main__": main()
