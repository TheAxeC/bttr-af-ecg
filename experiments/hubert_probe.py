"""Frozen HuBERT-ECG embeddings and the linear probe on AF-in-SR.

The encoder is a pretrained HuBERT-ECG checkpoint, held frozen (eval mode, no
gradient, never trained here). Its input is the first 5 s of the 12 cleaned leads at
100 Hz, concatenated and z-normalised per record; the mean-pooled last hidden state
(512 dimensions for the small checkpoint, the checkpoint's hidden size in general) is
the embedding. The probe is a training-fold standard scaler and an L2 logistic
regression, scored patient-grouped 5-fold with patient-bootstrap CIs. Out-of-fold scores
are pooled over the folds after core.evaluate.fold_rescale: each fold's test decision
scores are z-scored by the mean and SD of the same model's scores on that fold's
training rows.

The checkpoint name is a parameter (`--checkpoint`, default
Edoardo-Coppola/hubert-ecg-small), so the base and large checkpoints run through the
same code, here and in final_eval, paired_test, benchmark_draws and pooled_paired. Each
checkpoint is loaded at the revision pinned in CHECKPOINT_REVISIONS, and has its own
embedding cache and result files (checkpoint_file).

Usage: python -m experiments.hubert_probe [--checkpoint Edoardo-Coppola/hubert-ecg-base]
Writes results/hubert_probe.csv (small checkpoint) or results/hubert_probe_<name>.csv,
and the embedding cache of the checkpoint (results/hubert_emb.npz or
results/hubert_emb_<name>.npz).
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from core import config
from core import preprocess as pp
from core.bttr_model import BTTRClassifier
from core.evaluate import fold_rescale
from experiments.harden_afsr import _afsr_frames, _build_recs, load_db

SEED = 0
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
SEC = 5           # seconds of input
INPUT_FS = 100    # Hz; the records are the 100 Hz PTB-XL files
DEFAULT_CHECKPOINT = "Edoardo-Coppola/hubert-ecg-small"
# The pinned Hugging Face commit of each checkpoint, used by every download and load.
CHECKPOINT_REVISIONS = {
    "Edoardo-Coppola/hubert-ecg-small": "eca1c5af82da493a86a2bf0a89733234c9c3617d",
    "Edoardo-Coppola/hubert-ecg-base": "8ffa1ad3593366ca45f5351d75317d4ff8f14465",
    "Edoardo-Coppola/hubert-ecg-large": "f297337d4e33198800441e3d64e0dd393774637f",
}
# Pretraining heads in the checkpoints that HubertModel has no place for; dropped on load.
PRETRAINING_HEADS = ("final_proj", "label_embedding")


def revision_of(checkpoint):
    """The pinned revision of a checkpoint; a checkpoint without one raises."""
    if checkpoint not in CHECKPOINT_REVISIONS:
        raise KeyError(f"{checkpoint} has no pinned revision; add its commit hash to CHECKPOINT_REVISIONS "
                       f"(pinned: {', '.join(CHECKPOINT_REVISIONS)})")
    return CHECKPOINT_REVISIONS[checkpoint]


def checkpoint_name(checkpoint):
    """The model part of a checkpoint name, independent of its owner, e.g. 'hubert-ecg-base'."""
    return checkpoint.rstrip("/").split("/")[-1]


def checkpoint_file(filename, checkpoint=DEFAULT_CHECKPOINT):
    """The result or cache file name of a checkpoint: `filename` itself for the default
    small checkpoint, `<stem>_<name>.<ext>` for any other (hubert_emb_hubert-ecg-base.npz)."""
    if checkpoint == DEFAULT_CHECKPOINT:
        return filename
    stem, ext = filename.rsplit(".", 1)
    return f"{stem}_{checkpoint_name(checkpoint)}.{ext}"


# The folder of the embedding caches; None means config.RESULTS_DIR. A driver that must leave
# results/ untouched (experiments/confounders.py --out-dir) points it at its own folder.
EMB_CACHE_DIR = None


def emb_cache_path(checkpoint=DEFAULT_CHECKPOINT):
    folder = config.RESULTS_DIR if EMB_CACHE_DIR is None else EMB_CACHE_DIR
    return folder / checkpoint_file("hubert_emb.npz", checkpoint)


def probe_csv_path(checkpoint=DEFAULT_CHECKPOINT):
    return config.RESULTS_DIR / checkpoint_file("hubert_probe.csv", checkpoint)


def add_checkpoint_argument(parser):
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT, choices=list(CHECKPOINT_REVISIONS),
                        help="HuBERT-ECG checkpoint whose probe is scored (default: the small checkpoint)")


def load_hubert(checkpoint=DEFAULT_CHECKPOINT):
    """Load the pinned weights into trusted transformers HubertModel (no remote code), frozen.

    The pretraining heads (PRETRAINING_HEADS) are dropped; any other missing or
    unexpected key raises."""
    import json
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import HubertConfig, HubertModel
    repo, rev = checkpoint, revision_of(checkpoint)
    cfg = HubertConfig.from_dict(json.load(open(hf_hub_download(repo, "config.json", revision=rev))))
    model = HubertModel(cfg)
    sd = load_file(hf_hub_download(repo, "model.safetensors", revision=rev))
    heads = [k for k in sd if k.startswith(PRETRAINING_HEADS)]
    sd = {k: v for k, v in sd.items() if k not in heads}
    miss, unexp = model.load_state_dict(sd, strict=False)
    if miss or unexp:
        raise RuntimeError(f"HuBERT-ECG {repo}@{rev[:12]}: missing keys {list(miss)[:10]} "
                           f"({len(miss)}), unexpected keys {list(unexp)[:10]} ({len(unexp)})")
    print(f"loaded HuBERT-ECG {repo}@{rev[:12]}: {len(sd)} tensors, {len(heads)} pretraining-head tensors dropped")
    for p in model.parameters():
        p.requires_grad_(False)
    return model.to(DEV).eval()


def embed(model, recs):
    """Each record -> concat 12-lead 5 s at 100 Hz, per-record z-norm -> mean-pooled
    hidden state (512-d for the small checkpoint)."""
    embs = []
    with torch.no_grad():
        for r in recs:
            if int(r.fs) != INPUT_FS:
                raise ValueError(f"record {r.record_id}: HuBERT-ECG input is {INPUT_FS} Hz, got {r.fs} Hz")
            sig = pp.clean(r.signal, r.fs, decimate_factor=1)        # (T,12) at 100 Hz
            n = SEC * INPUT_FS
            x = sig[:n] if len(sig) >= n else np.pad(sig, ((0, n - len(sig)), (0, 0)))
            x = x.T.reshape(-1)                                       # concat leads -> (12*n,)
            x = (x - x.mean()) / (x.std() + 1e-6)
            iv = torch.tensor(x, dtype=torch.float32, device=DEV)[None]
            out = model(input_values=iv).last_hidden_state           # (1, frames, hidden)
            embs.append(out.mean(1).squeeze(0).cpu().numpy())
    return np.array(embs)


def preprocessing_fingerprint():
    """sha256 of the source of every function that turns a record into the encoder input
    (the signal reader of core/data.py, the core/preprocess.py filters and clean, and embed),
    of their settings, of the versions of the libraries they and the encoder use, and of the device."""
    from importlib import metadata
    from core import data as datamod
    parts = [inspect.getsource(f) for f in (datamod._read_signal, pp._baseline, pp._notch,
                                            pp._denoise_1d, pp.clean, embed)]
    parts.append(repr((config.WAVELET, config.WAVELET_LEVEL, config.WAVELET_THRESHOLD, SEC, INPUT_FS)))
    parts.append(repr([(d, metadata.version(d)) for d in
                       ("wfdb", "numpy", "scipy", "PyWavelets", "torch", "transformers", "safetensors")]))
    parts.append(str(DEV))
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def cache_record(checkpoint):
    """What an embedding cache must record to be reused for `checkpoint`."""
    return {"checkpoint": checkpoint, "revision": revision_of(checkpoint),
            "preprocessing": preprocessing_fingerprint()}


_MODELS = {}     # checkpoint name -> loaded frozen model


def embeddings_for(recs, checkpoint=DEFAULT_CHECKPOINT):
    """HuBERT-ECG embeddings of `recs` under `checkpoint`, in their order, from that
    checkpoint's cache (emb_cache_path) keyed by ecg_id.

    The cache records the checkpoint, its pinned revision and the preprocessing
    fingerprint; a cache whose record differs from cache_record(checkpoint) is not
    reused, and every record is embedded again. Records not yet in the cache are
    embedded with the frozen model of the checkpoint and added to its cache, so any
    control draw can be scored. A checkpoint never reads another checkpoint's cache."""
    want = cache_record(checkpoint)          # raises for an unpinned checkpoint, before any read
    path = emb_cache_path(checkpoint)
    cache = {}
    if path.exists():
        z = np.load(path)
        have = {k: str(z[k]) for k in want if k in z.files}
        if have == want:
            cache = dict(zip(z["ecg_id"].tolist(), z["emb"]))
        else:
            diff = [k for k in want if have.get(k) != want[k]]
            print(f"  {path.name}: recorded {', '.join(diff)} differ from {checkpoint}@{want['revision'][:12]} "
                  f"with the current preprocessing; not reused, every record is embedded again")
    todo = [r for r in recs if int(r.record_id) not in cache]
    if todo:
        if checkpoint not in _MODELS:
            _MODELS[checkpoint] = load_hubert(checkpoint)
        new = embed(_MODELS[checkpoint], todo)
        for r, e in zip(todo, new):
            cache[int(r.record_id)] = e
        ids = sorted(cache)
        np.savez(path, ecg_id=np.array(ids), emb=np.stack([cache[i] for i in ids]),
                 **{k: np.array(v) for k, v in want.items()})
    return np.stack([cache[int(r.record_id)] for r in recs])


def oof(method, recs, X, emb, y, groups):
    """Out-of-fold scores of BTTR or the C = 0.1 probe; each fold's test decision scores are
    rescaled by fold_rescale with the same model's scores on that fold's training rows."""
    s = np.full(len(y), np.nan)
    outer = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    for tr, te in outer.split(np.zeros(len(y)), y, groups):
        if method == "bttr":
            clf = BTTRClassifier(nfactor=8).fit(X[tr], y[tr])
            s[te] = fold_rescale(clf.decision_function(X[tr]), clf.decision_function(X[te]))
        else:  # hubert linear probe
            sc = StandardScaler().fit(emb[tr])
            Ztr = sc.transform(emb[tr])
            lr = LogisticRegression(max_iter=2000, C=0.1, random_state=SEED).fit(Ztr, y[tr])
            s[te] = fold_rescale(lr.decision_function(Ztr), lr.decision_function(sc.transform(emb[te])))
    return s


def boot(scores, y, g, ref="bttr", n=2000):
    """Patient bootstrap of each method's AUROC and of its difference to `ref`.

    Each resample draws patients with replacement and keeps every record of each drawn
    patient, with multiplicity; all methods are scored on the same resample. A
    single-class resample is redrawn, so each interval rests on exactly n valid
    resamples, and the count of redrawn resamples is printed. The generator is seeded
    with SEED. Returns per method (AUROC on the original scores, 2.5th percentile,
    97.5th percentile, point difference to `ref` on the original scores, fraction of
    resamples in which the method's AUROC is above `ref`'s).
    """
    rng = np.random.default_rng(SEED); pats = np.unique(g)
    idx = {p: np.where(g == p)[0] for p in pats}; coll = {m: [] for m in scores}; dl = {m: [] for m in scores}
    redrawn = 0
    while len(coll[ref]) < n:
        ch = rng.choice(pats, len(pats), True); ii = np.concatenate([idx[p] for p in ch])
        if len(np.unique(y[ii])) < 2:
            redrawn += 1
            continue
        a = {m: roc_auc_score(y[ii], s[ii]) for m, s in scores.items()}
        for m in scores:
            coll[m].append(a[m]); dl[m].append(a[m] - a[ref])
    print(f"  patient bootstrap: {n} resamples, {redrawn} single-class resamples redrawn")
    pt = {m: float(roc_auc_score(y, s)) for m, s in scores.items()}
    return {m: (pt[m], float(np.percentile(coll[m], 2.5)), float(np.percentile(coll[m], 97.5)),
               pt[m] - pt[ref], float(np.mean(np.array(dl[m]) > 0))) for m in scores}


def main(argv=None):
    ap = argparse.ArgumentParser()
    add_checkpoint_argument(ap)
    checkpoint = ap.parse_args(argv).checkpoint
    print(f"device={DEV} checkpoint={checkpoint}")
    db = load_db(); rows = []
    for inc, tag in ((False, "AFIB (primary)"), (True, "AFIB+AFLT (secondary)")):
        pos, healthy = _afsr_frames(db, inc); recs = _build_recs(pos, healthy, SEED)
        y = np.array([r.label for r in recs]); g = np.array([r.patient_id for r in recs])
        config.TENSORISATION = "median_beat"; X = pp.build_tensor(recs)
        emb = embeddings_for(recs, checkpoint)
        print(f"[{tag}] emb shape {emb.shape}")
        scores = {"bttr": oof("bttr", recs, X, emb, y, g), "hubert": oof("hubert", recs, X, emb, y, g)}
        ci = boot(scores, y, g, "bttr")
        for m in ("bttr", "hubert"):
            mu, lo, hi, dm, dp = ci[m]; ap = average_precision_score(y, scores[m])
            print(f"  {m:8s} AUROC={mu:.3f} [{lo:.3f},{hi:.3f}] AUPRC={ap:.3f}  dvs_bttr={dm:+.3f} P(>0)={dp:.2f}")
            rows.append({"cohort": tag, "method": m, "auroc": mu, "ci_lo": lo, "ci_hi": hi, "auprc": ap, "d_vs_bttr": dm, "p_gt0": dp})
    out = probe_csv_path(checkpoint)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
