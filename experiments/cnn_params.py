"""Size of each benchmark model against the training size of each outer fold.

Gives, for each model, its stored or trainable values and the dimension of the linear maps it
can express, against the training records of the primary cohort. On the seed-0 AFIB draw (the draw of Table 1, median_beat tensor of
65 samples by 12 leads), for each outer fold of StratifiedGroupKFold(5, shuffle=True,
random_state=0), the fold split of every driver, one row per model, fold and layer (per
block for BTTR).

Counting convention of each model (parameters, total), named on every row by count_kind:
trainable (cnn), coefficients (linear) or stored (bttr, cp). The totals of BTTR and CP are
stored values: they carry redundancy (rotations of loadings, unit-norm columns, the scale
shared by a core and b_k) and are not a measure of capacity. Totals of different count_kind
are not compared.
  - cnn: the raw trainable values of SmallCNN of experiments/attia_cnn.py built as cnn_oof
    builds it (SmallCNN(12) for the (N, 12, 65) input), sum(p.numel()) over the parameters
    with requires_grad, the conv biases before each BatchNorm included.
  - cp: the stored values of the CP surrogate and its logistic layer, fit as
    experiments.final_eval.oof fits it (time factor 65 x 8 and lead factor 12 x 8, their
    unit-norm columns included, then 8 logistic weights and 1 intercept).
  - linear: the coefficients (780) and intercept (1) of the ridge logistic regression on the
    flattened beat (core.baselines.linear_fit).
  - bttr: the stored values of BTTRClassifier(nfactor=8) fit as experiments.final_eval.oof
    fits it, per block its time loadings (65 x R_time), lead loadings (12 x R_lead), core
    (1 x R_time x R_lead) and b_k, at the ranks ACE chose.
Values fit per training record (the CP sample-mode factor, BTTR's score vectors t_k) and the
standardisation statistics are not counted for any model. BatchNorm running statistics are
buffers and are not counted.

Further columns:
  - count_kind: how the model's total is counted: trainable (every trainable value, conv
    biases before BatchNorm included), coefficients (coefficients and intercept) or stored
    (the values the fit stores, with redundancy, not capacity).
  - map_dim: the dimension of the set of input-to-score linear maps of the 780 inputs that
    the model can express over all fits with its fitted ranks. linear: 780, its coefficients
    are unconstrained. cp: the score is w^T S^-1 pinv(KR) vec(X) (KR the 780 x 8 Khatri-Rao
    matrix of the lead and time factors, core.baselines.cp_train_test_features), so one fit's
    map is a sum of R = 8 rank-one 65 x 12 matrices and the maps over all fits are the 65 x 12
    matrices of rank at most r = min(12, R), of dimension r*(77 - r) = 552 (bttr_map_dim of
    [R]); the CP factors are fit on the tensor without the labels. bttr: the
    prediction is the one map sum_k b_k W_k (bttrlib BTTR.predict, no intercept) with each
    W_k a 65 x 12 matrix of rank at most R_k, so the maps it can express are the 65 x 12
    matrices of rank at most r = min(12, sum_k R_k), of dimension r*(77 - r), computed from
    the fold's ranks. Empty for the CNN, whose prediction is not linear in the inputs.
  - block_dim (bttr, per block): R*(77 - R), the dimension of the 65 x 12 matrices of rank R,
    R = R_time = R_lead; b_k is absorbed by the scale of the core and adds nothing. The block
    map P_time G P_lead^T has matrix rank at most min(R_time, R_lead), so the formula holds
    only for equal ranks (ACE on the 65 x 12 x 1 cross-covariance gives equal ranks) and a
    block with unequal ranks raises instead of giving a wrong dimension. The block_dim of the
    blocks are not summed into a model count: every block map lies in the same 780-dimensional
    space of 65 x 12 matrices and the prediction is the one map sum_k b_k W_k, whose
    dimension over all fits is map_dim.
  - stored_values (bttr, per block): 65*R_time + 12*R_lead + R_time*R_lead + 1, equal to the
    block's parameters; BTTR's total is their sum.
  - ensemble_members, ensemble_total (cnn): cnn_oof scores the mean of N_ENS = 3 members of
    this model, so the ensemble holds members x total trainable values.
  - fit_patients, fit_records: the rows the gradient steps or the fit use. For the CNN the
    inner training part that cnn_oof carves from the outer training rows
    (StratifiedGroupKFold(4, shuffle=True, random_state=0)), the rest being its
    early-stopping validation rows; for every other model the outer training rows.
  - params_per_train_patient: total over the outer fold's training patients;
    params_per_fit_patient: total over fit_patients. Filled for the CNN and the ridge only,
    whose totals are their trainable values; empty for BTTR and CP, whose stored totals carry
    redundancy and are not capacity.
  - map_dim_per_train_patient: map_dim over the outer fold's training patients, for BTTR,
    the ridge and CP; empty for the CNN.

Usage, from code/:  python3 -m experiments.cnn_params [--out PATH]
Writes results/model_params.csv (or PATH). Every row is one model (cnn, bttr, cp, linear),
one fold (0 to 4) and one layer (the module, factor or block with its shape); every column is
per fold, and total repeats on each layer row of a model and fold. train_patients and
train_records are the patients and records of the outer fold's training rows.
"""
from __future__ import annotations

import argparse
import warnings
from contextlib import contextmanager
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

import bttrlib.bttr as bttr_mod
from core import baselines as bl
from core import config
from core import preprocess as pp
from core.bttr_model import BTTRClassifier
from experiments.attia_cnn import N_ENS, OUTER, SEED, SmallCNN
from experiments.harden_afsr import _afsr_frames, _build_recs, load_db

K = 8               # BTTR blocks, as experiments.final_eval.K
CP_RANK = 8         # CP surrogate rank, as experiments.final_eval.oof
COLUMNS = ["model", "fold", "layer", "parameters", "total", "train_patients", "train_records",
           "fit_patients", "fit_records", "params_per_train_patient", "params_per_fit_patient",
           "count_kind", "map_dim", "map_dim_per_train_patient", "block_dim", "stored_values", "ensemble_members", "ensemble_total"]
COUNT_KIND = {"cnn": "trainable", "linear": "coefficients", "bttr": "stored", "cp": "stored"}
TRAINABLE = ("cnn", "linear")   # models whose total is their trainable values, compared per patient
INT_COLUMNS = ("map_dim", "block_dim", "stored_values", "ensemble_members", "ensemble_total")
N_TIME, N_LEAD = 65, 12   # the median_beat tensor: samples by leads


def seed0_afib_draw():
    """The seed-0 AFIB draw: records, labels, patient groups and the median_beat tensor (N, 65, 12)."""
    db = load_db()
    pos, healthy = _afsr_frames(db, include_flutter=False)
    recs = _build_recs(pos, healthy, SEED)
    y = np.array([r.label for r in recs]); g = np.array([r.patient_id for r in recs])
    config.TENSORISATION = "median_beat"
    T = pp.build_tensor(recs)
    return recs, y, g, T


def outer_folds(y, g, fold_seed=SEED):
    """The outer folds of every driver: StratifiedGroupKFold(5, shuffle=True, random_state=fold_seed)."""
    sk = StratifiedGroupKFold(OUTER, shuffle=True, random_state=fold_seed)
    return list(sk.split(np.zeros(len(y)), y, g))


def cnn_fit_rows(tr, y, g):
    """The rows of the outer training rows tr that the CNN's gradient steps use (tri of cnn_oof)."""
    inner = StratifiedGroupKFold(4, shuffle=True, random_state=SEED)
    itr, _ = next(inner.split(np.zeros(len(tr)), y[tr], g[tr]))
    return tr[itr]


def cnn_layer_counts(n_leads):
    """[(layer, trainable parameters)] of a freshly built SmallCNN(n_leads), one entry per module
    that owns parameters, in the order of the model definition."""
    model = SmallCNN(n_leads)
    counts = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        mod_name = name.rsplit(".", 1)[0]
        counts[mod_name] = counts.get(mod_name, 0) + p.numel()
    modules = dict(model.named_modules())
    return [(f"{m} {_describe(modules[m])}", n) for m, n in counts.items()]


def cnn_total(n_leads):
    """sum(p.numel()) over the trainable parameters of a freshly built SmallCNN(n_leads)."""
    return sum(p.numel() for p in SmallCNN(n_leads).parameters() if p.requires_grad)


def _describe(module):
    """A short name of a torch module with its shape arguments."""
    t = type(module).__name__
    if t == "Conv1d":
        return f"Conv1d(in={module.in_channels}, out={module.out_channels}, kernel={module.kernel_size[0]})"
    if t == "BatchNorm1d":
        return f"BatchNorm1d({module.num_features})"
    if t == "Linear":
        return f"Linear(in={module.in_features}, out={module.out_features})"
    return t


@contextmanager
def record_bttr_blocks():
    """Record every deflation of a BTTR fit made inside the block, leaving bttrlib unchanged.

    bttrlib.bttr.BlockTermTensor.deflate is called once per block for X (transpose True) and
    once for y (transpose False), with the block's factor matrices. The wrapper appends
    (is_x, [factor matrices], model entry appended by that call) to the list it yields and
    calls the original method; the original is restored on exit."""
    calls = []
    orig = bttr_mod.BlockTermTensor.deflate

    def wrapped(self, score_vector_t, components, deflate=True, core_tensor_G=None):
        out = orig(self, score_vector_t, components, deflate, core_tensor_G)
        calls.append((bool(self.transpose), [np.array(c) for c in components], np.array(self.models[-1])))
        return out

    bttr_mod.BlockTermTensor.deflate = wrapped
    try:
        yield calls
    finally:
        bttr_mod.BlockTermTensor.deflate = orig


def bttr_block_dim(r):
    """Dimension of the 65 x 12 matrices of rank r: r*(65 + 12 - r)."""
    return r * (N_TIME + N_LEAD - r)


def bttr_block_stored_values(r_time, r_lead, n_time=N_TIME, n_lead=N_LEAD):
    """Values a fit stores for one BTTR block: the two loading matrices, the core and b_k."""
    return n_time * r_time + n_lead * r_lead + r_time * r_lead + 1


def bttr_block_rows(calls):
    """Rows of the BTTR blocks from the deflations recorded by record_bttr_blocks.

    Returns [(layer, stored values, {"block_dim", "stored_values", "ranks"})] and the recorded
    X factors per block. Raises when the X and y deflations do not pair up, when a block's
    loadings do not have 65 and 12 rows, when the stored values differ from the formula, and
    when R_time differs from R_lead (block_dim needs the block's matrix rank)."""
    xs = [c for c in calls if c[0]]
    ys = [c for c in calls if not c[0]]
    if len(xs) != len(ys):
        raise RuntimeError(f"BTTR fit recorded {len(xs)} X deflations and {len(ys)} y deflations")
    rows = []
    for k, ((_, (p_time, p_lead), _), (_, _, ymodel)) in enumerate(zip(xs, ys), start=1):
        if p_time.shape[0] != N_TIME or p_lead.shape[0] != N_LEAD:
            raise RuntimeError(f"BTTR block {k} loadings {p_time.shape}, {p_lead.shape}; expected {N_TIME} and {N_LEAD} rows")
        r_time, r_lead = p_time.shape[1], p_lead.shape[1]
        if r_time != r_lead:
            raise RuntimeError(f"BTTR block {k} has R_time {r_time} and R_lead {r_lead}; block_dim R*(77 - R) "
                               "is the dimension of rank-R matrices and holds only for equal ranks")
        stored = int(p_time.size + p_lead.size + r_time * r_lead + ymodel.size)
        if stored != bttr_block_stored_values(r_time, r_lead):
            raise RuntimeError(f"BTTR block {k}: {stored} stored values, formula gives {bttr_block_stored_values(r_time, r_lead)}")
        rows.append((f"block {k} (time loadings {N_TIME} x {r_time}, lead loadings {N_LEAD} x {r_lead}, "
                     f"core 1 x {r_time} x {r_lead}, b_k)", stored,
                     {"block_dim": bttr_block_dim(r_time), "stored_values": stored, "ranks": (r_time, r_lead)}))
    return rows, [c[1] for c in xs]


def bttr_map_dim(ranks):
    """Dimension of the 65 x 12 matrices of rank at most r = min(12, sum of the block ranks):
    r*(77 - r), the maps sum_k b_k W_k with rank W_k <= R_k can express."""
    r = min(min(N_TIME, N_LEAD), int(sum(ranks)))
    return bttr_block_dim(r)


def bttr_fit_counts(T_tr, y_tr, nfactor=K):
    """Fit BTTRClassifier(nfactor) on the rows given and count its fitted values per block.

    Returns (rows of bttr_block_rows, fitted classifier, recorded X factors per block,
    map_dim). map_dim is bttr_map_dim of the fitted block ranks."""
    with record_bttr_blocks() as calls:
        clf = BTTRClassifier(nfactor=nfactor).fit(T_tr, y_tr)
    rows, factors = bttr_block_rows(calls)
    w = np.asarray(clf._m.E.model() @ clf._m.F.model())
    if w.size != N_TIME * N_LEAD:
        raise RuntimeError(f"BTTR prediction map has {w.size} values, expected {N_TIME * N_LEAD}")
    return rows, clf, factors, bttr_map_dim([x["ranks"][0] for _, _, x in rows])


def cp_fit_counts(T_tr, y_tr):
    """Fit the CP surrogate and its logistic layer as experiments.final_eval.oof does; count
    the CP time and lead factors and the logistic weights and intercept.

    Returns (rows, map_dim), map_dim = bttr_map_dim([R]) with R the CP rank of the fitted
    factors: the score's map of the 780 inputs is a sum of R rank-one 65 x 12 matrices."""
    _, B, C = bl._fit_cp(T_tr, CP_RANK, SEED)
    Xtr, _ = bl.cp_train_test_features(T_tr, T_tr[:1], rank=CP_RANK, seed=SEED)
    sc = StandardScaler().fit(np.nan_to_num(Xtr))
    lr = LogisticRegression(max_iter=1000, random_state=SEED).fit(sc.transform(np.nan_to_num(Xtr)), y_tr)
    rows = [(f"CP time factor ({B.shape[0]} x {B.shape[1]})", int(B.size)),
            (f"CP lead factor ({C.shape[0]} x {C.shape[1]})", int(C.size)),
            (f"logistic weights ({lr.coef_.shape[1]})", int(lr.coef_.size)),
            ("logistic intercept", int(lr.intercept_.size))]
    return rows, bttr_map_dim([B.shape[1]])


def linear_fit_counts(T_tr, y_tr, g_tr):
    """Fit the ridge logistic baseline (core.baselines.linear_fit) and count its coefficients
    and intercept. Returns (rows, map_dim), map_dim the number of coefficients (780)."""
    fit = bl.linear_fit(T_tr, y_tr, g_tr)
    rows = [(f"logistic weights ({fit.model.coef_.shape[1]})", int(fit.model.coef_.size)),
            ("logistic intercept", int(fit.model.intercept_.size))]
    return rows, int(fit.model.coef_.size)


def count_rows(y, g, T):
    """The rows of model_params.csv for one draw (tensor T of shape (N, time, leads))."""
    n_leads = np.transpose(T, (0, 2, 1)).shape[1]      # the CNN input (N, leads, time), as final_eval builds it
    cnn_layers = cnn_layer_counts(n_leads)
    out = []
    for f, (tr, _) in enumerate(outer_folds(y, g)):
        tri = cnn_fit_rows(tr, y, g)
        n_pat, n_rec = len(np.unique(g[tr])), len(tr)
        bttr_rows, _, _, bttr_map = bttr_fit_counts(T[tr], y[tr])
        cp_rows, cp_map = cp_fit_counts(T[tr], y[tr])
        lin_rows, lin_map = linear_fit_counts(T[tr], y[tr], g[tr])
        plain = lambda rows: [(l, n, None) for l, n in rows]
        per_model = {   # model: (rows, fit patients, fit records, map_dim)
            "cnn": (plain(cnn_layers), len(np.unique(g[tri])), len(tri), None),
            "bttr": (bttr_rows, n_pat, n_rec, bttr_map),
            "cp": (plain(cp_rows), n_pat, n_rec, cp_map),
            "linear": (plain(lin_rows), n_pat, n_rec, lin_map),
        }
        for model, (layers, fit_pat, fit_rec, map_dim) in per_model.items():
            total = int(sum(n for _, n, _ in layers))
            for layer, n, extra in layers:
                out.append({"model": model, "fold": f, "layer": layer, "parameters": int(n), "total": total,
                            "train_patients": n_pat, "train_records": n_rec,
                            "fit_patients": fit_pat, "fit_records": fit_rec,
                            "params_per_train_patient": round(total / n_pat, 3) if model in TRAINABLE else None,
                            "params_per_fit_patient": round(total / fit_pat, 3) if model in TRAINABLE else None,
                            "count_kind": COUNT_KIND[model],
                            "map_dim": map_dim,
                            "map_dim_per_train_patient": round(map_dim / n_pat, 3) if map_dim is not None else None,
                            "block_dim": extra["block_dim"] if extra else None,
                            "stored_values": extra["stored_values"] if extra else None,
                            "ensemble_members": N_ENS if model == "cnn" else None,
                            "ensemble_total": N_ENS * total if model == "cnn" else None})
        print(f"  fold {f}: {n_pat} training patients, {n_rec} training records; "
              + ", ".join(f"{m} {COUNT_KIND[m]} {sum(n for _, n, _ in v[0])} (map_dim {v[3]})" for m, v in per_model.items())
              + "; bttr block_dim " + " ".join(str(x["block_dim"]) for _, _, x in bttr_rows), flush=True)
    df = pd.DataFrame(out, columns=COLUMNS)
    # integer columns that are empty for some models: nullable integers, written without ".0"
    for c in INT_COLUMNS:
        df[c] = df[c].astype("Int64")
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(config.RESULTS_DIR / "model_params.csv"),
                    help="the CSV to write (default results/model_params.csv)")
    out = Path(ap.parse_args(argv).out)
    _, y, g, T = seed0_afib_draw()
    print(f"seed-0 AFIB draw: {len(y)} records, {len(np.unique(g))} patients, {int(y.sum())} positives, tensor {T.shape}")
    df = count_rows(y, g, T)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    tot = df.drop_duplicates(["model", "fold"])[["count_kind", "model", "fold", "total", "map_dim", "ensemble_total", "train_patients", "fit_patients",
                                                   "params_per_train_patient", "params_per_fit_patient",
                                                   "map_dim_per_train_patient"]]
    for kind, grp in tot.groupby("count_kind", sort=False):
        print(f"\ntotal counted as {kind} values (totals of different count_kind are not compared):")
        print(grp.drop(columns="count_kind").to_string(index=False))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
