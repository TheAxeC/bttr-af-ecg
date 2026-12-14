"""Tests of experiments/cnn_params.py, the parameter counts of results/model_params.csv.

Run from code/:  python3 -m pytest -q tests/test_cnn_params.py

The driver runs once on the seed-0 AFIB draw (reads PTB-XL, fits BTTR, the CP surrogate and
the ridge logistic baseline in each outer fold) and writes to a temporary file; the project's
results/ is not written. Cases:
  - the per-layer counts of SmallCNN sum to the total, and the total equals sum(p.numel())
    over the trainable parameters of a freshly built SmallCNN(12), the model cnn_oof builds
    for the (N, 12, 65) median-beat input;
  - the ridge count is 781 (780 coefficients and one intercept) in every fold;
  - the training patients and records of each fold equal those of
    StratifiedGroupKFold(5, shuffle=True, random_state=0) on the seed-0 AFIB draw, recomputed
    here from the cohort;
  - the CP surrogate count is 65 x 8 + 12 x 8 + 8 + 1 = 625;
  - the CNN's fit rows are the inner training part of the outer training rows, grouped by
    patient, as cnn_oof carves it;
  - the BTTR factors recorded during a fit are those of the fitted model: one recorded block
    per column of the model's weight matrix, and each column lies in the span of the
    Kronecker product of the block's lead and time loadings; bttrlib is left unchanged after
    the recording;
  - BTTR's parameters are its stored values: total is the sum of its blocks' stored_values,
    each 65*R + 12*R + R*R + 1, and its map_dim is r*(77 - r) with r = min(12, sum of its
    block ranks), computed here from the ranks in each block row; the ridge's map_dim is 780
    and the CP surrogate's is bttr_map_dim([8]) = 552 on every fold, the CNN's empty;
  - every row has a count_kind of trainable, coefficients or stored, one value per model
    (cnn trainable, linear coefficients, bttr and cp stored);
  - bttr_map_dim on constructed rank lists: [12] gives 780, [3, 4] gives 7 x 70 = 490,
    [2, 2, 2, 2, 2, 2] gives 780;
  - params_per_train_patient and params_per_fit_patient are filled for the CNN and the ridge
    only and empty for BTTR and CP; map_dim_per_train_patient is map_dim over the training
    patients for BTTR, the ridge and CP and empty for the CNN;
  - block_dim of a block of rank R is R*(77 - R), 780 at R = 12;
  - a recorded block with R_time different from R_lead raises (a synthetic recording);
  - the CNN rows carry ensemble_members 3 and ensemble_total 3 x 13281, and
    params_per_fit_patient is the total over the inner training patients.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.model_selection import StratifiedGroupKFold

import bttrlib.bttr as bttr_mod
from experiments import cnn_params as cp
from experiments.attia_cnn import SmallCNN


@pytest.fixture(scope="module")
def draw():
    _, y, g, T = cp.seed0_afib_draw()
    return y, g, T


@pytest.fixture(scope="module")
def table(draw, tmp_path_factory):
    out = tmp_path_factory.mktemp("cnn_params") / "model_params.csv"
    cp.main(["--out", str(out)])
    return pd.read_csv(out)


def test_cnn_layers_sum_to_total_and_total_is_numel(draw, table):
    _, _, T = draw
    X = np.transpose(T, (0, 2, 1)).astype(np.float32)
    assert X.shape[1:] == (12, 65)
    fresh = SmallCNN(X.shape[1])
    numel = sum(p.numel() for p in fresh.parameters() if p.requires_grad)
    layers = cp.cnn_layer_counts(X.shape[1])
    assert sum(n for _, n in layers) == numel == cp.cnn_total(12)
    # the model built this way takes the median-beat input
    with torch.no_grad():
        assert fresh.eval()(torch.tensor(X[:2])).shape == (2,)
    cnn = table[table.model == "cnn"]
    for f, grp in cnn.groupby("fold"):
        assert grp.parameters.sum() == numel
        assert set(grp.total) == {numel}
        assert list(grp.parameters) == [n for _, n in layers]


def test_ridge_count_is_781(table):
    lin = table[table.model == "linear"]
    assert sorted(lin.fold.unique()) == [0, 1, 2, 3, 4]
    for _, grp in lin.groupby("fold"):
        assert grp.parameters.sum() == 781
        assert set(grp.total) == {781}
        assert sorted(grp.parameters) == [1, 780]


def test_train_patients_match_outer_folds(draw, table):
    y, g, _ = draw
    sk = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    for f, (tr, te) in enumerate(sk.split(np.zeros(len(y)), y, g)):
        rows = table[table.fold == f]
        assert set(rows.train_patients) == {len(np.unique(g[tr]))}
        assert set(rows.train_records) == {len(tr)}
        assert not set(g[tr]) & set(g[te])
        n_pat = len(np.unique(g[tr]))
        for model, grp in rows.groupby("model"):
            if model in ("cnn", "linear"):
                assert np.allclose(grp.params_per_train_patient, round(grp.total.iloc[0] / n_pat, 3))
            else:
                assert grp.params_per_train_patient.isna().all() and grp.params_per_fit_patient.isna().all()
            if model == "cnn":
                assert grp.map_dim_per_train_patient.isna().all()
            else:
                assert np.allclose(grp.map_dim_per_train_patient.astype(float), round(grp.map_dim.iloc[0] / n_pat, 3))


def test_cp_count_is_625(table):
    cpr = table[table.model == "cp"]
    for _, grp in cpr.groupby("fold"):
        assert sorted(grp.parameters) == [1, 8, 96, 520]
        assert set(grp.total) == {625}


def test_cnn_fit_rows_are_inner_training_part(draw, table):
    y, g, _ = draw
    for f, (tr, _) in enumerate(cp.outer_folds(y, g)):
        tri = cp.cnn_fit_rows(tr, y, g)
        inner = StratifiedGroupKFold(4, shuffle=True, random_state=0)
        itr, iva = next(inner.split(np.zeros(len(tr)), y[tr], g[tr]))
        assert np.array_equal(tri, tr[itr])
        assert not set(g[tr[itr]]) & set(g[tr[iva]])
        rows = table[(table.fold == f) & (table.model == "cnn")]
        assert set(rows.fit_patients) == {len(np.unique(g[tri]))}
        assert set(rows.fit_records) == {len(tri)}
        other = table[(table.fold == f) & (table.model != "cnn")]
        assert set(other.fit_records) == {len(tr)}


def test_bttr_recorded_factors_are_the_fitted_model(draw):
    y, g, T = draw
    tr, _ = cp.outer_folds(y, g)[0]
    orig = bttr_mod.BlockTermTensor.deflate
    rows, clf, factors, map_dim = cp.bttr_fit_counts(T[tr], y[tr])
    assert bttr_mod.BlockTermTensor.deflate is orig
    W = np.asarray(clf._m.E.model(), dtype=float)          # (780, blocks)
    assert W.shape == (65 * 12, len(factors)) and 1 <= len(factors) <= cp.K
    for k, (p_time, p_lead) in enumerate(factors):
        assert p_time.shape[0] == 65 and p_lead.shape[0] == 12
        basis = np.kron(p_lead, p_time)                      # the column order of tenalg.kronecker(reverse=True)
        coef, *_ = np.linalg.lstsq(basis, W[:, k], rcond=None)
        resid = np.linalg.norm(basis @ coef - W[:, k]) / np.linalg.norm(W[:, k])
        assert resid < 1e-8, (k, resid)
    assert len(rows) == len(factors)
    assert map_dim == cp.bttr_map_dim([x["ranks"][0] for _, _, x in rows])
    for (_, n, extra), (p_time, p_lead) in zip(rows, factors):
        r = p_time.shape[1]
        assert extra["ranks"] == (r, p_lead.shape[1]) == (r, r)
        assert n == extra["stored_values"] == p_time.size + p_lead.size + r * r + 1
        assert extra["block_dim"] == r * (77 - r)


def test_bttr_total_is_stored_values_and_map_dims(table):
    import re
    b = table[table.model == "bttr"]
    assert sorted(b.fold.unique()) == [0, 1, 2, 3, 4]
    for _, grp in b.groupby("fold"):
        assert 1 <= len(grp) <= 8
        fold_ranks = []
        for _, r in grp.iterrows():
            m = re.search(r"time loadings 65 x (\d+), lead loadings 12 x (\d+), core 1 x (\d+) x (\d+)", r.layer)
            ranks = {int(m.group(i)) for i in range(1, 5)}
            assert len(ranks) == 1
            R = ranks.pop()
            fold_ranks.append(R)
            assert r.stored_values == r.parameters == 65 * R + 12 * R + R * R + 1
            assert r.block_dim == R * (77 - R)
        assert set(grp.total) == {grp.stored_values.sum()}
        rr = min(12, sum(fold_ranks))
        assert set(grp.map_dim) == {rr * (77 - rr)}
    assert set(table[table.model == "linear"].map_dim) == {780}
    assert set(table[table.model == "cp"].map_dim) == {cp.bttr_map_dim([8])} == {552}
    others = table[table.model != "bttr"]
    assert others[["block_dim", "stored_values"]].isna().all().all()
    assert table[table.model == "cnn"].map_dim.isna().all()


def test_bttr_map_dim_constructed_ranks():
    assert cp.bttr_map_dim([12]) == 780
    assert cp.bttr_map_dim([3, 4]) == 7 * 70 == 490
    assert cp.bttr_map_dim([2, 2, 2, 2, 2, 2]) == 780
    assert cp.bttr_map_dim([1]) == 76


def test_block_dim_formula():
    assert [cp.bttr_block_dim(r) for r in (1, 6, 12)] == [76, 426, 780]
    for r in range(1, 13):
        assert cp.bttr_block_dim(r) == r * (77 - r)
        # rank-r 65 x 12 matrices: r * (65 + 12 - r)
        assert cp.bttr_block_dim(r) == r * (65 + 12 - r)


def _synthetic_block(r_time, r_lead):
    x = (True, [np.zeros((65, r_time)), np.zeros((12, r_lead))], np.zeros((780, 1)))
    yk = (False, [np.zeros((1, 1))], np.zeros((1, 1)))
    return [x, yk]


def test_unequal_block_ranks_raise():
    rows, factors = cp.bttr_block_rows(_synthetic_block(5, 5))
    assert rows[0][1] == 65 * 5 + 12 * 5 + 25 + 1 and rows[0][2]["block_dim"] == 5 * 72
    with pytest.raises(RuntimeError, match="R_time 7 and R_lead 5"):
        cp.bttr_block_rows(_synthetic_block(5, 5) + _synthetic_block(7, 5))


def test_cnn_ensemble_and_fit_patient_ratio(draw, table):
    y, g, _ = draw
    cnn = table[table.model == "cnn"]
    assert set(cnn.ensemble_members) == {3}
    assert set(cnn.ensemble_total) == {3 * 13281}
    for f, (tr, _) in enumerate(cp.outer_folds(y, g)):
        n_fit = len(np.unique(g[cp.cnn_fit_rows(tr, y, g)]))
        rows = cnn[cnn.fold == f]
        assert np.allclose(rows.params_per_fit_patient, round(13281 / n_fit, 3))
        assert (rows.params_per_fit_patient > rows.params_per_train_patient).all()
    others = table[table.model != "cnn"]
    assert others[["ensemble_members", "ensemble_total"]].isna().all().all()
    lin = table[table.model == "linear"]
    assert (lin.params_per_fit_patient == lin.params_per_train_patient).all()


def test_count_kind_per_model(table):
    assert set(table.count_kind) <= {"trainable", "coefficients", "stored"}
    assert table.count_kind.notna().all()
    kinds = table.groupby("model").count_kind.unique()
    assert {m: list(v) for m, v in kinds.items()} == {
        "cnn": ["trainable"], "linear": ["coefficients"], "bttr": ["stored"], "cp": ["stored"]}


def test_cp_map_dim_per_train_patient(draw, table):
    y, g, _ = draw
    for f, (tr, _) in enumerate(cp.outer_folds(y, g)):
        rows = table[(table.model == "cp") & (table.fold == f)]
        assert set(rows.map_dim) == {552}
        assert np.allclose(rows.map_dim_per_train_patient.astype(float), round(552 / len(np.unique(g[tr])), 3))
