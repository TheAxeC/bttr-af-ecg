"""Per-block contributions of BTTR's seed-0 whole-cohort fit of each cohort (the maps of Fig. 2).

BTTR's decision score of a record is the sum of one term per block, <X_n, map_k> * b_k
(experiments.interpret.block_terms). For each block k of the fit written by interpret_afsr.py:

  b, abs_b              the block coefficient and its absolute value
  score_var_share       Var(term_k) / Var(score) over the training records (the records of the
                        seed-0 draw the fit was made on; population variance, ddof 0)
  score_cov_share       sum over the other blocks j of Cov(term_k, term_j) / Var(score); the two
                        shares of every block together sum to 1, since Var(score) is the sum of the
                        block variances plus twice the sum of the block covariances
  map_energy            sum of the squared weights of the block's time-by-lead map
  map_abs_sum           sum of the absolute weights of the map (its total |weight|)
  hf_share_above_10hz   share of the map's spectral energy along time above 10 Hz: for each lead the
                        mean over time is removed, a Hann window applied (so the jump between the
                        map's two ends does not leak power into high frequencies), the real FFT
                        taken along the 65 samples at 100 Hz, and the power above 10 Hz summed over
                        the leads is divided by the power at every frequency summed over the leads

How much of the score the fast-varying parts of a map carry. A map w_k is split twice into two parts
that sum to it, and each part gives a term <X_n, part> * b_k; the variance of the block's term is the
variance of the first part's term plus that of the second plus twice their covariance, so for each split
the three shares below (each over Var(score)) sum to score_var_share:
  score_var_share_lowpass, score_var_share_highpass, score_cross_share_low_high
                        time axis at 10 Hz: the real FFT of each lead along time (65 samples at 100 Hz,
                        no window, so the two parts sum exactly to the map) with the bins above 10 Hz
                        set to zero gives the low-pass part (the mean included), the rest is the
                        high-pass part; hf_share_above_10hz above is the windowed energy share of the
                        same cut
  lead_alternation      share of the map's energy in its differences between adjacent leads, in the
                        standard order I, II, III, aVR, aVL, aVF, V1 to V6:
                        sum (w[t,l+1] - w[t,l])^2 / (2 sum (w[t,l]^2 + w[t,l+1]^2)) over t and l = 0..10;
                        0 for a map constant across leads, 1 for one whose sign alternates lead to lead
                        with equal magnitude, about 0.5 for independent leads
  score_var_share_lead_smooth, score_var_share_lead_alt, score_cross_share_lead_smooth_alt
                        across-lead split: the smooth part is the map filtered along the leads with the
                        weights (1/4, 1/2, 1/4), edges reflected; the alternating part is the rest
  lead_alternation_avr_inverted
                        lead_alternation of the map with the sign of the aVR column inverted (-aVR),
                        the lead order kept as I, II, III, aVR, aVL, aVF, V1 to V6, so the dependence of
                        the measure on aVR's sign convention is in the file

A part's own-variance share (score_var_share_highpass, score_var_share_lead_alt) is not the share of
the score that part carries when its cross term with the other part is large: the cross term belongs to
neither part alone. The columns below answer that question directly, by removing a part from every
block and scoring what is left. They are per cohort, repeated on each block row of the cohort:
  reduced_score_var_share_no_lead_alt
                        Var(score without the lead-alternating part of every block) / Var(score), the
                        reduced score being sum_k <X_n, smooth part of w_k> b_k
  reduced_score_corr_no_lead_alt
                        Pearson r of the reduced score with the full score over the training records
  auroc_full_insample, auroc_reduced_no_lead_alt_insample
                        AUROC of the full and of the reduced score on the training records of the seed-0
                        fit (in-sample: the same records the fit was made on, so neither is an estimate
                        of performance on new records; only their difference is read)
  n_records, source, command

The training tensor is rebuilt from PTB-XL (the seed-0 draw of the cohort, as interpret_afsr.py builds
it). When the npz holds block_terms (written by interpret.export), the terms recomputed on that tensor are
checked equal to them; an npz without them is a fit of an earlier export, and BTTR is then refit as
interpret_afsr.py fits it, the refit's maps and coefficients checked equal to the npz's.

Usage: python -m experiments.block_contributions [--out FILE]   (default results/block_contributions.csv)
"""
from __future__ import annotations

import argparse
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

from core import config
from experiments.interpret import block_terms

FS = 100.0            # the median beat's rate (Hz)
HF_CUTOFF = 10.0      # Hz
K_BLOCKS = 8
COMMAND = "python -m experiments.block_contributions"
COHORTS = [
    ("primary (AFIB-only)",   "interpret_afsr_afibonly_blocks.npz", False),
    ("secondary (AFIB+AFLT)", "interpret_afsr_blocks.npz",          True),
]


def hf_share(m, fs=FS, cutoff=HF_CUTOFF):
    """Share of the spectral energy along time (axis 0 of a (T, L) map) above `cutoff` Hz, after
    removing each lead's mean over time and applying a Hann window along time; nan for a map
    constant along time."""
    m = np.asarray(m, dtype=np.float64)
    m = (m - m.mean(axis=0, keepdims=True)) * np.hanning(m.shape[0])[:, None]
    p = np.abs(np.fft.rfft(m, axis=0)) ** 2
    f = np.fft.rfftfreq(m.shape[0], d=1.0 / fs)
    total = p.sum()
    return float(p[f > cutoff].sum() / total) if total > 0 else float("nan")


def split_time(m, fs=FS, cutoff=HF_CUTOFF):
    """(low, high) parts of a (T, L) map along time, low + high == m: the unwindowed real FFT of each
    lead with the bins above `cutoff` Hz zeroed gives low (the mean included); high is the rest."""
    m = np.asarray(m, dtype=np.float64)
    F = np.fft.rfft(m, axis=0)
    f = np.fft.rfftfreq(m.shape[0], d=1.0 / fs)
    F[f > cutoff] = 0
    low = np.fft.irfft(F, n=m.shape[0], axis=0)
    return low, m - low


def split_leads(m):
    """(smooth, alternating) parts of a (T, L) map across the leads, smooth + alternating == m: smooth is
    the map filtered along the lead axis with the weights (1/4, 1/2, 1/4), edges reflected."""
    m = np.asarray(m, dtype=np.float64)
    p = np.pad(m, ((0, 0), (1, 1)), mode="reflect")
    smooth = 0.25 * p[:, :-2] + 0.5 * p[:, 1:-1] + 0.25 * p[:, 2:]
    return smooth, m - smooth


AVR = config.LEAD_NAMES.index("aVR")


def lead_alternation(m, invert_avr=False):
    """Share of a (T, L) map's energy in its adjacent-lead differences:
    sum (w[t,l+1] - w[t,l])^2 / (2 sum (w[t,l]^2 + w[t,l+1]^2)); nan for an all-zero map.
    invert_avr=True computes it on the map with the aVR column sign-inverted."""
    m = np.array(m, dtype=np.float64)
    if invert_avr:
        m[:, AVR] = -m[:, AVR]
    num = np.sum((m[:, 1:] - m[:, :-1]) ** 2)
    den = 2 * np.sum(m[:, 1:] ** 2 + m[:, :-1] ** 2)
    return float(num / den) if den > 0 else float("nan")


def removal_summary(X, maps, b, removed):
    """(variance share, Pearson r, reduced score) of the score with the parts `removed` (K, T, L) taken out
    of every block's map: reduced_n = sum_k <X_n, maps[k] - removed[k]> b_k, the share is
    Var(reduced) / Var(score) and r its correlation with the full score."""
    X = np.asarray(X, dtype=np.float64)
    full = block_terms(X, maps, b).sum(axis=1)
    reduced = block_terms(X, np.asarray(maps) - np.asarray(removed), b).sum(axis=1)
    sd = np.std(reduced)
    r = float(np.corrcoef(full, reduced)[0, 1]) if sd > 0 else float("nan")
    return float(np.var(reduced) / np.var(full)), r, reduced


def split_shares(X, part_a, part_b, bk, var_score):
    """(Var(term_a), Var(term_b), 2 Cov(term_a, term_b)) over var_score, term_x = <X_n, part_x> * bk."""
    ta = np.einsum("ntl,tl->n", X, part_a) * bk
    tb = np.einsum("ntl,tl->n", X, part_b) * bk
    c = np.cov(np.vstack([ta, tb]), ddof=0)
    return float(c[0, 0] / var_score), float(c[1, 1] / var_score), float(2 * c[0, 1] / var_score)


def variance_shares(terms):
    """(var_share, cov_share, var_score) of an (N, K) matrix of block terms whose rows sum to the score:
    var_share[k] = Var(term_k) / Var(score); cov_share[k] = sum_{j != k} Cov(term_k, term_j) / Var(score)."""
    terms = np.asarray(terms, dtype=np.float64)
    C = np.cov(terms, rowvar=False, ddof=0).reshape(terms.shape[1], terms.shape[1])
    var_score = float(np.var(terms.sum(axis=1)))
    var = np.diag(C)
    cov = C.sum(axis=1) - var
    return var / var_score, cov / var_score, var_score


def block_table(maps, b, X):
    """One dict per block k of a fit on the training tensor X: b, abs_b, score_var_share,
    score_cov_share, map_energy, map_abs_sum, hf_share_above_10hz, the time-axis split shares,
    lead_alternation and the across-lead split shares."""
    X = np.asarray(X, dtype=np.float64)
    vs, cs, var_score = variance_shares(block_terms(X, maps, b))
    rows = []
    for k in range(len(b)):
        lo, hi = split_time(maps[k])
        sm, alt = split_leads(maps[k])
        v_lo, v_hi, c_t = split_shares(X, lo, hi, b[k], var_score)
        v_sm, v_alt, c_l = split_shares(X, sm, alt, b[k], var_score)
        rows.append({"block": k, "b": float(b[k]), "abs_b": float(abs(b[k])),
                     "score_var_share": float(vs[k]), "score_cov_share": float(cs[k]),
                     "map_energy": float(np.sum(maps[k] ** 2)), "map_abs_sum": float(np.sum(np.abs(maps[k]))),
                     "hf_share_above_10hz": hf_share(maps[k]),
                     "score_var_share_lowpass": v_lo, "score_var_share_highpass": v_hi, "score_cross_share_low_high": c_t,
                     "lead_alternation": lead_alternation(maps[k]),
                     "lead_alternation_avr_inverted": lead_alternation(maps[k], invert_avr=True),
                     "score_var_share_lead_smooth": v_sm, "score_var_share_lead_alt": v_alt,
                     "score_cross_share_lead_smooth_alt": c_l})
    return rows


def seed0_tensor(include_flutter):
    """The training tensor (N, T, L) and labels of the seed-0 draw of a cohort, as interpret_afsr.py builds them."""
    from core import preprocess as pp
    from experiments.harden_afsr import _afsr_frames, _build_recs, load_db
    config.TENSORISATION = "median_beat"
    pos, healthy = _afsr_frames(load_db(), include_flutter)
    recs = _build_recs(pos, healthy, seed=0)
    return pp.build_tensor(recs), np.array([r.label for r in recs])


def check_fit(X, y, z, fname):
    """Check that the npz's fit belongs to the training tensor X: its block_terms (when present) equal the
    terms recomputed on X, else a refit of BTTR on (X, y) equals its maps and coefficients. Returns the source."""
    terms = block_terms(X, z["maps"], z["b"])
    if "block_terms" in z.files:
        gap = float(np.max(np.abs(terms - z["block_terms"])))
        if gap > 1e-8:
            raise RuntimeError(f"{fname}: block_terms differ from the terms on the rebuilt seed-0 tensor (max gap {gap:.3g}); "
                               "rerun python -m experiments.interpret_afsr")
        if "train_score" in z.files:
            gap = float(np.max(np.abs(terms.sum(axis=1) - z["train_score"])))
            if gap > 1e-8:
                raise RuntimeError(f"{fname}: block terms do not sum to train_score (max gap {gap:.3g})")
        return f"{fname} maps, b and block_terms; seed-0 tensor rebuilt"
    from core.bttr_model import BTTRClassifier
    clf = BTTRClassifier(nfactor=K_BLOCKS).fit(X, y)
    maps, b = clf.block_maps()
    if maps.shape != z["maps"].shape or not (np.allclose(maps, z["maps"], rtol=0, atol=1e-10) and np.allclose(b, z["b"], rtol=0, atol=1e-10)):
        raise RuntimeError("the refit of the seed-0 draw differs from the npz's fit; rerun "
                           "python -m experiments.interpret_afsr before this step")
    gap = float(np.max(np.abs(terms.sum(axis=1) - clf.decision_function(X))))
    if gap > 1e-8:
        raise RuntimeError(f"the block terms do not sum to the decision score (max gap {gap:.3g})")
    return f"{fname} maps and b; seed-0 draw rebuilt and refit"


def cohort_summary(X, y, maps, b):
    """The per-cohort columns: the score without the lead-alternating part of every block, against the full score."""
    from sklearn.metrics import roc_auc_score
    alt = np.stack([split_leads(maps[k])[1] for k in range(len(b))])
    share, r, reduced = removal_summary(X, maps, b, alt)
    full = block_terms(X, maps, b).sum(axis=1)
    return {"reduced_score_var_share_no_lead_alt": share, "reduced_score_corr_no_lead_alt": r,
            "auroc_full_insample": float(roc_auc_score(y, full)),
            "auroc_reduced_no_lead_alt_insample": float(roc_auc_score(y, reduced))}


def cohort_rows(label, fname, include_flutter):
    z = np.load(config.RESULTS_DIR / fname)
    X, y = seed0_tensor(include_flutter)
    source = check_fit(X, y, z, fname)
    rows = block_table(z["maps"], z["b"], X)
    summary = cohort_summary(X, y, z["maps"], z["b"])
    for r in rows:
        r.update({"cohort": label, **summary, "n_records": int(X.shape[0]), "source": source, "command": COMMAND})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description="Per-block contributions of the seed-0 BTTR fits.")
    ap.add_argument("--out", default=None, help="output CSV (default results/block_contributions.csv)")
    args = ap.parse_args(argv)
    rows = []
    for label, fname, include_flutter in COHORTS:
        rs = cohort_rows(label, fname, include_flutter)
        print(f"\n{label}  ({rs[0]['n_records']} records; {rs[0]['source']})")
        print("  block      b   |b|  var_share  cov_share  map_energy  map_abs_sum  hf>10Hz")
        for r in rs:
            print(f"  {r['block']:5d} {r['b']:+.3f} {r['abs_b']:.3f}  {r['score_var_share']:9.3f}  {r['score_cov_share']:+9.3f}"
                  f"  {r['map_energy']:10.4g}  {r['map_abs_sum']:11.4g}  {r['hf_share_above_10hz']:7.3f}")
        print(f"  sum of var_share + cov_share over the blocks = {sum(r['score_var_share'] + r['score_cov_share'] for r in rs):.6f}")
        print("  block  var: low<=10Hz  high>10Hz  2cov | lead_alt  var: lead-smooth  lead-alt  2cov")
        for r in rs:
            print(f"  {r['block']:5d}  {r['score_var_share_lowpass']:13.3f}  {r['score_var_share_highpass']:9.3f}  {r['score_cross_share_low_high']:+.3f} |"
                  f"  {r['lead_alternation']:7.3f}  {r['score_var_share_lead_smooth']:16.3f}  {r['score_var_share_lead_alt']:8.3f}  {r['score_cross_share_lead_smooth_alt']:+.3f}"
                  f"  (aVR inverted: lead_alt {r['lead_alternation_avr_inverted']:.3f})")
        r0 = rs[0]
        print(f"  without the lead-alternating part of every block: {r0['reduced_score_var_share_no_lead_alt']:.3f} of the score "
              f"variance left, r with the full score {r0['reduced_score_corr_no_lead_alt']:.3f}; in-sample AUROC "
              f"{r0['auroc_reduced_no_lead_alt_insample']:.3f} vs {r0['auroc_full_insample']:.3f} (training records of the fit)")
        rows += rs
    cols = ["cohort", "block", "b", "abs_b", "score_var_share", "score_cov_share", "map_energy", "map_abs_sum",
            "hf_share_above_10hz", "score_var_share_lowpass", "score_var_share_highpass", "score_cross_share_low_high",
            "lead_alternation", "score_var_share_lead_smooth", "score_var_share_lead_alt", "score_cross_share_lead_smooth_alt",
            "lead_alternation_avr_inverted", "reduced_score_var_share_no_lead_alt", "reduced_score_corr_no_lead_alt",
            "auroc_full_insample", "auroc_reduced_no_lead_alt_insample", "n_records", "source", "command"]
    out = args.out or (config.RESULTS_DIR / "block_contributions.csv")
    pd.DataFrame(rows)[cols].to_csv(out, index=False)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
