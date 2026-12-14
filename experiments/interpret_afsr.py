"""The AF-in-SR block maps: BTTR (K = 8) fit on every record of the seed-0 draw of each cohort, on the
R-peak-aligned median beat (median_beat, 12 leads).

Produces BOTH cohorts so the reproduce flow is complete:
  - AFIB-only (primary)  -> interpret_afsr_afibonly_blocks.{npz,png}  (the manuscript figure; weight_fractions primary)
  - AFIB+AFLT (secondary) -> interpret_afsr_blocks.{npz,png}          (weight_fractions secondary)

Each npz holds maps (K, T, L), b (K,), t (s), leads, block_terms (N, K: each training record's term of
each block in the decision score, read by experiments.block_contributions) and train_score (N,). The PNG
is interpret.render_block_maps: each block's signed contribution map b_k W_k (positive toward AF) on one
shared symmetric colour scale with its colorbar, the panels ordered by the block's share of the training
score variance, the QRS, ST and T window starts of experiments.weight_fractions, the R-peak, and each
panel titled with its block number, |b| and that share.
"""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")
import numpy as np

from core import config
from experiments import interpret as interp
from experiments.harden_afsr import _afsr_frames, _build_recs, load_db


def main():
    config.TENSORISATION = "median_beat"
    config.BTTR_NFACTOR = 8
    db = load_db()
    for include_flutter, prefix in ((False, "interpret_afsr_afibonly"), (True, "interpret_afsr")):
        pos, healthy = _afsr_frames(db, include_flutter)
        recs = _build_recs(pos, healthy, seed=0)
        y = np.array([r.label for r in recs])
        cohort = "AFIB+AFLT (secondary)" if include_flutter else "AFIB-only (primary)"
        print(f"[interpret afsr] cohort={cohort} pos={int(y.sum())} neg={int((y == 0).sum())} "
              f"tensorisation={config.TENSORISATION} K={config.BTTR_NFACTOR}")
        maps, b = interp.export(recs, y, out_prefix=prefix)
        print(f"  block coefficients b = {np.round(b, 3)}")


if __name__ == "__main__":
    main()
