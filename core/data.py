"""PTB-XL loading and the detection-context cohort.

* Detection (SR vs AF): balanced subset, PATIENT-GROUPED so the same patient never
  appears in train and test (the thesis sampled per-record).
* The AF-in-SR identification cohorts are built by experiments/harden_afsr.py
  (load_db, _afsr_frames, match_controls, _build_recs), which reads the signals
  through _read_signal here.

Each sample is a `Recording`: raw (T x 12) signal, label, patient id, record id.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass

import numpy as np
import pandas as pd

from core import config


@dataclass
class Recording:
    signal: np.ndarray      # (n_samples, 12)
    fs: int
    label: int              # 0 / 1
    label_name: str
    patient_id: str
    record_id: str


def _rhythm_of(scp_codes: dict) -> str | None:
    codes = {k for k, v in scp_codes.items() if v >= config.MIN_SCP_LIKELIHOOD}
    if codes & config.AF_CODES:
        return "AF"
    if codes & config.SR_CODES:
        return "SR"
    return None


def _load_db() -> pd.DataFrame:
    db = pd.read_csv(config.PTBXL_DIR / "ptbxl_database.csv", index_col="ecg_id")
    db.scp_codes = db.scp_codes.apply(ast.literal_eval)
    db["rhythm"] = db.scp_codes.apply(_rhythm_of)
    db["recording_date"] = pd.to_datetime(db["recording_date"], errors="coerce")
    return db


def _read_signal(row, lowres: bool):
    import wfdb
    fname = row.filename_lr if lowres else row.filename_hr
    sig, meta = wfdb.rdsamp(str(config.PTBXL_DIR / fname))
    return sig.astype(np.float32), int(meta["fs"])


def load_detection(per_class: int | None = None, lowres: bool = False,
                   seed: int = 0) -> list[Recording]:
    per_class = per_class or config.DETECT_PER_CLASS
    db = _load_db()
    rng = np.random.default_rng(seed)

    sr = db[db.rhythm == "SR"]
    af = db[db.rhythm == "AF"]
    sr = sr[~sr.patient_id.isin(af.patient_id.unique())]            # SR patients w/o any AF
    sr = sr.groupby("patient_id", group_keys=False).sample(1, random_state=seed)
    af = af.groupby("patient_id", group_keys=False).sample(1, random_state=seed)

    n = min(per_class, len(sr), len(af))
    sr, af = sr.sample(n, random_state=seed), af.sample(n, random_state=seed)

    recs: list[Recording] = []
    for name, sub in (("SR", sr), ("AF", af)):
        for ecg_id, row in sub.iterrows():
            sig, fs = _read_signal(row, lowres)
            recs.append(Recording(sig, fs, 0 if name == "SR" else 1, name,
                                   str(row.patient_id), str(ecg_id)))
    rng.shuffle(recs)
    return recs

