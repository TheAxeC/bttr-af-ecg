"""Signal preprocessing and tensorisation.

Denoising mirrors the thesis helpers.py (wavelet soft-threshold + baseline-drift +
notch + per-lead amplitude normalisation) so BTTR is fed comparable inputs. Two
tensorisations are offered (config.TENSORISATION):

  'window'      : the full denoised 10 s strip at config.LOWRES_FS (100 Hz) -> (1000, 12).
                  The thesis layout. The time mode is NOT aligned across recordings
                  (different beat phase), which is the structural weakness; kept for
                  the ablation.
  'median_beat' : R-peaks detected on the rhythm lead, the median beat per recording
                  -> (T_beat, 12). Every time index now means the same cardiac-cycle
                  phase across recordings, so BTTR's per-block temporal factor is a
                  clinically-readable beat template (better interpretability + signal).
"""
from __future__ import annotations

import numpy as np
import pywt
from scipy.signal import butter, decimate, filtfilt, find_peaks, iirnotch

from core import config


def _baseline(sig, fs, cutoff=0.5, order=2):
    b, a = butter(order, cutoff / (0.5 * fs), btype="high")
    return filtfilt(b, a, sig)


def _notch(sig, fs, freq=50.0, q=30.0):
    b, a = iirnotch(w0=freq, Q=q, fs=fs)
    return filtfilt(b, a, sig)


def _denoise_1d(sig, fs, notch=True):
    """High-pass baseline removal, the 50 Hz notch (skipped when notch is False), then
    wavelet soft-thresholding."""
    sig = _baseline(sig, fs)
    if notch:
        sig = _notch(sig, fs)
    coeffs = pywt.wavedec(sig, config.WAVELET, level=config.WAVELET_LEVEL)
    t = np.std(coeffs[-1]) * config.WAVELET_THRESHOLD
    coeffs = [c if i == 0 else pywt.threshold(c, t, mode="soft")
              for i, c in enumerate(coeffs)]
    return pywt.waverec(coeffs, config.WAVELET)[: len(sig)]


def clean(signal, fs, decimate_factor=None, normalize=True, notch=True):
    """(T, L) raw -> (T', L) denoised, drift-free, per-lead max-abs normalised.

    With decimate_factor None the factor comes from the record's rate, so that the
    output is at config.LOWRES_FS: 1 for a 100 Hz record, 5 for a 500 Hz record.
    decimate_factor=1 keeps the record's own rate. A factor that would bring the
    output below config.LOWRES_FS raises an error. notch=False leaves out the 50 Hz
    notch filter and changes nothing else."""
    if decimate_factor is None:
        if fs % config.LOWRES_FS:
            raise ValueError(f"clean: rate {fs} Hz is not a multiple of {config.LOWRES_FS} Hz")
        df = fs // config.LOWRES_FS
    else:
        df = decimate_factor
    if df > 1 and fs / df < config.LOWRES_FS:
        raise ValueError(f"clean: factor {df} brings {fs} Hz below {config.LOWRES_FS} Hz")
    out = []
    for l in range(signal.shape[1]):
        x = _denoise_1d(signal[:, l], fs, notch=notch)
        if df and df > 1:
            x = decimate(x, df, zero_phase=True)
        if normalize:
            m = np.max(np.abs(x - x.mean()))
            x = (x - x.mean()) / m if m > 0 else x * 0.0
        out.append(x)
    n = min(map(len, out))
    return np.stack([o[:n] for o in out], axis=1)


def detect_rpeaks(sig, fs):
    """R-peak indices via a light Pan-Tompkins-style detector on one lead."""
    x = np.asarray(sig, dtype=float)
    e = np.diff(x, prepend=x[0]) ** 2
    w = max(1, int(0.150 * fs))
    integ = np.convolve(e, np.ones(w) / w, mode="same")
    thr = integ.mean() + 0.5 * integ.std()
    peaks, _ = find_peaks(integ, height=thr, distance=int(0.25 * fs))
    return peaks


BEAT_WINDOW_MS = (250, 400)   # median-beat window: 250 ms before to 400 ms after the R-peak


def _median_beat(sig12, fs, win_ms=BEAT_WINDOW_MS):
    lead = config.LEAD_NAMES.index(config.RHYTHM_LEAD)
    a, b = int(win_ms[0] / 1000 * fs), int(win_ms[1] / 1000 * fs)
    peaks = detect_rpeaks(sig12[:, lead], fs)
    beats = [sig12[p - a:p + b] for p in peaks if p - a >= 0 and p + b <= len(sig12)]
    if not beats:
        return np.zeros((a + b, sig12.shape[1]), dtype=sig12.dtype)
    return np.median(np.stack(beats, 0), axis=0)


def _rr_pseudo_leads(full, fs, T):
    """Rhythm pseudo-leads aligned to the beat-time axis: RR tachogram (detrended,
    resampled to T), constant rr_cv, constant pNN50. Injecting these makes a pure
    BTTR tensor rhythm-aware (median beat alone discards RR irregularity)."""
    lead = config.LEAD_NAMES.index(config.RHYTHM_LEAD)
    peaks = detect_rpeaks(full[:, lead], fs)
    if len(peaks) >= 3:
        rr = np.diff(peaks) / fs
        drr = np.diff(rr)
        rrcv = rr.std() / (rr.mean() + 1e-9)
        pnn = float(np.mean(np.abs(drr) > 0.05))
        tacho = rr - rr.mean()
        tacho = np.interp(np.linspace(0, 1, T), np.linspace(0, 1, len(tacho)), tacho)
    else:
        rrcv = pnn = 0.0
        tacho = np.zeros(T)
    return np.column_stack([tacho, np.full(T, rrcv), np.full(T, pnn)])   # (T, 3)


RR_LEAD_NAMES = ["RRtacho", "RRcv", "pNN50"]


def _decimate_factor(fs, fs_out):
    """The integer factor that takes a record at fs Hz to fs_out Hz; fs_out must divide fs."""
    if fs_out <= 0 or fs % fs_out:
        raise ValueError(f"output rate {fs_out} Hz does not divide the record's rate {fs} Hz")
    return fs // fs_out


def build_tensor(recordings, mode=None, win_ms=BEAT_WINDOW_MS, fs_out=None, notch=True):
    """List[Recording] -> (N, T, L) tensor, per config.TENSORISATION.

    Modes: 'window' (unaligned strip), 'median_beat' (R-peak-aligned beat),
    'median_beat_rr' (aligned beat + RR-tachogram pseudo-leads -> rhythm-aware).
    The beat modes keep the record's rate (65 samples at 100 Hz, 325 at 500 Hz); the
    window mode is the strip at config.LOWRES_FS (1000 samples).

    win_ms: the beat window (ms before, ms after the R-peak) of the beat modes, default
    BEAT_WINDOW_MS; the R-peak sits at sample int(win_ms[0] / 1000 * rate).
    fs_out: the output rate in Hz, which must divide the record's rate; None keeps the
    defaults above (the record's rate for the beat modes, config.LOWRES_FS for the window).
    notch: False leaves out the 50 Hz notch filter of clean().
    With the defaults the tensor is the one of build_tensor(recordings, mode).

    Each record's matrix is computed from that record alone. Its length T is fixed
    by the mode and the sampling rate, so records of differing length raise an
    error instead of being cut to a length that depends on the other records."""
    mode = mode or config.TENSORISATION
    mats = []
    for r in recordings:
        if mode in ("median_beat", "median_beat_rr"):
            df = 1 if fs_out is None else _decimate_factor(r.fs, fs_out)
            fs = r.fs // df
            full = clean(r.signal, r.fs, decimate_factor=df, notch=notch)   # full-fs (or fs_out) for alignment
            mb = _median_beat(full, fs, win_ms)
            if mode == "median_beat_rr":
                mb = np.concatenate([mb, _rr_pseudo_leads(full, fs, mb.shape[0])], axis=1)
            mats.append(mb)
        else:
            df = None if fs_out is None else _decimate_factor(r.fs, fs_out)
            mats.append(clean(r.signal, r.fs, decimate_factor=df, notch=notch))
    shapes = {m.shape for m in mats}
    if len(shapes) != 1:
        raise ValueError(f"build_tensor({mode!r}): records give matrices of differing shapes "
                         f"{sorted(shapes)}; every record must have the same length and sampling rate")
    return np.stack(mats, axis=0).astype(np.float64)


def lead_names(mode=None):
    mode = mode or config.TENSORISATION
    return config.LEAD_NAMES + (RR_LEAD_NAMES if mode == "median_beat_rr" else [])


def time_axis_seconds(T, mode=None, fs=None, win_ms=BEAT_WINDOW_MS):
    """Seconds of each time index of a tensor of T samples, for plots.

    Beat modes: (k - a) / fs, a = the samples before the R-peak (25 at 100 Hz), so the
    window bounds -0.05, +0.05 and +0.15 s fall exactly on a sample; fs the beat's rate; when fs is not given it is
    read from T and the span of win_ms (the default window spans 650 ms: T = 65 at 100 Hz,
    325 at 500 Hz; the 400/400 ms window spans 800 ms: T = 80 at 100 Hz).
    Window mode: k / fs, with fs config.LOWRES_FS unless given."""
    mode = mode or config.TENSORISATION
    if mode in ("median_beat", "median_beat_rr"):
        span = (win_ms[0] + win_ms[1]) / 1000
        fs = fs or int(round(T / span))
        a = int(win_ms[0] / 1000 * fs)
        return (np.arange(T) - a) / fs
    fs = fs or config.LOWRES_FS
    return np.arange(T) / fs
