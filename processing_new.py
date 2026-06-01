from __future__ import annotations

import copy
import gc
import hashlib
import json
import logging
import math
import multiprocessing
import os
import re
import shutil
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Set, Tuple

import mne
import numpy as np
import pandas as pd
from scipy import signal

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    def tqdm(iterable=None, **kwargs):
        return iterable if iterable is not None else []

DEFAULT_BANDPASS: Tuple[float, float] = (0.5, 85.0)
DEFAULT_NOTCH_FREQS: Tuple[float, ...] = (60.0,)
DEFAULT_EVENT_REGEX = r"\b(?:sz|seizure|ictal)\b"

# Article/PT-BR feature families.  The short aliases are accepted so notebooks
# can use either ``article_dt_df`` or simply ``dt_df``.
ARTICLE_FEATURE_TYPES: Tuple[str, ...] = (
    "article_vc", "article_dt", "article_df",
    "article_vc_dt", "article_vc_df", "article_dt_df",
    "article_vc_dt_df", "article_all",
    "vc", "dt", "df", "vc_dt", "vc_df", "dt_df", "vc_dt_df",
)


# ---------------------------------------------------------------------------
# CHB-MIT BIDS channel layout
# ---------------------------------------------------------------------------
# The BIDS CHB-MIT dataset (Zenodo 10259996) stores EEG in a bipolar
# double-banana + parasagittal montage — NOT in the unipolar common-average
# montage required by the SzCORE data-format spec.  The SzCORE channel-order
# spec (Fp1-Avg … T6-Avg) applies only when submitting to the benchmark with
# average-referenced data.  For CHB-MIT in this BIDS version, the 18 bipolar
# channels below ARE the full channel set; none should be removed.
#
# Pass selected_channels=CHB_MIT_BIPOLAR_CHANNELS to load_bids_dataset to
# (a) guarantee a consistent channel order across all recordings and subjects,
# (b) drop the EDF Annotations pseudo-channel that MNE sometimes exposes.
CHB_MIT_BIPOLAR_CHANNELS: Tuple[str, ...] = (
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",   # left parasagittal chain
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",   # left temporal chain
    "FZ-CZ",  "CZ-PZ",                       # midline chain
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",   # right parasagittal chain
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",   # right temporal chain
)

# Optional reduced montages for performance ablations.  Do not use these as
# the main article-comparison montage unless explicitly reporting a channel
# ablation.  They are kept in canonical modern naming; aliases below allow EDFs
# that still use T3/T4/T5/T6 naming.
CHB_MIT_REDUCED_TEMPORAL_MIDLINE_CHANNELS: Tuple[str, ...] = (
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FZ-CZ",  "CZ-PZ",
)

CHB_MIT_REDUCED_TEMPORAL_ONLY_CHANNELS: Tuple[str, ...] = (
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
)

CHANNEL_ALIASES: Dict[str, Tuple[str, ...]] = {
    # Modern CHB/Ten-Twenty naming and older temporal aliases.
    "F7-T7": ("F7-T7", "F7-T3"),
    "T7-P7": ("T7-P7", "T3-T5"),
    "P7-O1": ("P7-O1", "T5-O1"),
    "F8-T8": ("F8-T8", "F8-T4"),
    "T8-P8": ("T8-P8", "T4-T6"),
    "P8-O2": ("P8-O2", "T6-O2"),
    "F7-T3": ("F7-T3", "F7-T7"),
    "T3-T5": ("T3-T5", "T7-P7"),
    "T5-O1": ("T5-O1", "P7-O1"),
    "F8-T4": ("F8-T4", "F8-T8"),
    "T4-T6": ("T4-T6", "T8-P8"),
    "T6-O2": ("T6-O2", "P8-O2"),
}



@dataclass(frozen=True)
class EEGRecording:
    name: str
    subject: str
    session: Optional[str]
    task: Optional[str]
    run: Optional[str]
    edf_path: str
    events_path: Optional[str]
    X: np.ndarray
    y: np.ndarray
    window_starts_sec: np.ndarray
    window_ends_sec: np.ndarray
    seizure_events_sec: Tuple[Tuple[float, float], ...]
    sfreq: float
    duration_sec: float
    window_sec: float
    step_sec: float
    channel_names: Tuple[str, ...]
    representation: str
    feature_type: Optional[str] = None


@dataclass(frozen=True)
class ScalerBundle:
    representation: str
    method: str
    center: np.ndarray
    scale: np.ndarray
    min_: Optional[np.ndarray] = None
    max_: Optional[np.ndarray] = None


def parse_bids_entities(path: str | Path) -> Dict[str, Optional[str]]:
    p = Path(path)
    text = p.as_posix()
    out = {"subject": None, "session": None, "task": None, "run": None}

    m = re.search(r"(sub-[A-Za-z0-9]+)", text)
    if m:
        out["subject"] = m.group(1)

    m = re.search(r"(ses-[A-Za-z0-9]+)", text)
    if m:
        out["session"] = m.group(1)

    m = re.search(r"_task-([A-Za-z0-9]+)", p.name)
    if m:
        out["task"] = f"task-{m.group(1)}"

    m = re.search(r"_run-([A-Za-z0-9]+)", p.name)
    if m:
        out["run"] = f"run-{m.group(1)}"

    return out


def sort_recordings(recordings: Sequence[EEGRecording]) -> List[EEGRecording]:
    def _num_key(x: Optional[str]) -> Tuple[int, str]:
        if x is None:
            return (10**9, "")
        m = re.search(r"(\d+)$", x)
        return (int(m.group(1)), x) if m else (10**9, x)

    return sorted(
        recordings,
        key=lambda r: (
            r.subject,
            _num_key(r.session),
            _num_key(r.run),
            Path(r.edf_path).name,
        ),
    )


def group_by_subject(recordings: Sequence[EEGRecording]) -> Dict[str, List[EEGRecording]]:
    out: Dict[str, List[EEGRecording]] = {}
    for rec in sort_recordings(recordings):
        out.setdefault(rec.subject, []).append(rec)
    return out


def list_bids_recording_pairs(
    root: str | Path,
    *,
    subjects: Optional[Sequence[str]] = None,
) -> List[Tuple[Path, Optional[Path]]]:
    root = Path(root)
    subject_set = set(subjects) if subjects is not None else None

    pairs: List[Tuple[Path, Optional[Path]]] = []
    for edf_path in sorted(root.rglob("*_eeg.edf")):
        ent = parse_bids_entities(edf_path)
        if subject_set is not None and ent["subject"] not in subject_set:
            continue
        events_path = edf_path.with_name(edf_path.name.replace("_eeg.edf", "_events.tsv"))
        if not events_path.exists():
            events_path = None
        pairs.append((edf_path, events_path))

    if not pairs:
        raise FileNotFoundError(f"No '*_eeg.edf' files found under {root}")
    return pairs


def merge_events(events: Sequence[Tuple[float, float]], *, gap_sec: float = 0.0) -> List[Tuple[float, float]]:
    if not events:
        return []

    merged: List[Tuple[float, float]] = [tuple(map(float, events[0]))]
    for start, end in events[1:]:
        start = float(start)
        end = float(end)
        prev_start, prev_end = merged[-1]
        if start <= prev_end + gap_sec:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def events_to_mask_1hz(
    events: Sequence[Tuple[float, float]],
    duration_sec: float,
    *,
    sample_fs: int = 1,
) -> np.ndarray:
    n = int(np.ceil(duration_sec * sample_fs))
    dt = 1.0 / sample_fs
    mask = np.zeros(n, dtype=bool)
    for i in range(n):
        a = i * dt
        b = (i + 1) * dt
        overlap = 0.0
        for start, end in events:
            overlap += max(0.0, min(b, end) - max(a, start))
        mask[i] = overlap > 0.5 * dt
    return mask


def mask_to_events(mask: Sequence[bool], *, fs: int = 1) -> List[Tuple[float, float]]:
    arr = np.asarray(mask, dtype=bool)
    if arr.size == 0:
        return []

    events: List[Tuple[float, float]] = []
    start: Optional[int] = 0 if arr[0] else None
    for i in range(1, arr.size):
        if arr[i] and not arr[i - 1]:
            start = i
        elif not arr[i] and arr[i - 1] and start is not None:
            events.append((start / fs, i / fs))
            start = None
    if start is not None and arr[-1]:
        events.append((start / fs, arr.size / fs))
    return events


def window_predictions_to_events(
    recording: EEGRecording,
    pred_windows: Sequence[bool],
    *,
    merge_gap_sec: float = 0.0,
) -> List[Tuple[float, float]]:
    pred = np.asarray(pred_windows, dtype=bool)
    if pred.shape[0] != recording.window_starts_sec.shape[0]:
        raise ValueError("pred_windows must have one label per window.")

    events: List[Tuple[float, float]] = []
    for is_pos, start, end in zip(pred, recording.window_starts_sec, recording.window_ends_sec):
        if is_pos:
            events.append((float(start), float(end)))
    return merge_events(events, gap_sec=merge_gap_sec)


def _read_events_tsv(events_path: Optional[str | Path], *, seizure_regex: str = DEFAULT_EVENT_REGEX) -> List[Tuple[float, float]]:
    if events_path is None:
        return []

    events_path = Path(events_path)
    if not events_path.exists():
        return []

    df = pd.read_csv(events_path, sep="\t")
    if df.empty:
        return []
    if "onset" not in df.columns or "duration" not in df.columns:
        raise ValueError(f"{events_path} must contain 'onset' and 'duration' columns.")

    text_cols = [c for c in df.columns if pd.api.types.is_string_dtype(df[c]) or df[c].dtype == object]
    if text_cols:
        blob = df[text_cols].fillna("").astype(str).agg(" ".join, axis=1).str.lower()
        keep = blob.str.contains(seizure_regex, regex=True)
        df = df.loc[keep].copy()

    events: List[Tuple[float, float]] = []
    for onset, duration in zip(df["onset"].to_numpy(), df["duration"].to_numpy()):
        onset = float(onset)
        duration = float(duration)
        if not np.isfinite(onset) or not np.isfinite(duration) or duration <= 0:
            continue
        events.append((max(0.0, onset), max(0.0, onset + duration)))
    return merge_events(sorted(events), gap_sec=0.0)


def _select_channels(raw: mne.io.BaseRaw, selected_channels: Optional[Sequence[str]]) -> List[str]:
    """Return EEG channel names, enforcing requested order when provided.

    The CHB-MIT files can mix modern temporal labels (T7/P7/T8/P8) and older
    aliases (T3/T5/T4/T6).  The experiment uses the requested channel list as
    the canonical order, but accepts either EDF naming convention.
    """
    if selected_channels is None:
        picks = mne.pick_types(
            raw.info,
            eeg=True,
            meg=False,
            stim=False,
            eog=False,
            ecg=False,
            emg=False,
            misc=False,
            exclude=[],
        )
        return [raw.ch_names[i] for i in picks]

    raw_by_upper: Dict[str, str] = {ch.upper(): ch for ch in raw.ch_names}
    ordered: List[str] = []
    missing: List[str] = []

    for ch in selected_channels:
        key = ch.upper()
        candidates = CHANNEL_ALIASES.get(key, (ch,))
        found: Optional[str] = None
        for cand in candidates:
            cand_key = cand.upper()
            if cand_key in raw_by_upper:
                found = raw_by_upper[cand_key]
                break
        if found is None:
            missing.append(ch)
        else:
            ordered.append(found)

    if missing:
        available = ", ".join(raw.ch_names)
        raise ValueError(
            "Requested channel(s) not found in EDF, even after CHB-MIT temporal aliases: "
            f"{missing}. Available channels: {available}"
        )
    return ordered


def _rename_selected_channels_to_canonical(raw: mne.io.BaseRaw, selected_channels: Optional[Sequence[str]]) -> None:
    """Rename picked EDF channels to the canonical requested names in-place."""
    if selected_channels is None:
        return
    if len(raw.ch_names) != len(selected_channels):
        return
    rename_map = {
        actual: desired
        for actual, desired in zip(raw.ch_names, selected_channels)
        if actual.upper() != desired.upper()
    }
    if rename_map:
        raw.rename_channels(rename_map)

def _bandpower(freqs: np.ndarray, psd: np.ndarray, f_lo: float, f_hi: float) -> np.ndarray:
    band = (freqs >= f_lo) & (freqs < f_hi)
    if not np.any(band):
        return np.zeros(psd.shape[0], dtype=np.float64)
    return np.trapezoid(psd[:, band], x=freqs[band], axis=1)


def _spectral_entropy(psd: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = psd + eps
    p = p / p.sum(axis=1, keepdims=True)
    h = -(p * np.log(p)).sum(axis=1)
    return h / np.log(p.shape[1])


def _halfvec_symmetric(mat: np.ndarray) -> np.ndarray:
    """Half-vectorize a symmetric matrix with sqrt(2) scaling off-diagonal.

    The sqrt(2) factor preserves the Frobenius norm when the half-vector is
    treated as Euclidean, which is useful for covariance/tangent features.
    """
    mat = np.asarray(mat, dtype=np.float64)
    c = mat.shape[0]
    feats: List[float] = []
    sqrt2 = float(np.sqrt(2.0))
    for i in range(c):
        for j in range(i, c):
            val = float(mat[i, j])
            feats.append(val if i == j else sqrt2 * val)
    return np.asarray(feats, dtype=np.float32)


def _regularized_covariance(x: np.ndarray, *, shrinkage: float = 0.10, eps: float = 1e-6) -> np.ndarray:
    """Compute a positive-definite shrinkage covariance matrix.

    This keeps covariance features stable for short EEG windows and prevents
    singular covariance matrices before log-Euclidean mapping.
    """
    cov_mat = np.cov(x, rowvar=True)
    cov_mat = np.asarray(cov_mat, dtype=np.float64)
    cov_mat = 0.5 * (cov_mat + cov_mat.T)
    c = cov_mat.shape[0]
    mu = float(np.trace(cov_mat) / max(c, 1))
    shrinkage = float(np.clip(shrinkage, 0.0, 1.0))
    cov_mat = (1.0 - shrinkage) * cov_mat + shrinkage * mu * np.eye(c)
    cov_mat += eps * np.eye(c)
    return cov_mat


def _cov_features(
    x: np.ndarray,
    channel_mask: Optional[np.ndarray] = None,
    *,
    mode: Literal["plain", "shrinkage", "logeuclid"] = "plain",
    shrinkage: float = 0.10,
    eps: float = 1e-6,
) -> np.ndarray:
    """Covariance-derived EEG features with a fixed channel dimension.

    Earlier versions dropped flat channels before computing covariance. That is
    unsafe for CHB-MIT-style benchmarking because a recording with one or more
    flat channels then produces a different covariance feature dimension, and a
    fully flat/corrupted recording can crash the loader. For benchmark code we
    keep the requested channel set fixed and rely on covariance regularization.

    ``channel_mask`` is accepted for backward compatibility, but it no longer
    subsets channels. If supplied, it is only used to identify unusable channels;
    those channels remain in the covariance matrix with zero cross-covariance
    and an ``eps`` diagonal after regularization. This preserves the same feature
    dimension for all recordings: C * (C + 1) / 2.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("Covariance features require [n_channels, n_samples].")

    # Keep the full requested channel count. Replace non-finite values before
    # covariance so a single bad sample does not poison the whole feature vector.
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    c = int(x.shape[0])
    if c < 2:
        return np.zeros(1, dtype=np.float32)

    # If a caller provides a flat-channel mask, zero only the unusable channels;
    # do not remove them. This avoids changing feature dimensionality.
    if channel_mask is not None:
        mask = np.asarray(channel_mask, dtype=bool)
        if mask.shape[0] == c:
            bad = ~mask
            if np.any(bad):
                x = x.copy()
                x[bad, :] = 0.0

    if mode == "plain":
        cov_mat = np.cov(x, rowvar=True)
        cov_mat = np.asarray(cov_mat, dtype=np.float64)
        cov_mat = np.nan_to_num(cov_mat, nan=0.0, posinf=0.0, neginf=0.0)
        cov_mat = 0.5 * (cov_mat + cov_mat.T)
        return _halfvec_symmetric(cov_mat)

    cov_mat = _regularized_covariance(x, shrinkage=shrinkage, eps=eps)
    cov_mat = np.nan_to_num(cov_mat, nan=eps, posinf=eps, neginf=eps)
    cov_mat = 0.5 * (cov_mat + cov_mat.T)

    if mode == "shrinkage":
        return _halfvec_symmetric(cov_mat)
    if mode == "logeuclid":
        vals, vecs = np.linalg.eigh(cov_mat)
        vals = np.maximum(vals, eps)
        log_cov = (vecs * np.log(vals)) @ vecs.T
        log_cov = 0.5 * (log_cov + log_cov.T)
        return _halfvec_symmetric(log_cov)
    raise ValueError(f"Unknown covariance mode: {mode!r}")


def _mean_band_psd(freqs: np.ndarray, psd: np.ndarray, f_lo: float, f_hi: float) -> np.ndarray:
    """Mean PSD in a band, matching the PT-BR article's DF feature definition."""
    band = (freqs >= f_lo) & (freqs < f_hi)
    if not np.any(band):
        return np.zeros(psd.shape[0], dtype=np.float64)
    return np.mean(psd[:, band], axis=1)


def _hist_entropy_1d(x: np.ndarray, *, n_bins: int = 32, eps: float = 1e-12) -> float:
    """Normalized Shannon entropy of one channel's amplitude histogram."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0 or float(np.max(x) - np.min(x)) <= eps:
        return 0.0
    counts, _ = np.histogram(x, bins=int(n_bins))
    counts = counts.astype(np.float64)
    total = float(np.sum(counts))
    if total <= 0.0:
        return 0.0
    prob = counts[counts > 0.0] / total
    denom = math.log(max(2, min(int(n_bins), int(total))))
    return float(-(prob * np.log(prob)).sum() / denom) if denom > 0.0 else 0.0


def _article_dt_features(x: np.ndarray, *, eps: float = 1e-12) -> np.ndarray:
    """PT-BR article time-domain features (DT), flattened channel-major.

    Per channel: mean, variance, skewness, kurtosis, RMS, IQR, mean absolute
    deviation, amplitude entropy, average amplitude change, and Log-Detector.
    """
    mean = np.mean(x, axis=1)
    centered = x - mean[:, None]
    var = np.var(x, axis=1)
    std = np.sqrt(var + eps)
    skew = np.mean(centered ** 3, axis=1) / (std ** 3 + eps)
    kurt = np.mean(centered ** 4, axis=1) / (std ** 4 + eps)
    rms = np.sqrt(np.mean(x ** 2, axis=1) + eps)
    q25 = np.percentile(x, 25, axis=1)
    q75 = np.percentile(x, 75, axis=1)
    iqr = q75 - q25
    mad = np.mean(np.abs(centered), axis=1)
    entropy = np.asarray([_hist_entropy_1d(ch, eps=eps) for ch in x], dtype=np.float64)
    if x.shape[1] > 1:
        aac = np.mean(np.abs(np.diff(x, axis=1)), axis=1)
    else:
        aac = np.zeros(x.shape[0], dtype=np.float64)
    log_detector = np.exp(np.mean(np.log(np.abs(x) + eps), axis=1))
    feats = np.stack([mean, var, skew, kurt, rms, iqr, mad, entropy, aac, log_detector], axis=1)
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).reshape(-1).astype(np.float32)


def _article_df_features(x: np.ndarray, sfreq: float, *, eps: float = 1e-12) -> np.ndarray:
    """PT-BR article frequency-domain features (DF), flattened channel-major.

    Per channel: mean PSD in delta (0.5-4 Hz), theta (4-8 Hz), alpha
    (8-12 Hz), and beta (13-30 Hz).  Gamma is intentionally excluded because
    it is not part of the article's DF package.
    """
    nperseg = min(int(round(sfreq)), x.shape[1])
    freqs, psd = signal.welch(x, fs=sfreq, nperseg=nperseg, axis=1)
    psd = np.nan_to_num(psd + eps, nan=0.0, posinf=0.0, neginf=0.0)
    feats = np.stack(
        [
            _mean_band_psd(freqs, psd, 0.5, 4.0),
            _mean_band_psd(freqs, psd, 4.0, 8.0),
            _mean_band_psd(freqs, psd, 8.0, 12.0),
            _mean_band_psd(freqs, psd, 13.0, 30.0),
        ],
        axis=1,
    )
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).reshape(-1).astype(np.float32)


def _article_feature_blocks(
    feature_type: str,
    x: np.ndarray,
    sfreq: float,
    *,
    eps: float = 1e-12,
    channel_mask: Optional[np.ndarray] = None,
) -> Optional[List[np.ndarray]]:
    """Return PT-BR article feature blocks or None for non-article features."""
    canonical = {
        "vc": "article_vc",
        "dt": "article_dt",
        "df": "article_df",
        "vc_dt": "article_vc_dt",
        "vc_df": "article_vc_df",
        "dt_df": "article_dt_df",
        "vc_dt_df": "article_vc_dt_df",
        "article_all": "article_vc_dt_df",
    }.get(str(feature_type), str(feature_type))

    if canonical not in {
        "article_vc", "article_dt", "article_df", "article_vc_dt",
        "article_vc_df", "article_dt_df", "article_vc_dt_df",
    }:
        return None

    blocks: List[np.ndarray] = []
    if canonical in {"article_vc", "article_vc_dt", "article_vc_df", "article_vc_dt_df"}:
        blocks.append(_cov_features(x, channel_mask=channel_mask, mode="plain"))
    if canonical in {"article_dt", "article_vc_dt", "article_dt_df", "article_vc_dt_df"}:
        blocks.append(_article_dt_features(x, eps=eps))
    if canonical in {"article_df", "article_vc_df", "article_dt_df", "article_vc_dt_df"}:
        blocks.append(_article_df_features(x, sfreq, eps=eps))
    return blocks


def extract_features_window(
    window_ch_time: np.ndarray,
    sfreq: float,
    *,
    feature_type: str = "advanced_10",
    eps: float = 1e-12,
    channel_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    x = np.asarray(window_ch_time, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("window_ch_time must have shape [n_channels, n_samples].")

    if feature_type == "cov":
        return _cov_features(x, channel_mask=channel_mask, mode="plain")
    if feature_type == "cov_shrinkage":
        return _cov_features(x, channel_mask=channel_mask, mode="shrinkage")
    if feature_type == "cov_logeuclid":
        return _cov_features(x, channel_mask=channel_mask, mode="logeuclid")

    article_blocks = _article_feature_blocks(
        str(feature_type), x, sfreq, eps=eps, channel_mask=channel_mask
    )
    if article_blocks is not None:
        return np.concatenate(article_blocks, axis=0).astype(np.float32, copy=False)

    nperseg = min(int(round(sfreq)), x.shape[1])
    freqs, psd = signal.welch(x, fs=sfreq, nperseg=nperseg, axis=1)
    psd = psd + eps

    delta = _bandpower(freqs, psd, 0.5, 4.0)
    theta = _bandpower(freqs, psd, 4.0, 8.0)
    alpha = _bandpower(freqs, psd, 8.0, 12.0)
    beta = _bandpower(freqs, psd, 12.0, 30.0)
    gamma = _bandpower(freqs, psd, 30.0, 80.0)

    var = np.var(x, axis=1)
    line_length = np.mean(np.abs(np.diff(x, axis=1)), axis=1)
    spec_ent = _spectral_entropy(psd, eps=eps)

    if feature_type == "simple_8":
        feats = np.stack(
            [
                np.log(var + eps),
                line_length,
                spec_ent,
                np.log(delta + eps),
                np.log(theta + eps),
                np.log(alpha + eps),
                np.log(beta + eps),
                np.log(gamma + eps),
            ],
            axis=1,
        )
        return feats.reshape(-1).astype(np.float32)

    if feature_type != "advanced_10":
        raise ValueError(f"Unknown feature_type={feature_type!r}")

    mean_power = np.mean(x ** 2, axis=1)
    aac = line_length
    dx = np.diff(x, axis=1)
    ddx = np.diff(dx, axis=1)
    mob = np.sqrt(np.var(dx, axis=1) / (var + eps))
    mob_dx = np.sqrt(np.var(ddx, axis=1) / (np.var(dx, axis=1) + eps))
    comp = mob_dx / (mob + eps)

    feats = np.stack(
        [
            np.log(mean_power + eps),
            aac,
            mob,
            comp,
            spec_ent,
            np.log(delta + eps),
            np.log(theta + eps),
            np.log(alpha + eps),
            np.log(beta + eps),
            np.log(gamma + eps),
        ],
        axis=1,
    )
    return feats.reshape(-1).astype(np.float32)


def _window_label(
    t0: float,
    t1: float,
    seizure_events_sec: Sequence[Tuple[float, float]],
    *,
    label_rule: Literal["any_overlap", "majority", "center"] = "any_overlap",
) -> int:
    if not seizure_events_sec:
        return 0

    if label_rule == "center":
        tc = 0.5 * (t0 + t1)
        return int(any(start <= tc < end for start, end in seizure_events_sec))

    total = 0.0
    for start, end in seizure_events_sec:
        total += max(0.0, min(t1, end) - max(t0, start))

    if label_rule == "any_overlap":
        return int(total > 0.0)
    if label_rule == "majority":
        return int(total > 0.5 * (t1 - t0))
    raise ValueError(f"Unknown label_rule={label_rule!r}")


def _cache_path(
    cache_dir: Path,
    edf_path: Path,
    events_path: Optional[Path],
    *,
    representation: str,
    feature_type: Optional[str],
    window_sec: float,
    step_sec: float,
    selected_channels: Optional[Sequence[str]],
    label_rule: str,
    bandpass: Optional[Tuple[float, float]],
    notch_freqs: Optional[Sequence[float]],
    artifact_z_clip: Optional[float],
) -> Path:
    parts = [str(edf_path.resolve()), str(os.path.getmtime(edf_path))]
    if events_path is not None and events_path.exists():
        parts += [str(events_path.resolve()), str(os.path.getmtime(events_path))]
    payload = json.dumps(
        {
            "src": parts,
            "representation": representation,
            "feature_type": feature_type,
            "window_sec": window_sec,
            "step_sec": step_sec,
            "selected_channels": list(selected_channels) if selected_channels is not None else None,
            "label_rule": label_rule,
            "bandpass": bandpass,
            "notch_freqs": list(notch_freqs) if notch_freqs is not None else None,
            "artifact_z_clip": artifact_z_clip,
            # v7: covariance features preserve fixed channel dimension and no longer
            # drop flat channels. Include this version so old incompatible covariance
            # cache files are not reused silently.
            "covariance_feature_version": 2,
            # v8: requested channels are selected in the explicit order supplied
            # by selected_channels, not in EDF file order.  This prevents silent
            # cross-record feature permutations and must invalidate old caches.
            "channel_order_version": 2,
            # v9: PT-BR article feature packages (VC/DT/DF and combinations).
            "article_feature_version": 1,
            "channel_alias_version": 1,
        },
        sort_keys=True,
    )
    key = hashlib.sha1(payload.encode("utf-8")).hexdigest()
    return cache_dir / key


def _save_cache(cache_path: Path, rec: EEGRecording) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "name": rec.name,
        "subject": rec.subject,
        "session": rec.session,
        "task": rec.task,
        "run": rec.run,
        "edf_path": rec.edf_path,
        "events_path": rec.events_path,
        "seizure_events_sec": [list(x) for x in rec.seizure_events_sec],
        "sfreq": rec.sfreq,
        "duration_sec": rec.duration_sec,
        "window_sec": rec.window_sec,
        "step_sec": rec.step_sec,
        "channel_names": list(rec.channel_names),
        "representation": rec.representation,
        "feature_type": rec.feature_type,
    }
    with open(cache_path.with_suffix(".json"), "w") as f:
        json.dump(meta, f)
    np.save(cache_path.with_suffix(".X.npy"), rec.X)
    np.save(cache_path.with_suffix(".y.npy"), rec.y)
    np.save(cache_path.with_suffix(".ws.npy"), rec.window_starts_sec)
    np.save(cache_path.with_suffix(".we.npy"), rec.window_ends_sec)


def _load_cache(cache_path: Path) -> EEGRecording:
    with open(cache_path.with_suffix(".json"), "r") as f:
        meta = json.load(f)
    return EEGRecording(
        name=meta["name"],
        subject=meta["subject"],
        session=meta["session"],
        task=meta["task"],
        run=meta["run"],
        edf_path=meta["edf_path"],
        events_path=meta["events_path"],
        X=np.load(cache_path.with_suffix(".X.npy"), mmap_mode="r"),
        y=np.load(cache_path.with_suffix(".y.npy"), mmap_mode="r"),
        window_starts_sec=np.load(cache_path.with_suffix(".ws.npy"), mmap_mode="r"),
        window_ends_sec=np.load(cache_path.with_suffix(".we.npy"), mmap_mode="r"),
        seizure_events_sec=tuple(tuple(x) for x in meta["seizure_events_sec"]),
        sfreq=float(meta["sfreq"]),
        duration_sec=float(meta["duration_sec"]),
        window_sec=float(meta["window_sec"]),
        step_sec=float(meta["step_sec"]),
        channel_names=tuple(meta["channel_names"]),
        representation=meta["representation"],
        feature_type=meta["feature_type"],
    )


def _apply_artifact_clipping(data: np.ndarray, *, z_clip: Optional[float], eps: float = 1e-12) -> np.ndarray:
    """Conservative per-record, per-channel robust clipping.

    This limits extreme motion/electrode artefacts while preserving ordinary EEG
    amplitude variation.  Set ``artifact_z_clip=None`` to disable.
    """
    if z_clip is None or z_clip <= 0:
        return data
    med = np.nanmedian(data, axis=1, keepdims=True)
    mad = np.nanmedian(np.abs(data - med), axis=1, keepdims=True)
    robust_sigma = 1.4826 * np.where(mad < eps, eps, mad)
    lo = med - float(z_clip) * robust_sigma
    hi = med + float(z_clip) * robust_sigma
    return np.clip(data, lo, hi)


def process_bids_edf_file(
    edf_path: str | Path,
    events_path: Optional[str | Path],
    *,
    representation: Literal["features", "raw", "flat_raw"] = "features",
    feature_type: str = "advanced_10",
    window_sec: float = 4.0,
    step_sec: float = 4.0,
    selected_channels: Optional[Sequence[str]] = None,
    label_rule: Literal["any_overlap", "majority", "center"] = "any_overlap",
    bandpass: Optional[Tuple[float, float]] = DEFAULT_BANDPASS,
    notch_freqs: Optional[Sequence[float]] = DEFAULT_NOTCH_FREQS,
    artifact_z_clip: Optional[float] = 30.0,
    cache_dir: Optional[str | Path] = None,
) -> EEGRecording:
    edf_path = Path(edf_path)
    events_path = Path(events_path) if events_path is not None else None

    if cache_dir is not None:
        cp = _cache_path(
            Path(cache_dir),
            edf_path,
            events_path,
            representation=representation,
            feature_type=feature_type,
            window_sec=window_sec,
            step_sec=step_sec,
            selected_channels=selected_channels,
            label_rule=label_rule,
            bandpass=bandpass,
            notch_freqs=notch_freqs,
            artifact_z_clip=artifact_z_clip,
        )
        if cp.with_suffix(".json").exists():
            return _load_cache(cp)

    ent = parse_bids_entities(edf_path)
    seizure_events = _read_events_tsv(events_path)

    raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose=False)
    picked = _select_channels(raw, selected_channels)
    raw.pick(picked)
    _rename_selected_channels_to_canonical(raw, selected_channels)
    if notch_freqs is not None and len(tuple(notch_freqs)) > 0:
        raw.notch_filter(freqs=list(notch_freqs), verbose=False)
    if bandpass is not None:
        raw.filter(bandpass[0], bandpass[1], verbose=False)

    sfreq = float(raw.info["sfreq"])
    data = raw.get_data()  # [C, T]
    data = _apply_artifact_clipping(data, z_clip=artifact_z_clip)
    ch_names = tuple(raw.ch_names)
    del raw  # free MNE object + its internal copy ASAP
    duration_sec = data.shape[1] / sfreq
    n_per_win = int(round(window_sec * sfreq))
    n_per_step = int(round(step_sec * sfreq))
    if n_per_win <= 0 or n_per_step <= 0:
        raise ValueError("window_sec and step_sec must be positive.")

    X_list: List[np.ndarray] = []
    y_list: List[int] = []
    starts: List[float] = []
    ends: List[float] = []

    # For covariance features: compute a RECORDING-LEVEL flat-channel mask,
    # but do NOT drop channels. Dropping channels changes feature dimensionality
    # across recordings and can crash later scaling/model fitting. The mask is
    # passed only so flat channels can be zeroed while the covariance half-vector
    # keeps the fixed selected-channel dimension.
    cov_channel_mask: Optional[np.ndarray] = None
    if representation == "features" and str(feature_type) in {"cov", "cov_shrinkage", "cov_logeuclid", "article_vc", "article_vc_dt", "article_vc_df", "article_vc_dt_df", "article_all", "vc", "vc_dt", "vc_df", "vc_dt_df"}:
        global_std = np.nanstd(data, axis=1)  # [C]
        cov_channel_mask = np.isfinite(global_std) & (global_std > 1e-8)
        n_nonflat = int(cov_channel_mask.sum())
        if n_nonflat < 2:
            warnings.warn(
                f"Recording {edf_path}: only {n_nonflat} non-flat channel(s). "
                "Keeping fixed-dimension covariance features with regularization; "
                "inspect this recording before final reporting.",
                RuntimeWarning,
            )

    for start in range(0, data.shape[1] - n_per_win + 1, n_per_step):
        end = start + n_per_win
        t0 = start / sfreq
        t1 = end / sfreq
        window = data[:, start:end]

        if representation == "raw":
            x_i = window.T.astype(np.float32)
        elif representation == "flat_raw":
            x_i = window.reshape(-1).astype(np.float32)
        elif representation == "features":
            x_i = extract_features_window(
                window, sfreq, feature_type=feature_type,
                channel_mask=cov_channel_mask,
            )
        else:
            raise ValueError(f"Unknown representation={representation!r}")

        X_list.append(x_i)
        y_list.append(_window_label(t0, t1, seizure_events, label_rule=label_rule))
        starts.append(t0)
        ends.append(t1)

    if not X_list:
        raise ValueError(f"No windows produced for {edf_path}")

    X = np.stack(X_list, axis=0).astype(np.float32)
    rec = EEGRecording(
        name=edf_path.stem.replace("_eeg", ""),
        subject=ent["subject"] or "sub-unknown",
        session=ent["session"],
        task=ent["task"],
        run=ent["run"],
        edf_path=str(edf_path),
        events_path=str(events_path) if events_path is not None else None,
        X=X,
        y=np.asarray(y_list, dtype=np.int64),
        window_starts_sec=np.asarray(starts, dtype=np.float32),
        window_ends_sec=np.asarray(ends, dtype=np.float32),
        seizure_events_sec=tuple((float(a), float(b)) for a, b in seizure_events),
        sfreq=sfreq,
        duration_sec=float(duration_sec),
        window_sec=float(window_sec),
        step_sec=float(step_sec),
        channel_names=ch_names,
        representation=representation,
        feature_type=(feature_type if representation == "features" else None),
    )

    if cache_dir is not None:
        _save_cache(cp, rec)
        # Re-open the just-created cache as memmap so the loader does not keep
        # freshly processed arrays resident in RAM while iterating over EDFs.
        del rec, X, X_list, y_list, starts, ends, data
        gc.collect()
        return _load_cache(cp)
    return rec


def _has_seizure_events(
    events_path: Optional[Path],
    *,
    seizure_regex: str = DEFAULT_EVENT_REGEX,
) -> bool:
    """Lightweight check: does the events TSV contain any seizure annotations?

    Only reads the small annotation file — never touches the EDF.
    """
    if events_path is None or not events_path.exists():
        return False
    try:
        df = pd.read_csv(events_path, sep="\t")
        if df.empty:
            return False
        text_cols = [
            c for c in df.columns
            if pd.api.types.is_string_dtype(df[c]) or df[c].dtype == object
        ]
        if not text_cols:
            return False
        blob = (
            df[text_cols]
            .fillna("")
            .astype(str)
            .agg(" ".join, axis=1)
            .str.lower()
        )
        return bool(blob.str.contains(seizure_regex, regex=True).any())
    except Exception:
        return False


def load_bids_dataset(
    root: str | Path,
    *,
    subjects: Optional[Sequence[str]] = None,
    representation: Literal["features", "raw", "flat_raw"] = "features",
    feature_type: str = "advanced_10",
    window_sec: float = 4.0,
    step_sec: float = 4.0,
    selected_channels: Optional[Sequence[str]] = None,
    label_rule: Literal["any_overlap", "majority", "center"] = "any_overlap",
    bandpass: Optional[Tuple[float, float]] = DEFAULT_BANDPASS,
    notch_freqs: Optional[Sequence[float]] = DEFAULT_NOTCH_FREQS,
    artifact_z_clip: Optional[float] = 30.0,
    cache_dir: Optional[str | Path] = None,
    max_recordings_per_subject: Optional[int] = None,
    max_total_duration_sec: Optional[float] = None,
) -> List[EEGRecording]:
    """Load and pre-process a BIDS EEG dataset.

    Parameters
    ----------
    max_recordings_per_subject : int, optional
        If set, keep at most this many EDF files per subject in chronological
        BIDS sort order.  For final chronological validation, avoid seizure-first
        subsampling because it changes the temporal sampling distribution.
    max_total_duration_sec : float, optional
        If set, stop loading recordings once the cumulative duration
        across all subjects reaches this value (in seconds), preserving
        chronological/BIDS order.  Do not use this option for final benchmarks.
    """
    pairs = list_bids_recording_pairs(root, subjects=subjects)

    # ---- optional: cap recordings per subject in chronological/BIDS order ----
    if max_recordings_per_subject is not None:
        from collections import OrderedDict

        subj_buckets: OrderedDict[
            Optional[str], List[Tuple[Path, Optional[Path]]]
        ] = OrderedDict()
        for edf_path, events_path in pairs:
            subj = parse_bids_entities(edf_path)["subject"]
            subj_buckets.setdefault(subj, []).append((edf_path, events_path))

        pairs = []
        for bucket in subj_buckets.values():
            pairs.extend(bucket[:max_recordings_per_subject])

    out: List[EEGRecording] = []
    cumulative_sec = 0.0
    progress_desc = f"BIDS {representation}/{feature_type} {window_sec:g}s"
    for edf_path, events_path in tqdm(
        pairs,
        desc=progress_desc,
        unit="file",
        leave=False,
        dynamic_ncols=True,
    ):
        rec = process_bids_edf_file(
            edf_path,
            events_path,
            representation=representation,
            feature_type=feature_type,
            window_sec=window_sec,
            step_sec=step_sec,
            selected_channels=selected_channels,
            label_rule=label_rule,
            bandpass=bandpass,
            notch_freqs=notch_freqs,
            artifact_z_clip=artifact_z_clip,
            cache_dir=cache_dir,
        )
        out.append(rec)
        cumulative_sec += rec.duration_sec
        if max_total_duration_sec is not None and cumulative_sec >= max_total_duration_sec:
            break

    return sort_recordings(out)




def seizure_window_mask(
    rec: EEGRecording,
    *,
    guard_sec: float = 0.0,
    include_y_labels: bool = True,
) -> np.ndarray:
    """Return a boolean mask for windows that overlap seizure/guard intervals.

    The mask is defined on recording windows.  ``guard_sec`` removes an
    additional interval before seizure onset and after seizure offset.  The
    optional ``include_y_labels`` term also removes any window already labelled
    ictal by the dataset window-labelling rule.
    """
    n = int(len(rec.window_starts_sec))
    bad = np.zeros(n, dtype=bool)
    starts = np.asarray(rec.window_starts_sec, dtype=float)
    ends = np.asarray(rec.window_ends_sec, dtype=float)
    guard = max(0.0, float(guard_sec))

    for onset, offset in rec.seizure_events_sec:
        a = max(0.0, float(onset) - guard)
        b = min(float(rec.duration_sec), float(offset) + guard)
        bad |= (ends > a) & (starts < b)

    if include_y_labels and getattr(rec, "y", None) is not None:
        y = np.asarray(rec.y).reshape(-1)
        if y.shape[0] == n:
            bad |= y.astype(bool)
    return bad


def _contiguous_true_runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    """Return half-open index runs [start, stop) where mask is True."""
    arr = np.asarray(mask, dtype=bool)
    runs: List[Tuple[int, int]] = []
    start: Optional[int] = None
    for i, val in enumerate(arr):
        if val and start is None:
            start = i
        elif not val and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(arr)))
    return runs


def normal_segments_from_recording(
    rec: EEGRecording,
    *,
    guard_sec: float = 0.0,
    min_windows: int = 2,
    include_y_labels: bool = True,
) -> List[EEGRecording]:
    """Extract contiguous normal-only window segments from a recording.

    This is used by normal-only anomaly detectors inside SzCORE TSCV folds.
    Seizure-containing training chunks are not discarded wholesale: ictal
    windows, optionally plus guard windows, are removed and the remaining
    contiguous normal parts are kept as separate pseudo-recordings.  Splitting
    into contiguous segments avoids training sequence models across a removed
    seizure gap.
    """
    if len(rec.window_starts_sec) == 0:
        return []

    bad = seizure_window_mask(rec, guard_sec=guard_sec, include_y_labels=include_y_labels)
    keep = ~bad
    min_windows = max(1, int(min_windows))

    if bool(np.all(keep)) and len(rec.seizure_events_sec) == 0:
        return [rec]

    out: List[EEGRecording] = []
    seg_idx = 0
    for a, b in _contiguous_true_runs(keep):
        if b - a < min_windows:
            continue
        seg_idx += 1
        idx = slice(a, b)
        t0 = float(rec.window_starts_sec[a])
        t1 = float(rec.window_ends_sec[b - 1])
        out.append(
            EEGRecording(
                name=f"{rec.name}_normal-{seg_idx:03d}",
                subject=rec.subject,
                session=rec.session,
                task=rec.task,
                run=rec.run,
                edf_path=rec.edf_path,
                events_path=rec.events_path,
                X=np.asarray(rec.X[idx]).copy(),
                y=np.zeros((b - a,), dtype=np.int64),
                window_starts_sec=(np.asarray(rec.window_starts_sec[idx], dtype=np.float32) - t0).astype(np.float32),
                window_ends_sec=(np.asarray(rec.window_ends_sec[idx], dtype=np.float32) - t0).astype(np.float32),
                seizure_events_sec=tuple(),
                sfreq=rec.sfreq,
                duration_sec=max(float(t1 - t0), float(rec.window_sec)),
                window_sec=rec.window_sec,
                step_sec=rec.step_sec,
                channel_names=rec.channel_names,
                representation=rec.representation,
                feature_type=rec.feature_type,
            )
        )
    return out


def normal_segments_from_recordings(
    recordings: Sequence[EEGRecording],
    *,
    guard_sec: float = 0.0,
    min_windows: int = 2,
    include_y_labels: bool = True,
) -> List[EEGRecording]:
    """Return chronological normal-only segments from a set of recordings."""
    out: List[EEGRecording] = []
    for rec in sort_recordings(recordings):
        out.extend(
            normal_segments_from_recording(
                rec,
                guard_sec=guard_sec,
                min_windows=min_windows,
                include_y_labels=include_y_labels,
            )
        )
    return out

def _scaler_view(rec: EEGRecording) -> np.ndarray:
    """View recording data as [rows, features] for scaler estimation."""
    if rec.representation == "raw":
        return rec.X.reshape(-1, rec.X.shape[-1])
    return rec.X.reshape(rec.X.shape[0], -1)


def _iter_scaler_chunks(recordings: Sequence[EEGRecording], *, chunk_rows: int = 20000):
    for rec in recordings:
        arr = _scaler_view(rec)
        for start in range(0, len(arr), int(chunk_rows)):
            yield np.asarray(arr[start:start + int(chunk_rows)], dtype=np.float32)


def _sample_scaler_rows(
    recordings: Sequence[EEGRecording],
    *,
    max_rows: int,
    seed: int = 42,
) -> np.ndarray:
    """Materialize only a bounded sample of rows for robust percentiles."""
    if not recordings:
        raise ValueError("recordings is empty")
    counts = [int(len(_scaler_view(rec))) for rec in recordings]
    total = int(sum(counts))
    if total <= 0:
        raise ValueError("No scaler rows available.")
    max_rows = int(max_rows)
    if max_rows <= 0 or total <= max_rows:
        return np.concatenate([np.asarray(_scaler_view(rec), dtype=np.float32) for rec in recordings], axis=0)

    rng = np.random.default_rng(seed)
    raw = np.asarray(counts, dtype=np.float64) * (max_rows / float(total))
    alloc = np.floor(raw).astype(int)
    nonzero = np.flatnonzero(np.asarray(counts) > 0)
    if max_rows >= len(nonzero):
        alloc[nonzero] = np.maximum(alloc[nonzero], 1)
    alloc = np.minimum(alloc, np.asarray(counts, dtype=int))

    frac = raw - np.floor(raw)
    order_add = np.argsort(-frac)
    while int(alloc.sum()) < max_rows:
        changed = False
        for i in order_add:
            if int(alloc.sum()) >= max_rows:
                break
            if alloc[i] < counts[i]:
                alloc[i] += 1
                changed = True
        if not changed:
            break

    parts: List[np.ndarray] = []
    for rec, n_take, n_total in zip(recordings, alloc, counts):
        if n_take <= 0:
            continue
        arr = _scaler_view(rec)
        if n_take >= n_total:
            parts.append(np.asarray(arr, dtype=np.float32))
        else:
            idx = np.sort(rng.choice(n_total, size=int(n_take), replace=False))
            parts.append(np.asarray(arr[idx], dtype=np.float32))
    if not parts:
        raise ValueError("No scaler rows sampled.")
    return np.concatenate(parts, axis=0).astype(np.float32, copy=False)


def fit_scaler(
    recordings: Sequence[EEGRecording],
    *,
    method: Literal["robust_minmax", "robust", "standard", "none"] = "robust_minmax",
    eps: float = 1e-6,
) -> ScalerBundle:
    if not recordings:
        raise ValueError("recordings is empty")

    representation = recordings[0].representation
    if any(rec.representation != representation for rec in recordings):
        raise ValueError("All recordings must use the same representation.")

    first_view = _scaler_view(recordings[0])
    n_features = int(first_view.shape[1])

    if method == "none":
        center = np.zeros(n_features, dtype=np.float32)
        scale = np.ones(n_features, dtype=np.float32)
        return ScalerBundle(representation=representation, method=method, center=center, scale=scale)

    if method == "standard":
        # Exact streaming z-score statistics; no full-dataset concatenation.
        n_total = 0
        sum_x = np.zeros(n_features, dtype=np.float64)
        sum_x2 = np.zeros(n_features, dtype=np.float64)
        for chunk in _iter_scaler_chunks(recordings):
            if chunk.size == 0:
                continue
            ch = chunk.astype(np.float64, copy=False)
            n_total += int(ch.shape[0])
            sum_x += np.sum(ch, axis=0)
            sum_x2 += np.sum(ch * ch, axis=0)
        if n_total <= 0:
            raise ValueError("No finite rows available for scaler fitting.")
        center64 = sum_x / float(n_total)
        var64 = np.maximum(sum_x2 / float(n_total) - center64 * center64, 0.0)
        center = center64.astype(np.float32)
        scale = np.sqrt(var64).astype(np.float32)
    else:
        max_rows = int(os.environ.get("SCALER_MAX_ROWS", "100000"))
        data = _sample_scaler_rows(recordings, max_rows=max_rows, seed=42)
        center = np.median(data, axis=0).astype(np.float32)
        q25 = np.percentile(data, 25, axis=0).astype(np.float32)
        q75 = np.percentile(data, 75, axis=0).astype(np.float32)
        scale = (q75 - q25).astype(np.float32)
        del data

    scale = np.where(np.abs(scale) < eps, 1.0, scale).astype(np.float32)

    if method == "robust_minmax":
        zmin = np.full(n_features, np.inf, dtype=np.float64)
        zmax = np.full(n_features, -np.inf, dtype=np.float64)
        for chunk in _iter_scaler_chunks(recordings):
            z = (chunk.astype(np.float32, copy=False) - center[None, :]) / scale[None, :]
            zmin = np.minimum(zmin, np.min(z, axis=0))
            zmax = np.maximum(zmax, np.max(z, axis=0))
        zmin = zmin.astype(np.float32)
        zmax = zmax.astype(np.float32)
        span = np.where(np.abs(zmax - zmin) < eps, 1.0, zmax - zmin).astype(np.float32)
        return ScalerBundle(
            representation=representation,
            method=method,
            center=center,
            scale=scale,
            min_=zmin,
            max_=zmin + span,
        )

    return ScalerBundle(representation=representation, method=method, center=center, scale=scale)


_scaled_temp_dir = None
_scaled_memmap_paths: Set[str] = set()

def _get_scaled_temp_dir():
    global _scaled_temp_dir
    if _scaled_temp_dir is None:
        base_dir = os.environ.get("SCALED_MEMMAP_DIR", None)
        if base_dir and not os.path.exists(base_dir):
            os.makedirs(base_dir, exist_ok=True)
        _scaled_temp_dir = tempfile.TemporaryDirectory(prefix="scaled_eeg_", dir=base_dir)
        import atexit
        atexit.register(_scaled_temp_dir.cleanup)
    return _scaled_temp_dir.name

def transform_recordings(recordings: Sequence[EEGRecording], scaler: ScalerBundle) -> List[EEGRecording]:
    out: List[EEGRecording] = []
    temp_dir = _get_scaled_temp_dir()
    
    for rec in recordings:
        if scaler.method == "none" or scaler.scale is None:
            out.append(rec)
            continue
            
        temp_path = os.path.join(temp_dir, f"{rec.name}_{id(rec)}.npy")
        _scaled_memmap_paths.add(temp_path)
        shape = rec.X.shape
        X_new = np.lib.format.open_memmap(temp_path, mode='w+', dtype=np.float32, shape=shape)
        
        chunk_size = 500
        for start in range(0, shape[0], chunk_size):
            end = min(shape[0], start + chunk_size)
            chunk = rec.X[start:end].astype(np.float32, copy=False)
            
            if scaler.representation == "raw":
                chunk = (chunk - scaler.center[None, None, :]) / scaler.scale[None, None, :]
                if scaler.method == "robust_minmax":
                    chunk = (chunk - scaler.min_[None, None, :]) / (scaler.max_[None, None, :] - scaler.min_[None, None, :])
            else:
                chunk = (chunk - scaler.center[None, :]) / scaler.scale[None, :]
                if scaler.method == "robust_minmax":
                    chunk = (chunk - scaler.min_[None, :]) / (scaler.max_[None, :] - scaler.min_[None, :])
            
            # Robust mathematical clipping to prevent astronomical test-time reconstruction
            # errors across all downstream anomaly detection models (PCA, AE, VAE).
            if scaler.method in {"robust", "standard"}:
                np.clip(chunk, -20.0, 20.0, out=chunk)
                    
            X_new[start:end] = chunk
            
        X_new.flush()
        del X_new
        
        X_readonly = np.lib.format.open_memmap(temp_path, mode='r', dtype=np.float32, shape=shape)

        out.append(
            EEGRecording(
                name=rec.name,
                subject=rec.subject,
                session=rec.session,
                task=rec.task,
                run=rec.run,
                edf_path=rec.edf_path,
                events_path=rec.events_path,
                X=X_readonly,
                y=rec.y.copy(),
                window_starts_sec=rec.window_starts_sec.copy(),
                window_ends_sec=rec.window_ends_sec.copy(),
                seizure_events_sec=rec.seizure_events_sec,
                sfreq=rec.sfreq,
                duration_sec=rec.duration_sec,
                window_sec=rec.window_sec,
                step_sec=rec.step_sec,
                channel_names=rec.channel_names,
                representation=rec.representation,
                feature_type=rec.feature_type,
            )
        )
    return out


def cleanup_scaled_memmaps() -> None:
    """Remove temporary scaled-recording memmap files created by transform_recordings."""
    gc.collect()
    for path in list(_scaled_memmap_paths):
        try:
            if os.path.exists(path):
                os.remove(path)
        except Exception:
            # Keep the path registered; it may still be open on some platforms.
            continue
        else:
            _scaled_memmap_paths.discard(path)


def chunk_recording(
    rec: EEGRecording,
    *,
    chunk_sec: float = 3600.0,
    min_windows: int = 1,
) -> List[EEGRecording]:
    if chunk_sec <= 0:
        raise ValueError("chunk_sec must be positive")

    edges = np.arange(0.0, rec.duration_sec + chunk_sec, chunk_sec, dtype=np.float64)
    if edges[-1] < rec.duration_sec:
        edges = np.append(edges, rec.duration_sec)

    centers = 0.5 * (rec.window_starts_sec + rec.window_ends_sec)
    out: List[EEGRecording] = []

    for i in range(len(edges) - 1):
        a = float(edges[i])
        b = min(float(edges[i + 1]), rec.duration_sec)
        keep = (centers >= a) & (centers < b if i < len(edges) - 2 else centers <= b)
        if int(np.sum(keep)) < min_windows:
            continue

        local_events: List[Tuple[float, float]] = []
        for s, e in rec.seizure_events_sec:
            u = max(a, s)
            v = min(b, e)
            if v > u:
                local_events.append((u - a, v - a))

        out.append(
            EEGRecording(
                name=f"{rec.name}_chunk-{i + 1:03d}",
                subject=rec.subject,
                session=rec.session,
                task=rec.task,
                run=rec.run,
                edf_path=rec.edf_path,
                events_path=rec.events_path,
                X=rec.X[keep].copy(),
                y=rec.y[keep].copy(),
                window_starts_sec=(rec.window_starts_sec[keep] - a).astype(np.float32),
                window_ends_sec=(rec.window_ends_sec[keep] - a).astype(np.float32),
                seizure_events_sec=tuple(local_events),
                sfreq=rec.sfreq,
                duration_sec=float(b - a),
                window_sec=rec.window_sec,
                step_sec=rec.step_sec,
                channel_names=rec.channel_names,
                representation=rec.representation,
                feature_type=rec.feature_type,
            )
        )
    return out


def chunk_subject_recordings(
    recordings: Sequence[EEGRecording],
    *,
    chunk_sec: float = 3600.0,
    min_windows: int = 1,
) -> List[EEGRecording]:
    out: List[EEGRecording] = []
    for rec in sort_recordings(recordings):
        out.extend(chunk_recording(rec, chunk_sec=chunk_sec, min_windows=min_windows))
    return out


def count_seizures(recordings: Sequence[EEGRecording]) -> int:
    return int(sum(len(rec.seizure_events_sec) for rec in recordings))


def total_duration_hours(recordings: Sequence[EEGRecording]) -> float:
    return float(sum(rec.duration_sec for rec in recordings) / 3600.0)
