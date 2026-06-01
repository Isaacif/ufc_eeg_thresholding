from __future__ import annotations

import gc
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import warnings

import numpy as np
import pandas as pd
from tqdm.auto import tqdm
import math

try:
    from . import processing_new as proc
except Exception:  # pragma: no cover
    import processing_new as proc  # type: ignore


def _clear_runtime_memory() -> None:
    """Release Python, torch caches, and temporary scaled memmap files."""
    try:
        cleanup = getattr(proc, "cleanup_scaled_memmaps", None)
        if cleanup is not None:
            cleanup()
    except Exception:
        pass
    gc.collect()
    try:  # pragma: no cover
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if hasattr(torch, "mps") and torch.backends.mps.is_available():  # type: ignore[attr-defined]
            torch.mps.empty_cache()  # type: ignore[attr-defined]
    except Exception:
        pass


# Prefer the official SzCORE/timescoring package when available.
try:  # pragma: no cover
    from timescoring.annotations import Annotation as _TsAnnotation
    from timescoring.scoring import EventScoring as _TsEventScoring
    from timescoring.scoring import SampleScoring as _TsSampleScoring

    Annotation = _TsAnnotation
    SampleScoring = _TsSampleScoring
    EventScoring = _TsEventScoring
    HAVE_TIMESCORING = True
except Exception:  # pragma: no cover
    HAVE_TIMESCORING = False

    class Annotation:
        def __init__(self, data, fs: int, numSamples: Optional[int] = None):
            self.fs = fs
            if numSamples is not None:
                mask = np.zeros((numSamples,), dtype=np.bool_)
                for start, end in data:
                    mask[round(start * fs):round(end * fs)] = True
                self.events = list(data)
                self.mask = mask
            else:
                arr = np.asarray(data, dtype=np.bool_)
                self.mask = arr
                self.events = proc.mask_to_events(arr, fs=fs)

    class _BaseScoring:
        fs: int
        numSamples: int
        refTrue: int
        tp: int
        fp: int

        def computeScores(self) -> None:
            self.sensitivity = self.tp / self.refTrue if self.refTrue > 0 else np.nan
            self.precision = self.tp / (self.tp + self.fp) if (self.tp + self.fp) > 0 else np.nan
            if (self.refTrue + self.fp) == 0:
                self.f1 = np.nan
            else:
                self.f1 = 2 * self.tp / (2 * self.tp + self.fp + (self.refTrue - self.tp))
            self.fpRate = self.fp / (self.numSamples / self.fs / 3600.0 / 24.0)

    class SampleScoring(_BaseScoring):
        def __init__(self, ref: Annotation, hyp: Annotation, fs: int = 1):
            self.ref = Annotation(ref.events, fs, round(len(ref.mask) / ref.fs * fs))
            self.hyp = Annotation(hyp.events, fs, round(len(hyp.mask) / hyp.fs * fs))
            if len(self.ref.mask) != len(self.hyp.mask):
                raise ValueError("Reference and hypothesis lengths must match.")
            self.tpMask = self.ref.mask & self.hyp.mask
            self.fpMask = ~self.ref.mask & self.hyp.mask
            self.fnMask = self.ref.mask & ~self.hyp.mask
            self.fs = fs
            self.numSamples = len(self.ref.mask)
            self.refTrue = int(np.sum(self.ref.mask))
            self.tp = int(np.sum(self.tpMask))
            self.fp = int(np.sum(self.fpMask))
            self.computeScores()

    class EventScoring(_BaseScoring):
        class Parameters:
            def __init__(
                self,
                toleranceStart: float = 30.0,
                toleranceEnd: float = 60.0,
                minOverlap: float = 0.0,
                maxEventDuration: float = 5 * 60.0,
                minDurationBetweenEvents: float = 90.0,
            ):
                self.toleranceStart = toleranceStart
                self.toleranceEnd = toleranceEnd
                self.minOverlap = minOverlap
                self.maxEventDuration = maxEventDuration
                self.minDurationBetweenEvents = minDurationBetweenEvents

        def __init__(self, ref: Annotation, hyp: Annotation, param: Optional["EventScoring.Parameters"] = None):
            if param is None:
                param = EventScoring.Parameters()
            self.fs = 10
            self.ref = Annotation(ref.events, self.fs, round(len(ref.mask) / ref.fs * self.fs))
            self.hyp = Annotation(hyp.events, self.fs, round(len(hyp.mask) / hyp.fs * self.fs))
            self.ref = self._merge(self.ref, param.minDurationBetweenEvents)
            self.hyp = self._merge(self.hyp, param.minDurationBetweenEvents)
            self.ref = self._split(self.ref, param.maxEventDuration)
            self.hyp = self._split(self.hyp, param.maxEventDuration)
            self.numSamples = len(self.ref.mask)
            self.refTrue = len(self.ref.events)
            self.tp = 0
            self.tpMask = np.zeros_like(self.ref.mask)
            ext_ref = self._extend(self.ref, param.toleranceStart, param.toleranceEnd)
            for ev in ext_ref.events:
                rel_overlap = (
                    np.sum(self.hyp.mask[round(ev[0] * self.fs):round(ev[1] * self.fs)]) / self.fs
                ) / (ev[1] - ev[0])
                if rel_overlap > param.minOverlap + 1e-6:
                    self.tp += 1
                    self.tpMask[round(ev[0] * self.fs):round(ev[1] * self.fs)] = True
            self.fp = 0
            for ev in self.hyp.events:
                if np.all(~self.tpMask[round(ev[0] * self.fs):round(ev[1] * self.fs)]):
                    self.fp += 1
            self.computeScores()

        @staticmethod
        def _merge(events: Annotation, gap: float) -> Annotation:
            merged = list(events.events)
            i = 1
            while i < len(merged):
                if merged[i][0] - merged[i - 1][1] < gap:
                    merged[i - 1] = (merged[i - 1][0], merged[i][1])
                    del merged[i]
                    i -= 1
                i += 1
            return Annotation(merged, events.fs, len(events.mask))

        @staticmethod
        def _split(events: Annotation, max_dur: float) -> Annotation:
            out = list(events.events)
            i = 0
            while i < len(out):
                start, end = out[i]
                if end - start > max_dur:
                    out[i] = (start, start + max_dur)
                    out.insert(i + 1, (start + max_dur, end))
                i += 1
            return Annotation(out, events.fs, len(events.mask))

        @staticmethod
        def _extend(events: Annotation, before: float, after: float) -> Annotation:
            total_dur = len(events.mask) / events.fs
            ext = [(max(0.0, s - before), min(total_dur, e + after)) for s, e in events.events]
            return Annotation(ext, events.fs, len(events.mask))


@dataclass(frozen=True)
class PostProcessConfig:
    smooth_width: int = 1
    persistence: int = 1
    threshold_direction: str = "high"  # high = anomaly if score >= threshold
    baseline_subtract_width: Optional[int] = None


@dataclass(frozen=True)
class ThresholdConfig:
    # Main methods:
    #   article_p98 | boopi_upper | train_event_rate_upper |
    #   train_active_time_upper | train_composite_alarm_upper |
    #   bootstrap_composite_alarm_upper | all
    # Legacy/distribution methods remain available through all_legacy/all_full:
    #   empirical_upper | bootstrap_upper | boxplot_upper |
    #   bootstrap_boxplot_upper | fp_target_composite_upper.
    method: str = "empirical_upper"
    alpha: float = 1e-3
    n_boot: int = 1000
    block_size: int = 30  # block bootstrap for autocorrelated EEG scores
    boxplot_w: float = 1.5
    quantile: Optional[float] = None
    article_p98_quantile: float = 0.98
    window_sec: float = 4.0
    seed: int = 42
    target_fp_per_24h: Optional[float] = None
    # Label-free operational budgets used by the new threshold rules.
    # ``target_alarm_events_per_24h`` controls how many alarm episodes are
    # allowed on the training sequence after smoothing + persistence.
    # ``target_alarm_seconds_per_24h`` controls total active alarm time.
    target_alarm_events_per_24h: Optional[float] = None
    target_alarm_seconds_per_24h: Optional[float] = None
    alarm_rate_bootstrap_quantile: float = 0.90
    threshold_grid_size: int = 50
    include_legacy_aliases: bool = False
    mad_multiplier: float = 5.0
    trim_fraction: float = 0.02


@dataclass(frozen=True)
class EventConfig:
    tolerance_start: float = 30.0
    tolerance_end: float = 60.0
    min_overlap: float = 0.0
    max_event_duration: float = 5 * 60.0
    min_duration_between_events: float = 90.0


@dataclass(frozen=True)
class SplitConfig:
    scaler_method: str = "robust"  # robust is safer than robust_minmax for PCA/AE anomaly scores
    normal_only_train: bool = True
    calibration_fraction: float = 0.25
    min_calibration_records: int = 1
    allow_calibration_reuse: bool = False
    # Normal-only SzCORE adaptation: fit/calibrate on past non-ictal windows.
    # Seizure-containing training chunks are not thrown away wholesale; ictal
    # windows, optionally plus guard windows, are removed and the remaining
    # contiguous normal segments are used.
    normal_exclusion_guard_sec: float = 0.0
    min_normal_windows: int = 2
    fit_kwargs: Mapping[str, Any] = field(default_factory=dict)
    score_kwargs: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ArticleSequentialConfig:
    """PT-BR article-style sequential/Open-Set protocol settings.

    This configuration intentionally differs from ``SplitConfig``.  It fits the
    scaler, model, and threshold on the first chronological recordings of each
    subject, reproducing the article's Open Set assumption that the first
    readings are treated as negative even if a few positive windows are present.
    It should be reported separately from SzCORE personalized TSCV and from
    subject-independent grouped Monte Carlo results.
    """

    n_train_files: int = 4
    scaler_method: str = "standard"  # article used z-score normalization
    fit_kwargs: Mapping[str, Any] = field(default_factory=dict)
    score_kwargs: Mapping[str, Any] = field(default_factory=dict)



PRIMARY_METRICS: Tuple[str, ...] = (
    "event_sensitivity",
    "event_fp_per_24h",
    "event_latency_sec_median",
    "event_latency_sec_mean",
    "event_precision",
    "event_f1",
)

SECONDARY_METRICS: Tuple[str, ...] = (
    "sample_sensitivity",
    "sample_fp_per_24h",
    "sample_precision",
    "sample_f1",
    "sample_micro_f1",
    "event_micro_f1",
)

SUMMARY_METRICS: Tuple[str, ...] = PRIMARY_METRICS + SECONDARY_METRICS


def _summary_mean_std_only(df: pd.DataFrame) -> pd.DataFrame:
    """Return only method/metric/mean/std columns for paper-style reporting.

    Detailed rows such as per-subject, per-fold, and per-repeat outputs are
    still returned by the runner functions for diagnostics, but summary_df is
    kept compact because the main result table should report mean and standard
    deviation across the relevant evaluation units.
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=["method", "metric", "mean", "std"])
    keep = [c for c in ("method", "metric", "mean", "std") if c in df.columns]
    return df.loc[:, keep].reset_index(drop=True)


def _build_metric_summary(
    df: pd.DataFrame,
    *,
    metrics: Sequence[str] = SUMMARY_METRICS,
    group_col: Optional[str] = "method",
) -> pd.DataFrame:
    """Build a compact mean/std metric summary."""
    if df is None or df.empty:
        cols = ([group_col] if group_col else []) + ["metric", "mean", "std"]
        return pd.DataFrame(columns=cols)

    rows: List[Dict[str, Any]] = []
    if group_col is not None and group_col in df.columns:
        groups = df.groupby(group_col, sort=True)
    else:
        groups = [(None, df)]

    for key, grp in groups:
        for metric in metrics:
            if metric not in grp.columns:
                continue
            vals = grp[metric].to_numpy(dtype=float)
            finite = vals[np.isfinite(vals)]
            row: Dict[str, Any] = {
                "metric": metric,
                "mean": float(np.mean(finite)) if finite.size else np.nan,
                "std": float(np.std(finite, ddof=1)) if finite.size > 1 else np.nan,
            }
            if key is not None and group_col is not None:
                row[group_col] = key
            rows.append(row)

    cols = ([group_col] if group_col else []) + ["metric", "mean", "std"]
    return pd.DataFrame(rows, columns=cols)


def _event_params_object(cfg: EventConfig):
    return EventScoring.Parameters(
        toleranceStart=cfg.tolerance_start,
        toleranceEnd=cfg.tolerance_end,
        minOverlap=cfg.min_overlap,
        maxEventDuration=cfg.max_event_duration,
        minDurationBetweenEvents=cfg.min_duration_between_events,
    )


def _moving_average_ignore_nan(x: np.ndarray, width: int) -> np.ndarray:
    """Causal moving average that ignores NaNs/Infs.

    Only uses scores up to and including the current index (causal), so it is
    safe for chronological / online evaluation.  Non-finite scores are ignored,
    not converted to huge float64 values.
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if width <= 1 or n == 0:
        return x.copy()
    width = min(int(width), n)
    valid = np.isfinite(x).astype(np.float64)
    xx = np.where(np.isfinite(x), x, 0.0)
    csum = np.concatenate([[0.0], np.cumsum(xx)])
    cden = np.concatenate([[0.0], np.cumsum(valid)])
    i_arr = np.arange(n, dtype=np.intp)
    j0_arr = np.maximum(0, i_arr - width + 1)
    num = csum[i_arr + 1] - csum[j0_arr]
    den = cden[i_arr + 1] - cden[j0_arr]
    out = np.full(n, np.nan, dtype=np.float64)
    np.divide(num, den, out=out, where=den > 0)
    return out


def _apply_persistence(mask: np.ndarray, persistence: int) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    if persistence <= 1:
        return mask.copy()
    if not np.any(mask):
        return np.zeros_like(mask, dtype=bool)
    
    padded = np.concatenate(([False], mask, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    
    out = np.zeros_like(mask, dtype=bool)
    valid_runs = (ends - starts) >= persistence
    for s, e in zip(starts[valid_runs], ends[valid_runs]):
        out[s:e] = True
    return out


def postprocess_scores(score_dict: Mapping[str, np.ndarray], cfg: PostProcessConfig) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for name, scores in score_dict.items():
        s = np.asarray(scores, dtype=np.float64)
        if getattr(cfg, "baseline_subtract_width", None) is not None and cfg.baseline_subtract_width > 0:
            import pandas as pd
            s_series = pd.Series(s)
            baseline = s_series.rolling(cfg.baseline_subtract_width, min_periods=1, center=False).median().to_numpy()
            
            # Background Normalization: Instead of subtracting, we divide by the rolling median.
            # This aligns all sessions to a baseline of 1.0, regardless of electrode drift.
            # It preserves the natural relative variance and prevents the 'flat bottom' issue.
            s = s / np.maximum(baseline, 1e-6)
            
        out[name] = _moving_average_ignore_nan(s, cfg.smooth_width)
    return out


def _resample_blocks(x: np.ndarray, n_boot: int, block_size: int, rng: np.random.Generator) -> np.ndarray:
    n = len(x)
    n_blocks = int(np.ceil(n / block_size))
    out = np.empty((n_boot, n), dtype=np.float64)
    for b in range(n_boot):
        starts = rng.integers(0, max(1, n - block_size + 1), size=n_blocks)
        sample = np.concatenate([x[s:s + block_size] for s in starts], axis=0)[:n]
        out[b] = sample
    return out


def _finite_concat(score_dict: Mapping[str, np.ndarray]) -> np.ndarray:
    parts: List[np.ndarray] = []
    for v in score_dict.values():
        vv = np.asarray(v, dtype=np.float64).reshape(-1)
        vv = vv[np.isfinite(vv)]
        if vv.size:
            parts.append(vv)
    if not parts:
        raise ValueError("No finite scores available for threshold fitting.")
    return np.concatenate(parts)


def _canonical_threshold_method(method: str) -> str:
    aliases = {
        "quantile": "empirical_upper",
        "bootstrap_quantile": "bootstrap_upper",
        "barreto_pvalue": "bootstrap_upper",
        "boxplot": "boxplot_upper",
        "barreto_boxplot": "bootstrap_boxplot_upper",
        "p98": "article_p98",
        "percentile_98": "article_p98",
        "article_percentile_98": "article_p98",
        "alarm_rate_upper": "train_event_rate_upper",
        "train_alarm_rate_upper": "train_event_rate_upper",
        "train_alarm_budget_upper": "train_composite_alarm_upper",
        "active_time_upper": "train_active_time_upper",
        "train_active_alarm_upper": "train_active_time_upper",
        "bootstrap_alarm_budget_upper": "bootstrap_alarm",
        "bootstrap_fp24_upper": "bootstrap_alarm",
    }
    return aliases.get(method, method)


def fit_threshold(scores: np.ndarray, cfg: ThresholdConfig) -> float:
    x = np.asarray(scores, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        raise ValueError("No finite scores available for threshold fitting.")

    method = _canonical_threshold_method(cfg.method)
    q = cfg.quantile if cfg.quantile is not None else (1.0 - cfg.alpha)

    if method == "article_p98":
        # Article LAE/NLAE decision rule: threshold = 98th percentile of the
        # reconstruction/anomaly scores computed on the training sequence.
        q_article = cfg.quantile if cfg.quantile is not None else cfg.article_p98_quantile
        return float(np.quantile(x, q_article))

    if method == "empirical_upper":
        return float(np.quantile(x, q))

    if method == "bootstrap_upper":
        rng = np.random.default_rng(cfg.seed)
        samples = _resample_blocks(x, cfg.n_boot, max(1, cfg.block_size), rng)
        boot_q = np.quantile(samples, q, axis=1)
        return float(np.median(boot_q))

    if method == "boopi_upper":
        rng = np.random.default_rng(cfg.seed)
        samples = _resample_blocks(x, cfg.n_boot, max(1, cfg.block_size), rng)
        boot_q = np.quantile(samples, 1.0 - cfg.alpha / 2.0, axis=1)
        return float(np.median(boot_q))

    if method == "boxplot_upper":
        q1 = np.quantile(x, 0.25)
        q3 = np.quantile(x, 0.75)
        return float(q3 + cfg.boxplot_w * (q3 - q1))

    if method == "bootstrap_boxplot_upper":
        rng = np.random.default_rng(cfg.seed)
        samples = _resample_blocks(x, cfg.n_boot, max(1, cfg.block_size), rng)
        ths = []
        for xb in samples:
            q1 = np.quantile(xb, 0.25)
            q3 = np.quantile(xb, 0.75)
            ths.append(float(q3 + cfg.boxplot_w * (q3 - q1)))
        return float(np.median(ths))

    if method == "mad_upper":
        median = np.median(x)
        mad = np.median(np.abs(x - median))
        if mad == 0:
            mad = 1e-6
        return float(median + cfg.mad_multiplier * mad)

    if method == "trimmed_boxplot_upper":
        trim_q = 1.0 - cfg.trim_fraction
        x_trimmed = x[x <= np.quantile(x, trim_q)]
        q1 = np.quantile(x_trimmed, 0.25)
        q3 = np.quantile(x_trimmed, 0.75)
        return float(q3 + cfg.boxplot_w * (q3 - q1))

    if method == "trimmed_boopi_upper":
        trim_q = 1.0 - cfg.trim_fraction
        x_trimmed = x[x <= np.quantile(x, trim_q)]
        rng = np.random.default_rng(cfg.seed)
        samples = _resample_blocks(x_trimmed, cfg.n_boot, max(1, cfg.block_size), rng)
        boot_q = np.quantile(samples, 1.0 - cfg.alpha / 2.0, axis=1)
        return float(np.median(boot_q))

    if method == "fp_target_composite_upper":
        """Bootstrap-Boxplot + BOOPI + FP/24h budget composite threshold.

        Design (score-distribution-only, no event simulation needed):

        1. **Bootstrap-Boxplot anchor** (θ_bb) — robust IQR upper fence computed
           across block-bootstrap resamples; accounts for EEG autocorrelation.
        2. **BOOPI confidence floor** (θ_boopi) — median of per-resample
           (1 − α/2) quantile; acts as a minimum conservative guarantee.
           This is *not* a second alarm threshold — only one threshold is output.
        3. **FP/24h exceedance scan** — estimate the expected false-positive
           event rate at θ_bb by computing the exceedance fraction across
           resamples, scaled by windows/day.  If the estimate exceeds
           target_fp_per_24h, tighten by scanning bootstrap quantiles until
           the exceedance budget is met.
        4. **Final** = max(θ_far_scan, θ_boopi) — never looser than the BOOPI
           confidence interval; only as tight as the clinical FAR target demands.
        """
        rng = np.random.default_rng(cfg.seed)
        samples = _resample_blocks(x, cfg.n_boot, max(1, cfg.block_size), rng)

        # Default clinical target: 2 FP events per 24 hours
        target_fp = cfg.target_fp_per_24h if cfg.target_fp_per_24h is not None else 2.0
        # Use the actual benchmark window length.  With 2-second windows there
        # are twice as many score opportunities per day as with 4-second windows.
        _WIN_SEC: float = max(float(cfg.window_sec), 1e-12)
        windows_per_24h: float = 86400.0 / _WIN_SEC

        bb_ths: List[float] = []
        boopi_ths: List[float] = []
        for xb in samples:
            q1, q3 = np.quantile(xb, [0.25, 0.75])
            bb_ths.append(float(q3 + cfg.boxplot_w * (q3 - q1)))
            boopi_ths.append(float(np.quantile(xb, 1.0 - cfg.alpha / 2.0)))

        theta_bb = float(np.median(bb_ths))
        theta_boopi = float(np.median(boopi_ths))  # confidence floor

        # Estimate FP/24h at theta_bb using bootstrap exceedance rates
        median_exceedance = float(np.median([np.mean(xb >= theta_bb) for xb in samples]))
        estimated_fp_24h = median_exceedance * windows_per_24h

        if estimated_fp_24h > target_fp:
            # Tighten: find the bootstrap-median quantile where exceedance ≤ target
            target_exc = target_fp / windows_per_24h
            # Clamp to avoid a zero-alarm threshold at tiny targets
            target_exc = max(target_exc, cfg.alpha)
            q_target = min(1.0 - target_exc, 1.0 - 1e-9)
            theta_far = float(np.median([np.quantile(xb, q_target) for xb in samples]))
        else:
            theta_far = theta_bb

        # Floor at BOOPI upper — the single output threshold
        return float(max(theta_far, theta_boopi))

    if method in {
        "event_rate_calibrated_upper",
        "train_event_rate_upper",
        "train_active_time_upper",
        "train_composite_alarm_upper",
        "bootstrap_event_rate_upper",
        "bootstrap_active_time_upper",
        "bootstrap_composite_alarm_upper",
    }:
        raise ValueError(
            f"{method} requires calibration/training recordings and post-processing; "
            "use evaluate_threshold() or evaluate_threshold_article_open_set()."
        )

    raise ValueError(f"Unknown threshold method: {cfg.method}")


def _threshold_grid_from_scores(scores: np.ndarray, *, grid_size: int) -> np.ndarray:
    x = np.asarray(scores, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        raise ValueError("No finite scores available for event-rate threshold fitting.")
    grid_size = max(32, int(grid_size))
    qs = np.linspace(0.50, 0.999999, grid_size)
    grid = np.unique(np.quantile(x, qs))
    # Include a zero-alarm threshold for cases where the target is very strict.
    grid = np.r_[grid, np.nextafter(np.max(x), np.inf)]
    return np.asarray(np.unique(grid), dtype=np.float64)


def fit_event_rate_threshold(
    calib_scores_pp: Mapping[str, np.ndarray],
    calib_recordings: Sequence[proc.EEGRecording],
    cfg: ThresholdConfig,
    *,
    post_cfg: PostProcessConfig,
    event_cfg: EventConfig,
) -> Tuple[float, pd.DataFrame]:
    """Choose the lowest threshold satisfying a target calibration FAR.

    The scores passed here must already be causally smoothed.  Persistence and
    event merging are applied exactly as they will be at test time.
    """
    if cfg.target_fp_per_24h is None:
        raise ValueError(
            "event_rate_calibrated_upper requires target_fp_per_24h to be set explicitly. "
            "This threshold is an operating-point calibration, not a default benchmark metric."
        )
    target = float(cfg.target_fp_per_24h)
    scores = _finite_concat(calib_scores_pp)
    rows: List[Dict[str, float]] = []
    fallback = float(np.nextafter(np.max(scores), np.inf))

    for th in _threshold_grid_from_scores(scores, grid_size=cfg.threshold_grid_size):
        pred = binarize_scores(calib_scores_pp, float(th), post_cfg)
        scored = score_predictions(calib_recordings, pred, event_cfg=event_cfg)
        fp24 = float(scored["event_micro"]["fp_per_24h"])
        rows.append({"threshold": float(th), "event_fp_per_24h": fp24})
        if fp24 <= target:
            return float(th), pd.DataFrame(rows)

    rows.append({"threshold": fallback, "event_fp_per_24h": 0.0})
    return fallback, pd.DataFrame(rows)




def _target_alarm_events_per_24h(cfg: ThresholdConfig) -> float:
    if cfg.target_alarm_events_per_24h is not None:
        return float(cfg.target_alarm_events_per_24h)
    if cfg.target_fp_per_24h is not None:
        return float(cfg.target_fp_per_24h)
    return 6.0


def _target_alarm_seconds_per_24h(cfg: ThresholdConfig) -> float:
    if cfg.target_alarm_seconds_per_24h is not None:
        return float(cfg.target_alarm_seconds_per_24h)
    # 10 minutes/day by default.  This controls long continuous false alarms,
    # which event-count budgets alone do not penalize strongly enough.
    return 600.0


def _count_merged_mask_events(mask: np.ndarray, *, min_gap_windows: int = 0) -> int:
    """Count positive runs after merging short gaps, label-free."""
    arr = np.asarray(mask, dtype=bool)
    if arr.size == 0 or not np.any(arr):
        return 0

    padded = np.concatenate(([False], arr, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)

    if min_gap_windows <= 0 or len(starts) == 1:
        return len(starts)

    gaps = starts[1:] - ends[:-1]
    return 1 + np.count_nonzero(gaps > min_gap_windows)


def _alarm_budget_metrics(
    recordings: Sequence[proc.EEGRecording],
    pred_windows: Mapping[str, np.ndarray],
    *,
    event_cfg: EventConfig,
) -> Dict[str, float]:
    """Label-free alarm burden on a set of recordings.

    All emitted alarms on the training/calibration sequence are treated as
    undesirable.  This preserves the Open Set assumption: no ictal labels are
    needed to calibrate the operating point.
    """
    total_duration_sec = 0.0
    total_active_sec = 0.0
    total_events = 0

    for rec in recordings:
        pred = np.asarray(pred_windows.get(rec.name, []), dtype=bool)
        n = min(len(pred), len(rec.window_starts_sec), len(rec.window_ends_sec))
        if n <= 0:
            total_duration_sec += float(rec.duration_sec)
            continue
        p = pred[:n]
        starts = np.asarray(rec.window_starts_sec[:n], dtype=float)
        ends = np.asarray(rec.window_ends_sec[:n], dtype=float)
        total_active_sec += float(np.sum(np.maximum(0.0, ends[p] - starts[p])))
        events = proc.window_predictions_to_events(rec, p, merge_gap_sec=0.0)
        events = proc.merge_events(events, gap_sec=float(event_cfg.min_duration_between_events))
        total_events += int(len(events))
        total_duration_sec += float(rec.duration_sec)

    days = max(total_duration_sec / 86400.0, 1e-12)
    return {
        "alarm_events": float(total_events),
        "active_alarm_seconds": float(total_active_sec),
        "alarm_events_per_24h": float(total_events / days),
        "active_alarm_seconds_per_24h": float(total_active_sec / days),
        "duration_sec": float(total_duration_sec),
    }


def _operational_condition_ok(metrics: Mapping[str, float], cfg: ThresholdConfig, *, mode: str) -> bool:
    event_ok = float(metrics["alarm_events_per_24h"]) <= _target_alarm_events_per_24h(cfg)
    active_ok = float(metrics["active_alarm_seconds_per_24h"]) <= _target_alarm_seconds_per_24h(cfg)
    if mode in {"event", "bootstrap_event"}:
        return event_ok
    if mode in {"active", "bootstrap_active"}:
        return active_ok
    if mode in {"composite", "bootstrap_composite"}:
        return event_ok and active_ok
    raise ValueError(f"Unknown operational threshold mode: {mode}")


def _fit_train_alarm_budget_threshold(
    train_scores_pp: Mapping[str, np.ndarray],
    train_recordings: Sequence[proc.EEGRecording],
    cfg: ThresholdConfig,
    *,
    post_cfg: PostProcessConfig,
    event_cfg: EventConfig,
    mode: str,
) -> Tuple[float, pd.DataFrame]:
    """Choose the lowest threshold satisfying a label-free training alarm budget."""
    scores = _finite_concat(train_scores_pp)
    grid = _threshold_grid_from_scores(scores, grid_size=cfg.threshold_grid_size)
    rows: List[Dict[str, float]] = []
    fallback = float(np.nextafter(np.max(scores), np.inf))

    for th in grid:
        pred = binarize_scores(train_scores_pp, float(th), post_cfg)
        metrics = _alarm_budget_metrics(train_recordings, pred, event_cfg=event_cfg)
        row = {"threshold": float(th), **metrics}
        rows.append(row)
        if _operational_condition_ok(metrics, cfg, mode=mode):
            return float(th), pd.DataFrame(rows)

    # Strictest possible threshold: no finite score can exceed it.
    rows.append({
        "threshold": fallback,
        "alarm_events": 0.0,
        "active_alarm_seconds": 0.0,
        "alarm_events_per_24h": 0.0,
        "active_alarm_seconds_per_24h": 0.0,
        "duration_sec": float(sum(float(r.duration_sec) for r in train_recordings)),
    })
    return fallback, pd.DataFrame(rows)


def _bootstrap_alarm_metrics_for_sample(
    xb: np.ndarray,
    threshold: float,
    cfg: ThresholdConfig,
    *,
    post_cfg: PostProcessConfig,
    event_cfg: EventConfig,
) -> Dict[str, float]:
    mask = np.isfinite(xb) & (xb >= float(threshold))
    mask = _apply_persistence(mask, post_cfg.persistence)
    win_sec = max(float(cfg.window_sec), 1e-12)
    duration_sec = max(len(mask) * win_sec, win_sec)
    min_gap_windows = int(math.ceil(float(event_cfg.min_duration_between_events) / win_sec))
    n_events = _count_merged_mask_events(mask, min_gap_windows=min_gap_windows)
    active_sec = float(np.sum(mask)) * win_sec
    days = duration_sec / 86400.0
    return {
        "alarm_events_per_24h": float(n_events / days),
        "active_alarm_seconds_per_24h": float(active_sec / days),
    }


def _fit_bootstrap_alarm_budget_threshold(
    train_scores_pp: Mapping[str, np.ndarray],
    cfg: ThresholdConfig,
    *,
    post_cfg: PostProcessConfig,
    event_cfg: EventConfig,
    mode: str,
) -> Tuple[float, pd.DataFrame]:
    """Bootstrap version of the label-free alarm-budget threshold.

    The bootstrap resamples the already smoothed training score sequence in
    blocks and chooses the lowest threshold whose upper bootstrap quantile of
    alarm burden satisfies the requested budget.
    """
    x = _finite_concat(train_scores_pp)
    grid = _threshold_grid_from_scores(x, grid_size=cfg.threshold_grid_size)
    fallback = float(np.nextafter(np.max(x), np.inf))
    rng = np.random.default_rng(cfg.seed)
    samples = _resample_blocks(x, cfg.n_boot, max(1, cfg.block_size), rng)
    q = float(np.clip(cfg.alarm_rate_bootstrap_quantile, 0.5, 0.999999))
    rows: List[Dict[str, float]] = []

    for th in grid:
        ev_rates: List[float] = []
        active_rates: List[float] = []
        for xb in samples:
            m = _bootstrap_alarm_metrics_for_sample(
                xb,
                float(th),
                cfg,
                post_cfg=post_cfg,
                event_cfg=event_cfg,
            )
            ev_rates.append(m["alarm_events_per_24h"])
            active_rates.append(m["active_alarm_seconds_per_24h"])
        ev_q = float(np.quantile(ev_rates, q))
        active_q = float(np.quantile(active_rates, q))
        metrics = {
            "alarm_events_per_24h": ev_q,
            "active_alarm_seconds_per_24h": active_q,
            "bootstrap_quantile": q,
        }
        rows.append({"threshold": float(th), **metrics})
        if _operational_condition_ok(metrics, cfg, mode=mode):
            return float(th), pd.DataFrame(rows)

    rows.append({
        "threshold": fallback,
        "alarm_events_per_24h": 0.0,
        "active_alarm_seconds_per_24h": 0.0,
        "bootstrap_quantile": q,
    })
    return fallback, pd.DataFrame(rows)


def _fit_operational_threshold(
    method: str,
    train_scores_pp: Mapping[str, np.ndarray],
    train_recordings: Sequence[proc.EEGRecording],
    cfg: ThresholdConfig,
    *,
    post_cfg: PostProcessConfig,
    event_cfg: EventConfig,
) -> Tuple[float, pd.DataFrame]:
    method = _canonical_threshold_method(method)
    if method == "train_event_rate_upper":
        return _fit_train_alarm_budget_threshold(
            train_scores_pp, train_recordings, cfg, post_cfg=post_cfg, event_cfg=event_cfg, mode="event"
        )
    if method == "train_active_time_upper":
        return _fit_train_alarm_budget_threshold(
            train_scores_pp, train_recordings, cfg, post_cfg=post_cfg, event_cfg=event_cfg, mode="active"
        )
    if method == "train_composite_alarm_upper":
        return _fit_train_alarm_budget_threshold(
            train_scores_pp, train_recordings, cfg, post_cfg=post_cfg, event_cfg=event_cfg, mode="composite"
        )
    if method == "bootstrap_event_rate_upper":
        return _fit_bootstrap_alarm_budget_threshold(
            train_scores_pp, cfg, post_cfg=post_cfg, event_cfg=event_cfg, mode="bootstrap_event"
        )
    if method == "bootstrap_active_time_upper":
        return _fit_bootstrap_alarm_budget_threshold(
            train_scores_pp, cfg, post_cfg=post_cfg, event_cfg=event_cfg, mode="bootstrap_active"
        )
    if method == "bootstrap_composite_alarm_upper":
        return _fit_bootstrap_alarm_budget_threshold(
            train_scores_pp, cfg, post_cfg=post_cfg, event_cfg=event_cfg, mode="bootstrap_composite"
        )
    raise ValueError(f"Unknown operational threshold method: {method}")


DISTRIBUTION_THRESHOLD_METHODS: Tuple[str, ...] = (
    "article_p98",
    "empirical_upper",
    "bootstrap_upper",
    "boopi_upper",
    "boxplot_upper",
    "bootstrap_boxplot_upper",
    "fp_target_composite_upper",
    "mad_upper",
    "trimmed_boxplot_upper",
    "trimmed_boopi_upper",
)

OPERATIONAL_THRESHOLD_METHODS: Tuple[str, ...] = (
    "article_p98",                    # kept for direct comparison with the PT-BR article
    "boopi_upper",                    # old conservative distribution baseline
    "train_event_rate_upper",         # controls number of alarm episodes on training
    "train_active_time_upper",        # controls total active alarm time on training
    "train_composite_alarm_upper",    # controls both of the above on training
    "bootstrap_composite_alarm_upper",# bootstrap conservative version of the composite budget
)

FULL_THRESHOLD_METHODS: Tuple[str, ...] = tuple(dict.fromkeys(
    list(DISTRIBUTION_THRESHOLD_METHODS) + [
        "train_event_rate_upper",
        "train_active_time_upper",
        "train_composite_alarm_upper",
        "bootstrap_composite_alarm_upper",
    ]
))

def _threshold_family(scores: np.ndarray, cfg: ThresholdConfig, *, methods: Optional[Sequence[str]] = None) -> Dict[str, float]:
    if methods is None:
        methods = DISTRIBUTION_THRESHOLD_METHODS
    out: Dict[str, float] = {}
    for m in methods:
        m = _canonical_threshold_method(str(m))
        cfg_dict = {**cfg.__dict__, "method": m}
        if m == "article_p98":
            # Do not let a generic THRESHOLD_QUANTILE for empirical/bootstrap
            # thresholds accidentally change the article P98 operating point.
            cfg_dict["quantile"] = None
        out[m] = fit_threshold(scores, ThresholdConfig(**cfg_dict))
    if cfg.include_legacy_aliases and "empirical_upper" in out:
        out.update({
            "quantile": out.get("empirical_upper"),
            "barreto_pvalue": out.get("bootstrap_upper"),
            "barreto_boxplot": out.get("bootstrap_boxplot_upper"),
            "p98": out.get("article_p98"),
        })
        out = {k: v for k, v in out.items() if v is not None}
    return out


def binarize_scores(score_dict: Mapping[str, np.ndarray], threshold: float, cfg: PostProcessConfig) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for name, scores in score_dict.items():
        s = np.asarray(scores, dtype=np.float64)
        if cfg.threshold_direction == "high":
            mask = np.isfinite(s) & (s >= threshold)
        elif cfg.threshold_direction == "low":
            mask = np.isfinite(s) & (s <= threshold)
        else:
            raise ValueError("threshold_direction must be 'high' or 'low'.")
        out[name] = _apply_persistence(mask, cfg.persistence)
    return out


def _metrics_from_counts(tp: int, fp: int, ref_true: int, num_samples: int, fs: int) -> Dict[str, float]:
    sensitivity = tp / ref_true if ref_true > 0 else np.nan
    precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    if (ref_true + fp) == 0:
        f1 = np.nan
    else:
        f1 = 2 * tp / (2 * tp + fp + (ref_true - tp))
    fp_rate = fp / (num_samples / fs / 3600.0 / 24.0)
    return {
        "sensitivity": float(sensitivity),
        "precision": float(precision),
        "f1": float(f1),
        "fp_per_24h": float(fp_rate),
    }


def _nanmean_or_nan(vals: Sequence[float]) -> float:
    arr = np.asarray(list(vals), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.mean(arr)) if arr.size else np.nan


def _nanmedian_or_nan(vals: Sequence[float]) -> float:
    arr = np.asarray(list(vals), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.median(arr)) if arr.size else np.nan


def _event_detection_latencies(
    ref_events: Sequence[Tuple[float, float]],
    hyp_events: Sequence[Tuple[float, float]],
    *,
    duration_sec: float,
    event_cfg: EventConfig,
) -> List[float]:
    """Approximate event-level detection latencies in seconds.

    A latency is computed for each reference event that has a hypothesis event
    overlapping the SzCORE-style tolerance-extended interval.  Negative values
    mean the first alarm occurred within the pre-onset tolerance window.
    """
    latencies: List[float] = []
    for s, e in ref_events:
        ext_s = max(0.0, float(s) - event_cfg.tolerance_start)
        ext_e = min(float(duration_sec), float(e) + event_cfg.tolerance_end)
        ext_dur = max(ext_e - ext_s, 1e-12)
        first_det: Optional[float] = None
        for hs, he in hyp_events:
            overlap = max(0.0, min(float(he), ext_e) - max(float(hs), ext_s))
            rel_overlap = overlap / ext_dur
            if overlap > 0.0 and rel_overlap > event_cfg.min_overlap + 1e-12:
                det_t = max(float(hs), ext_s)
                first_det = det_t if first_det is None else min(first_det, det_t)
        if first_det is not None:
            latencies.append(float(first_det - float(s)))
    return latencies


def score_predictions(
    recordings: Sequence[proc.EEGRecording],
    pred_windows: Mapping[str, np.ndarray],
    *,
    event_cfg: EventConfig = EventConfig(),
    sample_fs: int = 1,
) -> Dict[str, Any]:
    param = _event_params_object(event_cfg)
    record_rows: List[Dict[str, Any]] = []

    for rec in recordings:
        pred = np.asarray(pred_windows[rec.name], dtype=bool)
        hyp_events = proc.window_predictions_to_events(rec, pred, merge_gap_sec=0.0)

        true_sample_fs: int = 1
        n_samples_1hz = int(np.ceil(rec.duration_sec * true_sample_fs))
        hyp_mask = np.zeros(n_samples_1hz, dtype=bool)
        for i, is_pos in enumerate(pred):
            if is_pos:
                t0 = float(rec.window_starts_sec[i])
                t1 = float(rec.window_ends_sec[i])
                s0 = int(round(t0 * true_sample_fs))
                s1 = min(int(round(t1 * true_sample_fs)), n_samples_1hz)
                hyp_mask[s0:s1] = True

        ref_ann = Annotation(list(rec.seizure_events_sec), true_sample_fs, n_samples_1hz)
        hyp_ann = Annotation(hyp_events, true_sample_fs, n_samples_1hz)

        ss = SampleScoring(ref_ann, hyp_ann, fs=true_sample_fs)
        es = EventScoring(ref_ann, hyp_ann, param=param)
        latencies = _event_detection_latencies(
            rec.seizure_events_sec,
            hyp_events,
            duration_sec=rec.duration_sec,
            event_cfg=event_cfg,
        )

        record_rows.append(
            {
                "subject": rec.subject,
                "recording": rec.name,
                "duration_sec": rec.duration_sec,
                "n_ref_events": len(rec.seizure_events_sec),
                "n_hyp_events": len(hyp_events),
                "sample_tp": int(ss.tp),
                "sample_fp": int(ss.fp),
                "sample_ref_true": int(ss.refTrue),
                "sample_num_samples": int(ss.numSamples),
                "sample_sensitivity": float(ss.sensitivity),
                "sample_precision": float(ss.precision),
                "sample_f1": float(ss.f1),
                "sample_fp_per_24h": float(ss.fpRate),
                "event_tp": int(es.tp),
                "event_fp": int(es.fp),
                "event_ref_true": int(es.refTrue),
                "event_num_samples": int(es.numSamples),
                "event_sensitivity": float(es.sensitivity),
                "event_precision": float(es.precision),
                "event_f1": float(es.f1),
                "event_fp_per_24h": float(es.fpRate),
                "event_latency_sec_mean": _nanmean_or_nan(latencies),
                "event_latency_sec_median": _nanmedian_or_nan(latencies),
                "event_latency_sec_min": float(np.min(latencies)) if latencies else np.nan,
                "event_latencies_sec": latencies,
                "hyp_events": hyp_events,
            }
        )

    record_df = pd.DataFrame(record_rows)
    if record_df.empty:
        empty_metrics = {"sensitivity": np.nan, "precision": np.nan, "f1": np.nan, "fp_per_24h": np.nan}
        return {
            "record_df": record_df,
            "subject_df": pd.DataFrame(),
            "sample_micro": dict(empty_metrics),
            "event_micro": {**empty_metrics, "latency_sec_mean": np.nan, "latency_sec_median": np.nan},
            "sample_macro": dict(empty_metrics),
            "event_macro": {**empty_metrics, "latency_sec_mean": np.nan, "latency_sec_median": np.nan},
        }

    subject_rows: List[Dict[str, Any]] = []
    for subject, g in record_df.groupby("subject", sort=True):
        s_counts = {
            "sample": {
                "tp": int(g["sample_tp"].sum()),
                "fp": int(g["sample_fp"].sum()),
                "ref_true": int(g["sample_ref_true"].sum()),
                "num_samples": int(g["sample_num_samples"].sum()),
            },
            "event": {
                "tp": int(g["event_tp"].sum()),
                "fp": int(g["event_fp"].sum()),
                "ref_true": int(g["event_ref_true"].sum()),
                "num_samples": int(g["event_num_samples"].sum()),
            },
        }
        sm = _metrics_from_counts(**s_counts["sample"], fs=sample_fs)
        em = _metrics_from_counts(**s_counts["event"], fs=10)
        subj_latencies = [float(x) for xs in g["event_latencies_sec"] for x in xs]
        subject_rows.append(
            {
                "subject": subject,
                "n_recordings": int(len(g)),
                "duration_sec": float(g["duration_sec"].sum()),
                "sample_tp": s_counts["sample"]["tp"],
                "sample_fp": s_counts["sample"]["fp"],
                "sample_ref_true": s_counts["sample"]["ref_true"],
                "sample_num_samples": s_counts["sample"]["num_samples"],
                "sample_sensitivity": sm["sensitivity"],
                "sample_precision": sm["precision"],
                "sample_f1": sm["f1"],
                "sample_fp_per_24h": sm["fp_per_24h"],
                "event_tp": s_counts["event"]["tp"],
                "event_fp": s_counts["event"]["fp"],
                "event_ref_true": s_counts["event"]["ref_true"],
                "event_num_samples": s_counts["event"]["num_samples"],
                "event_sensitivity": em["sensitivity"],
                "event_precision": em["precision"],
                "event_f1": em["f1"],
                "event_fp_per_24h": em["fp_per_24h"],
                "event_latency_sec_mean": _nanmean_or_nan(subj_latencies),
                "event_latency_sec_median": _nanmedian_or_nan(subj_latencies),
            }
        )

    subject_df = pd.DataFrame(subject_rows).sort_values("subject").reset_index(drop=True)

    sample_micro = _metrics_from_counts(
        tp=int(record_df["sample_tp"].sum()),
        fp=int(record_df["sample_fp"].sum()),
        ref_true=int(record_df["sample_ref_true"].sum()),
        num_samples=int(record_df["sample_num_samples"].sum()),
        fs=sample_fs,
    )
    all_latencies = [float(x) for xs in record_df["event_latencies_sec"] for x in xs]
    event_micro = _metrics_from_counts(
        tp=int(record_df["event_tp"].sum()),
        fp=int(record_df["event_fp"].sum()),
        ref_true=int(record_df["event_ref_true"].sum()),
        num_samples=int(record_df["event_num_samples"].sum()),
        fs=10,
    )
    event_micro["latency_sec_mean"] = _nanmean_or_nan(all_latencies)
    event_micro["latency_sec_median"] = _nanmedian_or_nan(all_latencies)

    sample_macro = {
        "sensitivity": float(subject_df["sample_sensitivity"].mean()),
        "precision": float(subject_df["sample_precision"].mean()),
        "f1": float(subject_df["sample_f1"].mean()),
        "fp_per_24h": float(subject_df["sample_fp_per_24h"].mean()),
    }
    event_macro = {
        "sensitivity": float(subject_df["event_sensitivity"].mean()),
        "precision": float(subject_df["event_precision"].mean()),
        "f1": float(subject_df["event_f1"].mean()),
        "fp_per_24h": float(subject_df["event_fp_per_24h"].mean()),
        "latency_sec_mean": float(subject_df["event_latency_sec_mean"].mean()),
        "latency_sec_median": float(subject_df["event_latency_sec_median"].mean()),
    }

    return {
        "record_df": record_df,
        "subject_df": subject_df,
        "sample_micro": sample_micro,
        "event_micro": event_micro,
        "sample_macro": sample_macro,
        "event_macro": event_macro,
    }


def _select_fit_records(recordings: Sequence[proc.EEGRecording], normal_only_train: bool) -> List[proc.EEGRecording]:
    recs = proc.sort_recordings(recordings)
    if not normal_only_train:
        return list(recs)
    out = [rec for rec in recs if len(rec.seizure_events_sec) == 0]
    if not out:
        raise ValueError("normal_only_train=True, but no seizure-free recordings were found in the training split.")
    return out


def _split_model_and_calibration_records(
    recordings: Sequence[proc.EEGRecording],
    split_cfg: SplitConfig,
) -> Tuple[List[proc.EEGRecording], List[proc.EEGRecording]]:
    """Chronologically split past normal data into model-fit and calibration blocks."""
    candidates = _select_fit_records(recordings, split_cfg.normal_only_train)
    candidates = proc.sort_recordings(candidates)

    if len(candidates) >= 2:
        n = len(candidates)
        n_calib = max(int(split_cfg.min_calibration_records), int(round(split_cfg.calibration_fraction * n)))
        n_calib = min(max(1, n_calib), n - 1)
        return list(candidates[:-n_calib]), list(candidates[-n_calib:])

    # Fallback: split a single seizure-free recording/chunk into chronological halves.
    rec = candidates[0]
    half = max(rec.duration_sec / 2.0, rec.window_sec)
    chunks = [ch for ch in proc.chunk_recording(rec, chunk_sec=half, min_windows=1) if len(ch.seizure_events_sec) == 0]
    if len(chunks) >= 2:
        return [chunks[0]], chunks[1:]

    if split_cfg.allow_calibration_reuse:
        return [rec], [rec]

    raise ValueError(
        "Could not create a held-out normal calibration block. "
        "Provide more seizure-free history, increase initial_train_hours, or set "
        "SplitConfig(allow_calibration_reuse=True) only for debugging."
    )


def fit_score_model(
    model_factory: Callable[[], Any],
    train_recordings: Sequence[proc.EEGRecording],
    test_recordings: Sequence[proc.EEGRecording],
    *,
    split_cfg: SplitConfig = SplitConfig(),
) -> Dict[str, Any]:
    model_fit_records_raw, calib_records_raw = _split_model_and_calibration_records(train_recordings, split_cfg)

    # Fit scaler only on model-fit normal data.  The held-out calibration block
    # must not influence either the scaler or the anomaly model.
    scaler = proc.fit_scaler(model_fit_records_raw, method=split_cfg.scaler_method)
    model_fit_scaled = proc.transform_recordings(model_fit_records_raw, scaler)
    calib_scaled = proc.transform_recordings(calib_records_raw, scaler)
    train_scaled = proc.transform_recordings(train_recordings, scaler)
    test_scaled = proc.transform_recordings(test_recordings, scaler)

    model = model_factory()
    model.fit(model_fit_scaled, **dict(split_cfg.fit_kwargs))

    model_fit_scores = model.score_recordings(model_fit_scaled, **dict(split_cfg.score_kwargs))
    calib_scores = model.score_recordings(calib_scaled, **dict(split_cfg.score_kwargs))
    train_scores = model.score_recordings(train_scaled, **dict(split_cfg.score_kwargs))
    test_scores = model.score_recordings(test_scaled, **dict(split_cfg.score_kwargs))

    return {
        "model": model,
        "scaler": scaler,
        "model_fit_recordings": model_fit_scaled,
        "calib_recordings": calib_scaled,
        "fit_recordings": model_fit_scaled,       # backward-compatible alias
        "train_recordings": train_scaled,
        "test_recordings": test_scaled,
        "model_fit_scores": model_fit_scores,
        "calib_scores": calib_scores,
        "fit_scores": calib_scores,              # backward-compatible alias for threshold calibration
        "train_scores": train_scores,
        "test_scores": test_scores,
    }




def _resolve_threshold_methods(method: str) -> Tuple[str, ...]:
    method = _canonical_threshold_method(method)
    if method == "all":
        return OPERATIONAL_THRESHOLD_METHODS
    if method == "all_legacy":
        return DISTRIBUTION_THRESHOLD_METHODS
    if method == "all_full":
        return FULL_THRESHOLD_METHODS
    return (method,)


def _is_operational_threshold_method(method: str) -> bool:
    return _canonical_threshold_method(method) in {
        "train_event_rate_upper",
        "train_active_time_upper",
        "train_composite_alarm_upper",
        "bootstrap_event_rate_upper",
        "bootstrap_active_time_upper",
        "bootstrap_composite_alarm_upper",
    }

def evaluate_threshold(
    prepared: Mapping[str, Any],
    threshold_cfg: ThresholdConfig,
    *,
    post_cfg: PostProcessConfig = PostProcessConfig(),
    event_cfg: EventConfig = EventConfig(),
    keep_details: bool = False,
) -> Dict[str, Dict[str, Any]]:
    # Calibrate on held-out normal calibration scores.  ``fit_scores`` remains
    # accepted only for backward compatibility with older prepared dictionaries.
    calib_scores = prepared.get("calib_scores", prepared.get("fit_scores", prepared["train_scores"]))
    calib_recordings = prepared.get("calib_recordings", prepared.get("fit_recordings", prepared["train_recordings"]))

    calib_scores_pp = postprocess_scores(calib_scores, post_cfg)
    test_scores_pp = postprocess_scores(prepared["test_scores"], post_cfg)
    calib_concat = _finite_concat(calib_scores_pp)

    methods = _resolve_threshold_methods(threshold_cfg.method)
    threshold_fit_info: Dict[str, Any] = {}
    ths: Dict[str, float] = {}

    for method in methods:
        method = _canonical_threshold_method(method)
        if method == "event_rate_calibrated_upper":
            th_event, event_grid = fit_event_rate_threshold(
                calib_scores_pp,
                calib_recordings,
                threshold_cfg,
                post_cfg=post_cfg,
                event_cfg=event_cfg,
            )
            ths[method] = th_event
            threshold_fit_info[method] = {"calibration_grid": event_grid}
        elif _is_operational_threshold_method(method):
            th_op, op_grid = _fit_operational_threshold(
                method,
                calib_scores_pp,
                calib_recordings,
                threshold_cfg,
                post_cfg=post_cfg,
                event_cfg=event_cfg,
            )
            ths[method] = th_op
            threshold_fit_info[method] = {"calibration_grid": op_grid}
        else:
            cfg = ThresholdConfig(**{**threshold_cfg.__dict__, "method": method})
            ths[method] = fit_threshold(calib_concat, cfg)

    out_methods: Dict[str, Dict[str, Any]] = {}
    for method_name, threshold in ths.items():
        test_pred = binarize_scores(test_scores_pp, threshold, post_cfg)
        scored = score_predictions(prepared["test_recordings"], test_pred, event_cfg=event_cfg)
        payload: Dict[str, Any] = {
            "threshold": float(threshold),
            "threshold_fit_info": threshold_fit_info.get(method_name, {}),
            **scored,
        }
        if keep_details:
            payload.update({
                "calib_scores_pp": calib_scores_pp,
                "test_scores_pp": test_scores_pp,
                "test_pred": test_pred,
            })
        out_methods[method_name] = payload
        if not keep_details:
            del test_pred
    return out_methods



def fit_score_model_article_open_set(
    model_factory: Callable[[], Any],
    train_recordings: Sequence[proc.EEGRecording],
    test_recordings: Sequence[proc.EEGRecording],
    *,
    article_cfg: ArticleSequentialConfig = ArticleSequentialConfig(),
) -> Dict[str, Any]:
    """Fit/score using the PT-BR article's Open-Set sequential assumption.

    Unlike ``fit_score_model()``, this function does **not** remove ictal
    windows and does **not** create a held-out calibration block.  The scaler,
    model, and threshold calibration scores are all derived from the first
    chronological training recordings.  This mirrors the article protocol and is
    intentionally less strict than the normal-only SzCORE TSCV pipeline.
    """
    train_sorted = proc.sort_recordings(train_recordings)
    test_sorted = proc.sort_recordings(test_recordings)
    if not train_sorted:
        raise ValueError("No training recordings were provided.")
    if not test_sorted:
        raise ValueError("No test recordings were provided.")

    scaler = proc.fit_scaler(train_sorted, method=article_cfg.scaler_method)
    train_scaled = proc.transform_recordings(train_sorted, scaler)
    test_scaled = proc.transform_recordings(test_sorted, scaler)

    model = model_factory()
    model.fit(train_scaled, **dict(article_cfg.fit_kwargs))

    train_scores = model.score_recordings(train_scaled, **dict(article_cfg.score_kwargs))
    test_scores = model.score_recordings(test_scaled, **dict(article_cfg.score_kwargs))

    return {
        "model": model,
        "scaler": scaler,
        "train_recordings": train_scaled,
        "test_recordings": test_scaled,
        "train_scores": train_scores,
        "test_scores": test_scores,
    }


def evaluate_threshold_article_open_set(
    prepared: Mapping[str, Any],
    threshold_cfg: ThresholdConfig,
    *,
    post_cfg: PostProcessConfig = PostProcessConfig(),
    event_cfg: EventConfig = EventConfig(),
    keep_details: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Threshold and score an article-style prepared model with SzCORE metrics.

    Thresholds are fitted on the training scores, not on a held-out normal
    calibration block.  Sample scoring remains a 1 Hz comparison and event
    scoring uses the same SzCORE-style eventization as the rest of this file.
    """
    train_scores_pp = postprocess_scores(prepared["train_scores"], post_cfg)
    test_scores_pp = postprocess_scores(prepared["test_scores"], post_cfg)
    train_concat = _finite_concat(train_scores_pp)

    methods = _resolve_threshold_methods(threshold_cfg.method)
    threshold_fit_info: Dict[str, Any] = {}
    ths: Dict[str, float] = {}
    for method in methods:
        method = _canonical_threshold_method(method)
        if _is_operational_threshold_method(method):
            th_op, op_grid = _fit_operational_threshold(
                method,
                train_scores_pp,
                prepared["train_recordings"],
                threshold_cfg,
                post_cfg=post_cfg,
                event_cfg=event_cfg,
            )
            ths[method] = th_op
            threshold_fit_info[method] = {"calibration_grid": op_grid}
        else:
            cfg = ThresholdConfig(**{**threshold_cfg.__dict__, "method": method})
            ths[method] = fit_threshold(train_concat, cfg)

    out_methods: Dict[str, Dict[str, Any]] = {}
    for method_name, threshold in ths.items():
        test_pred = binarize_scores(test_scores_pp, float(threshold), post_cfg)
        scored = score_predictions(prepared["test_recordings"], test_pred, event_cfg=event_cfg)
        payload: Dict[str, Any] = {
            "threshold": float(threshold),
            "threshold_fit_info": threshold_fit_info.get(method_name, {}),
            **scored,
        }
        if keep_details:
            payload.update({
                "train_scores_pp": train_scores_pp,
                "test_scores_pp": test_scores_pp,
                "test_pred": test_pred,
            })
        out_methods[method_name] = payload
        if not keep_details:
            del test_pred
    return out_methods


def run_article_open_set_sequential(
    recordings: Sequence[proc.EEGRecording],
    model_factory: Callable[[], Any],
    *,
    article_cfg: ArticleSequentialConfig = ArticleSequentialConfig(),
    threshold_cfg: ThresholdConfig = ThresholdConfig(method="all"),
    post_cfg: PostProcessConfig = PostProcessConfig(),
    event_cfg: EventConfig = EventConfig(),
    min_subject_recordings: Optional[int] = None,
    min_subject_seizures: int = 1,
    require_future_test_seizure: bool = False,
    keep_details: bool = False,
) -> Dict[str, Any]:
    """Run the PT-BR article's sequential split, scored with SzCORE metrics.

    For each subject:

    * train on the first ``article_cfg.n_train_files`` chronological EDF/BIDS
      recordings;
    * test on all later recordings from the same subject;
    * fit thresholds on training scores, including the article's 98th
      percentile rule as one operating point;
    * report sample-based and event-based SzCORE-compatible metrics.

    This is a personalized protocol.  Do not merge its tables with
    subject-independent repeated grouped Monte Carlo results.
    """
    n_train_files = int(article_cfg.n_train_files)
    if n_train_files < 1:
        raise ValueError("article_cfg.n_train_files must be >= 1.")
    if min_subject_recordings is None:
        min_subject_recordings = n_train_files + 1

    by_subject = proc.group_by_subject(recordings)
    subject_rows: List[Dict[str, Any]] = []
    skipped_rows: List[Dict[str, Any]] = []
    details: List[Dict[str, Any]] = []

    for subject, recs in tqdm(sorted(by_subject.items()), desc="Subjects"):
        sorted_recs = proc.sort_recordings(recs)
        n_subject_seizures = proc.count_seizures(sorted_recs)
        subject_duration_h = proc.total_duration_hours(sorted_recs)

        if len(sorted_recs) < int(min_subject_recordings):
            skipped_rows.append({
                "subject": subject,
                "reason": "too_few_recordings",
                "n_recordings": int(len(sorted_recs)),
                "n_subject_seizures": int(n_subject_seizures),
                "subject_duration_hours": float(subject_duration_h),
            })
            continue
        if n_subject_seizures < int(min_subject_seizures):
            skipped_rows.append({
                "subject": subject,
                "reason": "too_few_seizures",
                "n_recordings": int(len(sorted_recs)),
                "n_subject_seizures": int(n_subject_seizures),
                "subject_duration_hours": float(subject_duration_h),
            })
            continue

        train_recs = sorted_recs[:n_train_files]
        test_recs = sorted_recs[n_train_files:]
        if not test_recs:
            skipped_rows.append({
                "subject": subject,
                "reason": "no_future_test_recordings",
                "n_recordings": int(len(sorted_recs)),
                "n_subject_seizures": int(n_subject_seizures),
                "subject_duration_hours": float(subject_duration_h),
            })
            continue
        if require_future_test_seizure and proc.count_seizures(test_recs) == 0:
            skipped_rows.append({
                "subject": subject,
                "reason": "future_test_has_no_seizure",
                "n_recordings": int(len(sorted_recs)),
                "n_subject_seizures": int(n_subject_seizures),
                "subject_duration_hours": float(subject_duration_h),
            })
            continue

        try:
            prepared = fit_score_model_article_open_set(
                model_factory,
                train_recs,
                test_recs,
                article_cfg=article_cfg,
            )
            out_methods = evaluate_threshold_article_open_set(
                prepared,
                threshold_cfg,
                post_cfg=post_cfg,
                event_cfg=event_cfg,
                keep_details=keep_details,
            )
        except ValueError as exc:
            skipped_rows.append({
                "subject": subject,
                "reason": f"fit_or_threshold_failed: {exc}",
                "n_recordings": int(len(sorted_recs)),
                "n_subject_seizures": int(n_subject_seizures),
                "subject_duration_hours": float(subject_duration_h),
            })
            continue

        for method_name, out in out_methods.items():
            subject_rows.append({
                "subject": subject,
                "method": method_name,
                "split_mode": "article_open_set_first_n_files",
                "n_train_files": int(n_train_files),
                "n_train_recordings": int(len(train_recs)),
                "n_test_recordings": int(len(test_recs)),
                "n_train_seizures": int(proc.count_seizures(train_recs)),
                "n_test_seizures": int(proc.count_seizures(test_recs)),
                "train_duration_hours": float(proc.total_duration_hours(train_recs)),
                "test_duration_hours": float(proc.total_duration_hours(test_recs)),
                "threshold": float(out["threshold"]),
                "sample_sensitivity": out["sample_micro"]["sensitivity"],
                "sample_precision": out["sample_micro"]["precision"],
                "sample_f1": out["sample_micro"]["f1"],
                "sample_fp_per_24h": out["sample_micro"]["fp_per_24h"],
                "event_sensitivity": out["event_micro"]["sensitivity"],
                "event_precision": out["event_micro"]["precision"],
                "event_f1": out["event_micro"]["f1"],
                "event_fp_per_24h": out["event_micro"]["fp_per_24h"],
                "event_latency_sec_mean": out["event_micro"].get("latency_sec_mean", np.nan),
                "event_latency_sec_median": out["event_micro"].get("latency_sec_median", np.nan),
                "event_ref_true": int(out["record_df"]["event_ref_true"].sum()) if not out["record_df"].empty else 0,
                "event_tp": int(out["record_df"]["event_tp"].sum()) if not out["record_df"].empty else 0,
                "event_fp": int(out["record_df"]["event_fp"].sum()) if not out["record_df"].empty else 0,
                "sample_ref_true": int(out["record_df"]["sample_ref_true"].sum()) if not out["record_df"].empty else 0,
                "sample_tp": int(out["record_df"]["sample_tp"].sum()) if not out["record_df"].empty else 0,
                "sample_fp": int(out["record_df"]["sample_fp"].sum()) if not out["record_df"].empty else 0,
                "sample_micro_f1": out["sample_micro"]["f1"],
                "event_micro_f1": out["event_micro"]["f1"],
            })
        if keep_details:
            details.append({"subject": subject, **out_methods})

        del prepared, out_methods
        _clear_runtime_memory()

    subject_cols = [
        "subject", "method", "split_mode", "n_train_files",
        "n_train_recordings", "n_test_recordings", "n_train_seizures", "n_test_seizures",
        "train_duration_hours", "test_duration_hours", "threshold",
        "event_sensitivity", "event_precision", "event_f1", "event_fp_per_24h",
        "event_latency_sec_mean", "event_latency_sec_median", "event_ref_true", "event_tp", "event_fp",
        "sample_ref_true", "sample_tp", "sample_fp", "sample_sensitivity", "sample_precision",
        "sample_f1", "sample_fp_per_24h", "sample_micro_f1", "event_micro_f1",
    ]
    subject_df = pd.DataFrame(subject_rows, columns=subject_cols)
    if not subject_df.empty:
        subject_df = subject_df.sort_values(["method", "subject"]).reset_index(drop=True)

    skipped_df = pd.DataFrame(skipped_rows)
    summary_df = _build_metric_summary(subject_df, metrics=SUMMARY_METRICS, group_col="method")

    return {
        "protocol": "article_open_set_sequential_first_n_files_szcore_metrics",
        "subject_df": subject_df,
        "skipped_df": skipped_df,
        "summary_df": summary_df,
        "details": details,
    }

def _result_row(method_name: str, out: Mapping[str, Any], extra: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "method": method_name,
        "threshold": float(out["threshold"]),
        "event_sensitivity": out["event_macro"]["sensitivity"],
        "event_precision": out["event_macro"]["precision"],
        "event_f1": out["event_macro"]["f1"],
        "event_fp_per_24h": out["event_macro"]["fp_per_24h"],
        "event_latency_sec_mean": out["event_macro"].get("latency_sec_mean", np.nan),
        "event_latency_sec_median": out["event_macro"].get("latency_sec_median", np.nan),
        "sample_sensitivity": out["sample_macro"]["sensitivity"],
        "sample_precision": out["sample_macro"]["precision"],
        "sample_f1": out["sample_macro"]["f1"],
        "sample_fp_per_24h": out["sample_macro"]["fp_per_24h"],
        "sample_micro_f1": out["sample_micro"]["f1"],
        "event_micro_f1": out["event_micro"]["f1"],
        "n_subjects": int(out["subject_df"].shape[0]),
        "n_recordings": int(out["record_df"].shape[0]),
        "event_ref_true": int(out["record_df"]["event_ref_true"].sum()) if "event_ref_true" in out["record_df"] else 0,
        "event_tp": int(out["record_df"]["event_tp"].sum()) if "event_tp" in out["record_df"] else 0,
        "event_fp": int(out["record_df"]["event_fp"].sum()) if "event_fp" in out["record_df"] else 0,
        "sample_ref_true": int(out["record_df"]["sample_ref_true"].sum()) if "sample_ref_true" in out["record_df"] else 0,
        "sample_tp": int(out["record_df"]["sample_tp"].sum()) if "sample_tp" in out["record_df"] else 0,
        "sample_fp": int(out["record_df"]["sample_fp"].sum()) if "sample_fp" in out["record_df"] else 0,
    }
    if extra:
        row.update(dict(extra))
    return row


def evaluate_threshold_family(
    prepared: Mapping[str, Any],
    threshold_cfgs: Sequence[ThresholdConfig],
    *,
    post_cfg: PostProcessConfig = PostProcessConfig(),
    event_cfg: EventConfig = EventConfig(),
    keep_details: bool = False,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    details: Dict[str, Dict[str, Any]] = {}

    for cfg in threshold_cfgs:
        out_methods = evaluate_threshold(prepared, cfg, post_cfg=post_cfg, event_cfg=event_cfg, keep_details=keep_details)
        for method_name, out in out_methods.items():
            if keep_details:
                details[method_name] = out
            rows.append(_result_row(method_name, out))

    results_df = pd.DataFrame(rows)
    if not results_df.empty:
        results_df = results_df.sort_values(
            ["event_fp_per_24h", "event_sensitivity", "event_latency_sec_median"],
            ascending=[True, False, True],
        ).reset_index(drop=True)
    return {
        "results_df": results_df,
        "details_by_method": details,
    }


def run_repeated_group_split(
    recordings: Sequence[proc.EEGRecording],
    model_factory: Callable[[], Any],
    *,
    n_repeats: int = 50,
    test_size: float = 0.2,
    threshold_cfg: ThresholdConfig = ThresholdConfig(),
    post_cfg: PostProcessConfig = PostProcessConfig(),
    event_cfg: EventConfig = EventConfig(),
    split_cfg: SplitConfig = SplitConfig(),
    seed: int = 42,
    require_test_seizure: bool = True,
    keep_details: bool = False,
) -> Dict[str, Any]:
    by_subject = proc.group_by_subject(recordings)
    subjects = np.array(sorted(by_subject.keys()))
    n_subjects = len(subjects)
    if n_subjects < 2:
        raise ValueError("At least two subjects are required.")

    n_test = max(1, int(round(test_size * n_subjects)))
    rng = np.random.default_rng(seed)

    split_rows: List[Dict[str, Any]] = []
    details: List[Dict[str, Any]] = []

    for rep in range(n_repeats):
        for _ in range(1000):
            test_subjects = set(rng.choice(subjects, size=n_test, replace=False).tolist())
            train_subjects = [s for s in subjects if s not in test_subjects]
            train_recs = [rec for s in train_subjects for rec in by_subject[s]]
            test_recs = [rec for s in sorted(test_subjects) for rec in by_subject[s]]
            if not require_test_seizure or proc.count_seizures(test_recs) > 0:
                break
        else:
            raise RuntimeError("Could not sample a valid test split with seizures.")

        prepared = fit_score_model(model_factory, train_recs, test_recs, split_cfg=split_cfg)
        out_methods = evaluate_threshold(prepared, threshold_cfg, post_cfg=post_cfg, event_cfg=event_cfg, keep_details=keep_details)
        for method_name, out in out_methods.items():
            if keep_details:
                details.append({
                    "repeat": rep,
                    "method": method_name,
                    "train_subjects": sorted(train_subjects),
                    "test_subjects": sorted(test_subjects),
                    **out,
                })
            split_rows.append(
                {
                    "repeat": rep,
                    "method": method_name,
                    "n_train_subjects": len(train_subjects),
                    "n_test_subjects": len(test_subjects),
                    "threshold": float(out["threshold"]),
                    "sample_sensitivity": out["sample_macro"]["sensitivity"],
                    "sample_precision": out["sample_macro"]["precision"],
                    "sample_f1": out["sample_macro"]["f1"],
                    "sample_fp_per_24h": out["sample_macro"]["fp_per_24h"],
                    "event_sensitivity": out["event_macro"]["sensitivity"],
                    "event_precision": out["event_macro"]["precision"],
                    "event_f1": out["event_macro"]["f1"],
                    "event_fp_per_24h": out["event_macro"]["fp_per_24h"],
                    "event_latency_sec_mean": out["event_macro"].get("latency_sec_mean", np.nan),
                    "event_latency_sec_median": out["event_macro"].get("latency_sec_median", np.nan),
                    "sample_micro_f1": out["sample_micro"]["f1"],
                    "event_micro_f1": out["event_micro"]["f1"],
                }
            )
        del prepared, out_methods
        _clear_runtime_memory()

    per_split_df = pd.DataFrame(split_rows)
    summary_df = _build_metric_summary(per_split_df, metrics=SUMMARY_METRICS, group_col="method")

    return {
        "per_split_df": per_split_df,
        "summary_df": summary_df,
        "details": details,
    }


def _aggregate_record_df_counts(record_df: pd.DataFrame) -> Dict[str, Any]:
    """Aggregate SzCORE sample/event counts over appended test chunks."""
    if record_df is None or record_df.empty:
        return {
            "sample_sensitivity": np.nan,
            "sample_precision": np.nan,
            "sample_f1": np.nan,
            "sample_fp_per_24h": np.nan,
            "event_sensitivity": np.nan,
            "event_precision": np.nan,
            "event_f1": np.nan,
            "event_fp_per_24h": np.nan,
            "event_latency_sec_mean": np.nan,
            "event_latency_sec_median": np.nan,
            "sample_micro_f1": np.nan,
            "event_micro_f1": np.nan,
            "sample_ref_true": 0,
            "sample_tp": 0,
            "sample_fp": 0,
            "event_ref_true": 0,
            "event_tp": 0,
            "event_fp": 0,
            "sample_num_samples": 0,
            "event_num_samples": 0,
        }

    s_counts = {
        "tp": int(record_df["sample_tp"].sum()),
        "fp": int(record_df["sample_fp"].sum()),
        "ref_true": int(record_df["sample_ref_true"].sum()),
        "num_samples": int(record_df["sample_num_samples"].sum()),
    }
    e_counts = {
        "tp": int(record_df["event_tp"].sum()),
        "fp": int(record_df["event_fp"].sum()),
        "ref_true": int(record_df["event_ref_true"].sum()),
        "num_samples": int(record_df["event_num_samples"].sum()),
    }
    sm = _metrics_from_counts(**s_counts, fs=1)
    em = _metrics_from_counts(**e_counts, fs=10)
    latencies = [float(x) for xs in record_df.get("event_latencies_sec", pd.Series(dtype=object)) for x in xs]
    return {
        "sample_sensitivity": sm["sensitivity"],
        "sample_precision": sm["precision"],
        "sample_f1": sm["f1"],
        "sample_fp_per_24h": sm["fp_per_24h"],
        "event_sensitivity": em["sensitivity"],
        "event_precision": em["precision"],
        "event_f1": em["f1"],
        "event_fp_per_24h": em["fp_per_24h"],
        "event_latency_sec_mean": _nanmean_or_nan(latencies),
        "event_latency_sec_median": _nanmedian_or_nan(latencies),
        "sample_micro_f1": sm["f1"],
        "event_micro_f1": em["f1"],
        "sample_ref_true": s_counts["ref_true"],
        "sample_tp": s_counts["tp"],
        "sample_fp": s_counts["fp"],
        "event_ref_true": e_counts["ref_true"],
        "event_tp": e_counts["tp"],
        "event_fp": e_counts["fp"],
        "sample_num_samples": s_counts["num_samples"],
        "event_num_samples": e_counts["num_samples"],
    }


def _szcore_start_fold_index(
    chunks: Sequence[proc.EEGRecording],
    *,
    initial_train_hours: float,
    require_seen_seizure_in_train: bool,
) -> Optional[int]:
    """Return the first test index after the initial SzCORE training history."""
    cumulative_hours = 0.0
    cumulative_seizures = 0
    for idx, ch in enumerate(chunks):
        cumulative_hours += float(ch.duration_sec) / 3600.0
        cumulative_seizures += len(ch.seizure_events_sec)
        if cumulative_hours >= float(initial_train_hours) and (
            not require_seen_seizure_in_train or cumulative_seizures >= 1
        ):
            return idx + 1
    return None


def run_personalized_tscv(
    recordings: Sequence[proc.EEGRecording],
    model_factory: Callable[[], Any],
    *,
    initial_train_hours: float = 5.0,
    test_hours: float = 1.0,
    variable_train: bool = True,
    fixed_train_hours: Optional[float] = None,
    min_subject_seizures: int = 3,
    min_subject_duration_hours: float = 1.5,
    max_test_folds: Optional[int] = None,
    threshold_cfg: ThresholdConfig = ThresholdConfig(),
    post_cfg: PostProcessConfig = PostProcessConfig(),
    event_cfg: EventConfig = EventConfig(),
    split_cfg: SplitConfig = SplitConfig(),
    require_seen_seizure_in_train: bool = True,
) -> Dict[str, Any]:
    """SzCORE-style personalized time-series cross-validation.

    This follows the SzCORE personalized benchmark as closely as possible while
    allowing one-class/normal-only model fitting:

    * subject data are split chronologically into ``test_hours`` epochs;
    * default ``test_hours=1`` implements the SzCORE one-hour test epoch;
    * the initial training history must contain at least ``initial_train_hours``
      and, by default, at least one previous seizure;
    * each fold tests the next epoch, including seizure-free epochs;
    * model/scaler/threshold estimation uses only past data;
    * with ``split_cfg.normal_only_train=True``, ictal windows are removed from
      the past training pool before fitting the scaler, one-class model, and
      held-out threshold calibration.

    The final subject metric is computed after appending all one-hour test
    epochs for that subject.  The dataset-level summary is then the mean/std of
    subject metrics, matching the SzCORE reporting principle.
    """
    if test_hours <= 0:
        raise ValueError("test_hours must be positive.")
    if not variable_train and fixed_train_hours is None:
        raise ValueError("fixed_train_hours must be set when variable_train=False")

    by_subject = proc.group_by_subject(recordings)
    fold_rows: List[Dict[str, Any]] = []
    skipped_rows: List[Dict[str, Any]] = []
    details: List[Dict[str, Any]] = []
    record_dfs_by_subject_method: Dict[Tuple[str, str], List[pd.DataFrame]] = {}
    thresholds_by_subject_method: Dict[Tuple[str, str], List[float]] = {}

    for subject, recs in tqdm(sorted(by_subject.items()), desc="Subjects"):
        n_subject_seizures = proc.count_seizures(recs)
        subject_duration_h = proc.total_duration_hours(recs)
        if n_subject_seizures < min_subject_seizures:
            skipped_rows.append({
                "subject": subject,
                "test_fold_idx": np.nan,
                "reason": "subject_has_too_few_seizures",
                "n_subject_seizures": int(n_subject_seizures),
                "subject_duration_hours": float(subject_duration_h),
            })
            continue
        if subject_duration_h < min_subject_duration_hours:
            skipped_rows.append({
                "subject": subject,
                "test_fold_idx": np.nan,
                "reason": "subject_has_too_little_duration",
                "n_subject_seizures": int(n_subject_seizures),
                "subject_duration_hours": float(subject_duration_h),
            })
            continue

        chunks = proc.chunk_subject_recordings(
            recs,
            chunk_sec=3600.0 * float(test_hours),
            min_windows=1,
        )
        if not chunks:
            skipped_rows.append({
                "subject": subject,
                "test_fold_idx": np.nan,
                "reason": "no_chunks_created",
                "n_subject_seizures": int(n_subject_seizures),
                "subject_duration_hours": float(subject_duration_h),
            })
            continue

        start_fold = _szcore_start_fold_index(
            chunks,
            initial_train_hours=initial_train_hours,
            require_seen_seizure_in_train=require_seen_seizure_in_train,
        )
        if start_fold is None or start_fold >= len(chunks):
            skipped_rows.append({
                "subject": subject,
                "test_fold_idx": np.nan,
                "reason": "no_test_fold_after_initial_training_history",
                "n_subject_seizures": int(n_subject_seizures),
                "subject_duration_hours": float(subject_duration_h),
            })
            continue

        n_evaluated_folds = 0
        for test_idx in tqdm(range(start_fold, len(chunks)), desc=f"{subject} Folds", leave=False):
            if max_test_folds is not None and n_evaluated_folds >= max_test_folds:
                break

            if variable_train:
                train_pool = list(chunks[:test_idx])
            else:
                train_pool = _take_recent_history_by_hours(chunks[:test_idx], hours=fixed_train_hours)
            test_pool = [chunks[test_idx]]

            try:
                prepared = fit_score_model(model_factory, train_pool, test_pool, split_cfg=split_cfg)
                out_methods = evaluate_threshold(prepared, threshold_cfg, post_cfg=post_cfg, event_cfg=event_cfg)
            except ValueError as exc:
                skipped_rows.append({
                    "subject": subject,
                    "test_fold_idx": int(test_idx),
                    "reason": f"fit_or_threshold_failed: {exc}",
                    "n_subject_seizures": int(n_subject_seizures),
                    "subject_duration_hours": float(subject_duration_h),
                })
                continue

            for method_name, out in out_methods.items():
                key = (subject, method_name)
                record_dfs_by_subject_method.setdefault(key, []).append(out["record_df"])
                thresholds_by_subject_method.setdefault(key, []).append(float(out["threshold"]))
                fold_rows.append(
                    {
                        "subject": subject,
                        "method": method_name,
                        "split_mode": "szcore_personalized_1h_tscv_normal_only" if split_cfg.normal_only_train else "szcore_personalized_1h_tscv",
                        "test_fold_idx": int(test_idx),
                        "threshold": float(out["threshold"]),
                        "n_train_chunks": int(len(train_pool)),
                        "train_duration_hours": float(proc.total_duration_hours(train_pool)),
                        "n_train_seizures": int(proc.count_seizures(train_pool)),
                        "n_test_recordings": int(len(test_pool)),
                        "n_test_seizures": int(proc.count_seizures(test_pool)),
                        "test_duration_hours": float(proc.total_duration_hours(test_pool)),
                        "test_recording": test_pool[0].name,
                        "sample_sensitivity": out["sample_macro"]["sensitivity"],
                        "sample_precision": out["sample_macro"]["precision"],
                        "sample_f1": out["sample_macro"]["f1"],
                        "sample_fp_per_24h": out["sample_macro"]["fp_per_24h"],
                        "event_sensitivity": out["event_macro"]["sensitivity"],
                        "event_precision": out["event_macro"]["precision"],
                        "event_f1": out["event_macro"]["f1"],
                        "event_fp_per_24h": out["event_macro"]["fp_per_24h"],
                        "event_latency_sec_mean": out["event_macro"].get("latency_sec_mean", np.nan),
                        "event_latency_sec_median": out["event_macro"].get("latency_sec_median", np.nan),
                        "event_ref_true": int(out["record_df"]["event_ref_true"].sum()),
                        "event_tp": int(out["record_df"]["event_tp"].sum()),
                        "event_fp": int(out["record_df"]["event_fp"].sum()),
                        "sample_ref_true": int(out["record_df"]["sample_ref_true"].sum()),
                        "sample_tp": int(out["record_df"]["sample_tp"].sum()),
                        "sample_fp": int(out["record_df"]["sample_fp"].sum()),
                        "sample_micro_f1": out["sample_micro"]["f1"],
                        "event_micro_f1": out["event_micro"]["f1"],
                    }
                )
            details.append({
                "subject": subject,
                "test_fold_idx": int(test_idx),
                "test_recording": test_pool[0].name,
                **{m: v for m, v in out_methods.items()},
            })

    fold_cols = [
        "subject", "method", "split_mode", "test_fold_idx", "test_recording", "threshold",
        "n_train_chunks", "train_duration_hours", "n_train_seizures",
        "n_test_recordings", "n_test_seizures", "test_duration_hours",
        "event_sensitivity", "event_precision", "event_f1", "event_fp_per_24h",
        "event_latency_sec_mean", "event_latency_sec_median",
        "event_ref_true", "event_tp", "event_fp",
        "sample_ref_true", "sample_tp", "sample_fp",
        "sample_sensitivity", "sample_precision", "sample_f1", "sample_fp_per_24h",
        "sample_micro_f1", "event_micro_f1",
    ]
    fold_df = pd.DataFrame(fold_rows, columns=fold_cols)

    subject_rows: List[Dict[str, Any]] = []
    for (subject, method_name), dfs in sorted(record_dfs_by_subject_method.items()):
        record_df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
        agg = _aggregate_record_df_counts(record_df)
        subj_folds = fold_df[(fold_df["subject"] == subject) & (fold_df["method"] == method_name)] if not fold_df.empty else pd.DataFrame()
        subject_rows.append({
            "subject": subject,
            "method": method_name,
            "n_folds": int(len(dfs)),
            "n_seizure_folds": int(np.sum(subj_folds.get("n_test_seizures", pd.Series(dtype=float)).to_numpy(dtype=float) > 0)) if not subj_folds.empty else 0,
            "n_skipped_folds": int(sum(1 for r in skipped_rows if r.get("subject") == subject and isinstance(r.get("test_fold_idx"), (int, np.integer)))),
            "mean_threshold": float(np.mean(thresholds_by_subject_method[(subject, method_name)])),
            "std_threshold": float(np.std(thresholds_by_subject_method[(subject, method_name)], ddof=1)) if len(thresholds_by_subject_method[(subject, method_name)]) > 1 else np.nan,
            "test_duration_hours": float(record_df["duration_sec"].sum() / 3600.0) if not record_df.empty and "duration_sec" in record_df else np.nan,
            **agg,
        })

    subject_cols = [
        "subject", "method", "n_folds", "n_seizure_folds", "n_skipped_folds",
        "mean_threshold", "std_threshold", "test_duration_hours",
        "event_sensitivity", "event_precision", "event_f1", "event_fp_per_24h",
        "event_latency_sec_mean", "event_latency_sec_median",
        "event_ref_true", "event_tp", "event_fp",
        "sample_ref_true", "sample_tp", "sample_fp",
        "sample_sensitivity", "sample_precision", "sample_f1", "sample_fp_per_24h",
        "sample_micro_f1", "event_micro_f1",
    ]
    subject_df = pd.DataFrame(subject_rows, columns=subject_cols)
    if not subject_df.empty:
        subject_df = subject_df.sort_values(["subject", "method"]).reset_index(drop=True)

    skipped_df = pd.DataFrame(skipped_rows)
    summary_df = _build_metric_summary(subject_df, metrics=SUMMARY_METRICS, group_col="method")

    return {
        "protocol": "szcore_personalized_tscv_normal_only" if split_cfg.normal_only_train else "szcore_personalized_tscv",
        "subject_df": subject_df,
        "fold_df": fold_df,
        "skipped_df": skipped_df,
        "summary_df": summary_df,
        "details": details,
    }


def run_personalized_szcore_tscv_normal_only(
    recordings: Sequence[proc.EEGRecording],
    model_factory: Callable[[], Any],
    **kwargs: Any,
) -> Dict[str, Any]:
    """Convenience wrapper for the main normal-only SzCORE-style protocol."""
    split_cfg = kwargs.pop("split_cfg", SplitConfig())
    if not split_cfg.normal_only_train:
        split_cfg = SplitConfig(**{**split_cfg.__dict__, "normal_only_train": True})
    kwargs.setdefault("initial_train_hours", 5.0)
    kwargs.setdefault("test_hours", 1.0)
    kwargs.setdefault("variable_train", True)
    kwargs.setdefault("min_subject_seizures", 3)
    kwargs.setdefault("min_subject_duration_hours", 1.5)
    kwargs.setdefault("require_seen_seizure_in_train", True)
    return run_personalized_tscv(
        recordings,
        model_factory,
        split_cfg=split_cfg,
        **kwargs,
    )


def run_voting_ensemble_tscv(
    model_configs: Sequence[Tuple[Sequence[proc.EEGRecording], Callable[[], Any]]],
    *,
    initial_train_hours: float = 5.0,
    test_hours: float = 1.0,
    variable_train: bool = True,
    fixed_train_hours: Optional[float] = None,
    min_subject_seizures: int = 3,
    min_subject_duration_hours: float = 1.5,
    max_test_folds: Optional[int] = None,
    threshold_cfg: ThresholdConfig = ThresholdConfig(),
    post_cfg: PostProcessConfig = PostProcessConfig(),
    event_cfg: EventConfig = EventConfig(),
    split_cfg: SplitConfig = SplitConfig(),
    require_seen_seizure_in_train: bool = False,
) -> Dict[str, Any]:
    if not model_configs:
        raise ValueError("model_configs cannot be empty")

    ref_recs = model_configs[0][0]
    by_subject = proc.group_by_subject(ref_recs)

    configs_by_subj = []
    for recs, factory in model_configs:
        configs_by_subj.append((proc.group_by_subject(recs), factory))

    subject_rows: List[Dict[str, Any]] = []
    subject_details: Dict[str, Any] = {}

    for subject, ref_subj_recs in tqdm(by_subject.items(), desc="Subjects"):
        if proc.count_seizures(ref_subj_recs) < min_subject_seizures:
            continue
        if proc.total_duration_hours(ref_subj_recs) < min_subject_duration_hours:
            continue

        chunks = proc.chunk_subject_recordings(ref_subj_recs, chunk_sec=3600.0 * test_hours, min_windows=1)
        if not chunks:
            continue

        cumulative_hours = 0.0
        cumulative_seizures = 0
        start_fold = None
        for idx, ch in enumerate(chunks):
            cumulative_hours += ch.duration_sec / 3600.0
            cumulative_seizures += len(ch.seizure_events_sec)
            if cumulative_hours >= initial_train_hours and (not require_seen_seizure_in_train or cumulative_seizures >= 1):
                start_fold = idx + 1
                break
        if start_fold is None or start_fold >= len(chunks):
            continue

        fold_record_dfs: List[pd.DataFrame] = []
        all_test_preds_ens: Dict[str, np.ndarray] = {}
        skipped = 0

        n_evaluated_folds = 0
        for test_idx in tqdm(range(start_fold, len(chunks)), desc=f"{subject} Folds", leave=False):
            if max_test_folds is not None and n_evaluated_folds >= max_test_folds:
                break

            if variable_train:
                train_idx_start = 0
            else:
                if fixed_train_hours is None:
                    raise ValueError("fixed_train_hours must be set when variable_train=False")
                back = int(np.ceil(fixed_train_hours / test_hours))
                train_idx_start = max(0, test_idx - back)

            try:
                all_test_preds = []
                test_pool_ref = None

                for subj_dict, factory in configs_by_subj:
                    recs = subj_dict[subject]
                    c_chunks = proc.chunk_subject_recordings(recs, chunk_sec=3600.0 * test_hours, min_windows=1)

                    train_pool = c_chunks[train_idx_start:test_idx]
                    test_pool = [c_chunks[test_idx]]

                    if test_pool_ref is None:
                        test_pool_ref = test_pool

                    prepared = fit_score_model(factory, train_pool, test_pool, split_cfg=split_cfg)
                    out_methods = evaluate_threshold(prepared, threshold_cfg, post_cfg=post_cfg, event_cfg=event_cfg)

                    # For ensemble: prefer clinically calibrated FAR, then empirical upper, else first method.
                    if "event_rate_calibrated_upper" in out_methods:
                        m_key = "event_rate_calibrated_upper"
                    elif "empirical_upper" in out_methods:
                        m_key = "empirical_upper"
                    elif "quantile" in out_methods:  # legacy alias
                        m_key = "quantile"
                    else:
                        m_key = list(out_methods.keys())[0]
                    all_test_preds.append(out_methods[m_key]["test_pred"])

                # Majority vote across models
                threshold_vote = len(model_configs) // 2 + 1
                test_recs = test_pool_ref  # list of EEGRecording chunks

                ens_pred: Dict[str, np.ndarray] = {}
                for rec in test_recs:
                    votes = sum(
                        np.asarray(preds_dict[rec.name], dtype=np.int64)
                        for preds_dict in all_test_preds
                    )
                    ens_pred[rec.name] = (votes >= threshold_vote).astype(np.int64)
                    all_test_preds_ens[rec.name] = ens_pred[rec.name]

                # Score ensemble predictions using standard score_predictions()
                scored = score_predictions(test_recs, ens_pred, event_cfg=event_cfg)
                fold_record_dfs.append(scored["record_df"])

            except ValueError:
                skipped += 1
                continue

        if not fold_record_dfs:
            continue

        record_df = pd.concat(fold_record_dfs, ignore_index=True)
        s_counts = {
            "sample": {
                "tp": int(record_df["sample_tp"].sum()),
                "fp": int(record_df["sample_fp"].sum()),
                "ref_true": int(record_df["sample_ref_true"].sum()),
                "num_samples": int(record_df["sample_num_samples"].sum()),
            },
            "event": {
                "tp": int(record_df["event_tp"].sum()),
                "fp": int(record_df["event_fp"].sum()),
                "ref_true": int(record_df["event_ref_true"].sum()),
                "num_samples": int(record_df["event_num_samples"].sum()),
            },
        }
        sm = _metrics_from_counts(**s_counts["sample"], fs=1)
        em = _metrics_from_counts(**s_counts["event"], fs=10)
        latencies = [float(x) for xs in record_df.get("event_latencies_sec", pd.Series(dtype=object)) for x in xs]
        row = {
            "subject": subject,
            "n_folds": int(len(fold_record_dfs)),
            "n_skipped_folds": int(skipped),
            "sample_sensitivity": sm["sensitivity"],
            "sample_precision": sm["precision"],
            "sample_f1": sm["f1"],
            "sample_fp_per_24h": sm["fp_per_24h"],
            "event_sensitivity": em["sensitivity"],
            "event_precision": em["precision"],
            "event_f1": em["f1"],
            "event_fp_per_24h": em["fp_per_24h"],
            "event_latency_sec_mean": _nanmean_or_nan(latencies),
            "event_latency_sec_median": _nanmedian_or_nan(latencies),
            "sample_micro_f1": sm["f1"],
            "event_micro_f1": em["f1"],
        }
        subject_rows.append(row)
        subject_details[subject] = {
            "record_df": record_df,
            "test_pred": all_test_preds_ens,
        }

    subject_df = pd.DataFrame(subject_rows).sort_values("subject").reset_index(drop=True)
    if subject_df.empty:
        return {"subject_df": subject_df, "summary_df": pd.DataFrame(), "details": subject_details}

    summary_df = _build_metric_summary(subject_df, metrics=SUMMARY_METRICS, group_col=None)

    return {
        "subject_df": subject_df,
        "summary_df": summary_df,
        "details": subject_details,
    }



def run_personalized_tscv_all_seizure_folds(
    recordings: Sequence[proc.EEGRecording],
    model_factory: Callable[[], Any],
    *,
    initial_train_hours: float = 5.0,
    test_hours: float = 4.0,
    variable_train: bool = True,
    fixed_train_hours: Optional[float] = None,
    min_subject_seizures: int = 2,
    min_subject_duration_hours: float = 1.5,
    require_seen_seizure_in_train: bool = False,
    max_folds_per_subject: Optional[int] = None,
    threshold_cfg: ThresholdConfig = ThresholdConfig(),
    post_cfg: PostProcessConfig = PostProcessConfig(),
    event_cfg: EventConfig = EventConfig(),
    split_cfg: SplitConfig = SplitConfig(),
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate every eligible future seizure-containing fold chronologically.

    This is the preferred seizure-enriched personalized protocol for small
    datasets when the goal is to maximize the number of evaluated seizures
    without using future recordings for training. For each subject, recordings
    are sorted and chunked into ``test_hours`` folds. Every future fold that
    contains at least one seizure is evaluated, provided there is enough prior
    training history. The training pool always contains only chunks before the
    test fold, so this avoids the leakage risk of train-all-normal/test-all-
    seizure splits.

    This protocol intentionally enriches the test set with seizures. Therefore
    event sensitivity and latency are its primary outputs. False-alarm burden
    should additionally be estimated with a separate all-future or normal-future
    chronological evaluation that includes seizure-free test folds.
    """
    by_subject = proc.group_by_subject(recordings)
    eligible = {
        s: recs for s, recs in by_subject.items()
        if proc.count_seizures(recs) >= min_subject_seizures
        and proc.total_duration_hours(recs) >= min_subject_duration_hours
    }
    if not eligible:
        raise ValueError("No subjects meet the minimum seizure/duration criteria.")

    rng = np.random.default_rng(seed)
    fold_rows: List[Dict[str, Any]] = []
    details: List[Dict[str, Any]] = []

    for subject in tqdm(sorted(eligible.keys()), desc="Subjects"):
        recs = eligible[subject]
        chunks = proc.chunk_subject_recordings(recs, chunk_sec=3600.0 * test_hours, min_windows=1)
        if not chunks:
            continue

        cumulative_hours = 0.0
        cumulative_seizures = 0
        start_fold = None
        for idx, ch in enumerate(chunks):
            cumulative_hours += ch.duration_sec / 3600.0
            cumulative_seizures += len(ch.seizure_events_sec)
            if cumulative_hours >= initial_train_hours and (not require_seen_seizure_in_train or cumulative_seizures >= 1):
                start_fold = idx + 1
                break
        if start_fold is None or start_fold >= len(chunks):
            continue

        candidate_indices = [
            i for i in range(start_fold, len(chunks))
            if len(chunks[i].seizure_events_sec) > 0
        ]
        if not candidate_indices:
            continue

        if max_folds_per_subject is not None and len(candidate_indices) > max_folds_per_subject:
            candidate_indices = sorted(
                rng.choice(np.array(candidate_indices, dtype=np.int64), size=int(max_folds_per_subject), replace=False).tolist()
            )

        for test_idx in tqdm(candidate_indices, desc=f"{subject} Folds", leave=False):
            if variable_train:
                train_pool = chunks[:test_idx]
            else:
                if fixed_train_hours is None:
                    raise ValueError("fixed_train_hours must be set when variable_train=False")
                back = int(np.ceil(fixed_train_hours / test_hours))
                train_pool = chunks[max(0, test_idx - back):test_idx]

            test_pool = [chunks[test_idx]]

            try:
                prepared = fit_score_model(model_factory, train_pool, test_pool, split_cfg=split_cfg)
                out_methods = evaluate_threshold(prepared, threshold_cfg, post_cfg=post_cfg, event_cfg=event_cfg)
            except ValueError:
                continue

            for method_name, out in out_methods.items():
                fold_rows.append(
                    {
                        "subject": subject,
                        "method": method_name,
                        "test_fold_idx": int(test_idx),
                        "n_test_seizures": int(proc.count_seizures(test_pool)),
                        "threshold": float(out["threshold"]),
                        "n_test_recordings": int(len(test_pool)),
                        "test_duration_hours": float(proc.total_duration_hours(test_pool)),
                        "sample_sensitivity": out["sample_macro"]["sensitivity"],
                        "sample_precision": out["sample_macro"]["precision"],
                        "sample_f1": out["sample_macro"]["f1"],
                        "sample_fp_per_24h": out["sample_macro"]["fp_per_24h"],
                        "event_sensitivity": out["event_macro"]["sensitivity"],
                        "event_precision": out["event_macro"]["precision"],
                        "event_f1": out["event_macro"]["f1"],
                        "event_fp_per_24h": out["event_macro"]["fp_per_24h"],
                        "event_latency_sec_mean": out["event_macro"].get("latency_sec_mean", np.nan),
                        "event_latency_sec_median": out["event_macro"].get("latency_sec_median", np.nan),
                        "event_ref_true": int(out["record_df"]["event_ref_true"].sum()),
                        "event_tp": int(out["record_df"]["event_tp"].sum()),
                        "event_fp": int(out["record_df"]["event_fp"].sum()),
                        "sample_ref_true": int(out["record_df"]["sample_ref_true"].sum()),
                        "sample_tp": int(out["record_df"]["sample_tp"].sum()),
                        "sample_fp": int(out["record_df"]["sample_fp"].sum()),
                        "sample_micro_f1": out["sample_micro"]["f1"],
                        "event_micro_f1": out["event_micro"]["f1"],
                    }
                )
            details.append({"subject": subject, "test_fold_idx": int(test_idx), **{m: v for m, v in out_methods.items()}})

    cols = [
        "subject", "method", "test_fold_idx", "n_test_seizures", "threshold",
        "event_sensitivity", "event_precision", "event_f1", "event_fp_per_24h",
        "event_latency_sec_mean", "event_latency_sec_median",
        "event_ref_true", "event_tp", "event_fp",
        "sample_ref_true", "sample_tp", "sample_fp",
        "sample_sensitivity", "sample_precision", "sample_f1", "sample_fp_per_24h",
        "sample_micro_f1", "event_micro_f1",
    ]
    fold_df = pd.DataFrame(fold_rows, columns=cols)
    summary_df = _build_metric_summary(fold_df, metrics=SUMMARY_METRICS, group_col="method")

    return {
        "fold_df": fold_df,
        "summary_df": summary_df,
        "details": details,
    }


def run_personalized_tscv_montecarlo(
    recordings: Sequence[proc.EEGRecording],
    model_factory: Callable[[], Any],
    *,
    n_repeats: int = 20,
    initial_train_hours: float = 5.0,
    test_hours: float = 4.0,
    variable_train: bool = True,
    fixed_train_hours: Optional[float] = None,
    min_subject_seizures: int = 2,
    min_subject_duration_hours: float = 1.5,
    require_test_seizure: bool = True,
    test_on_all_seizure_recs: bool = True,
    allow_non_chronological_split: bool = True,
    require_seen_seizure_in_train: bool = False,
    threshold_cfg: ThresholdConfig = ThresholdConfig(),
    post_cfg: PostProcessConfig = PostProcessConfig(),
    event_cfg: EventConfig = EventConfig(),
    split_cfg: SplitConfig = SplitConfig(),
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Monte Carlo version of personalized TSCV.

    At each repeat, one subject is randomly selected. Two split modes are
    supported:

    **test_on_all_seizure_recs=True** (causal max-seizure-record mode):
        by default, route to full seizure-containing recordings as test folds,
        but train/calibrate only on recordings that occurred before each test
        recording.  This preserves the original notebook API while avoiding
        future-normal leakage and avoiding artificial one-hour test chunks.
        The old all-normal/all-seizure split is available only with
        allow_non_chronological_split=True.

    **test_on_all_seizure_recs=False** (chunk-based walk-forward):
        Recordings are sliced into ``test_hours``-sized chunks. A single
        chunk is drawn at random as the test fold; all preceding chunks
        form the training pool. Only folds with ≥1 annotated seizure are
        eligible when ``require_test_seizure=True``.  This is the safer default for
        seizure-sensitivity experiments on small CHB-MIT-style datasets.  Run a
        separate all-future or normal-future evaluation for unbiased false-alarm
        burden estimation.

    Parameters
    ----------
    test_on_all_seizure_recs : bool
        When True and allow_non_chronological_split=False, ignore chunking and
        run the causal full-seizure-record sweep.  When True and
        allow_non_chronological_split=True, use the legacy all-normal/all-seizure
        split for compatibility only.
    allow_non_chronological_split : bool
        Kept for explicit labelling. If False and test_on_all_seizure_recs=True,
        a warning is emitted but the run is not blocked.
    test_hours : float
        Used only when ``test_on_all_seizure_recs=False``.  Duration of each
        test chunk in hours.
    require_test_seizure : bool
        Used only when ``test_on_all_seizure_recs=False``.  If True, only
        chunk-based folds that contain at least one annotated seizure are
        eligible as test folds.
    """
    # Causal default for the user's previous _mc_kwargs pattern.
    # test_on_all_seizure_recs=True no longer means train on all normal recordings
    # unless allow_non_chronological_split=True is explicitly requested.
    if test_on_all_seizure_recs and not allow_non_chronological_split:
        causal = run_personalized_tscv_all_seizure_records_causal(
            recordings,
            model_factory,
            n_repeats=n_repeats,
            initial_train_hours=initial_train_hours,
            test_hours=test_hours,
            variable_train=variable_train,
            fixed_train_hours=fixed_train_hours,
            min_subject_seizures=min_subject_seizures,
            min_subject_duration_hours=min_subject_duration_hours,
            require_test_seizure=require_test_seizure,
            test_on_all_seizure_recs=test_on_all_seizure_recs,
            allow_non_chronological_split=allow_non_chronological_split,
            require_seen_seizure_in_train=require_seen_seizure_in_train,
            threshold_cfg=threshold_cfg,
            post_cfg=post_cfg,
            event_cfg=event_cfg,
            split_cfg=split_cfg,
            seed=seed,
        )
        return {
            **causal,
            "per_repeat_df": causal.get("fold_df", pd.DataFrame()).copy(),
            "split_semantics": "causal_prior_history_full_seizure_record",
            "note": "n_repeats ignored because test_on_all_seizure_recs=True now performs a deterministic causal full-seizure-record sweep.",
        }

    by_subject = proc.group_by_subject(recordings)

    # Filter subjects that meet minimum criteria
    eligible = {
        s: recs for s, recs in by_subject.items()
        if proc.count_seizures(recs) >= min_subject_seizures
        and proc.total_duration_hours(recs) >= min_subject_duration_hours
    }
    if not eligible:
        raise ValueError("No subjects meet the minimum seizure/duration criteria.")

    rng = np.random.default_rng(seed)
    subjects_list = sorted(eligible.keys())

    repeat_rows: List[Dict[str, Any]] = []
    details: List[Dict[str, Any]] = []

    for rep in range(n_repeats):
        subject = str(rng.choice(subjects_list))
        recs = eligible[subject]

        # ── Mode A: train = all normal recs, test = all seizure recs ──────────
        # Keep the original notebook workflow: when test_on_all_seizure_recs=True,
        # do not block the run and do not split the test set into short hourly chunks.
        # The returned split_mode column records that this is a retrospective
        # max-seizure evaluation, not strict prospective TSCV.
        if test_on_all_seizure_recs:
            sorted_recs = proc.sort_recordings(recs)
            train_pool: List[proc.EEGRecording] = [
                r for r in sorted_recs if len(r.seizure_events_sec) == 0
            ]
            test_pool: List[proc.EEGRecording] = [
                r for r in sorted_recs if len(r.seizure_events_sec) > 0
            ]
            if not train_pool or not test_pool:
                continue  # patient lacks normal recs or seizure recs

            try:
                prepared = fit_score_model(model_factory, train_pool, test_pool, split_cfg=split_cfg)
                out_methods = evaluate_threshold(prepared, threshold_cfg, post_cfg=post_cfg, event_cfg=event_cfg)
            except ValueError:
                continue

            for method_name, out in out_methods.items():
                repeat_rows.append(
                    {
                        "repeat": rep,
                        "subject": subject,
                        "method": method_name,
                        "split_mode": "all_seizure_recs",
                        "test_fold_idx": -1,  # not applicable in this mode
                        "threshold": float(out["threshold"]),
                        "n_test_recordings": int(len(test_pool)),
                        "n_test_seizures": int(proc.count_seizures(test_pool)),
                        "test_duration_hours": float(proc.total_duration_hours(test_pool)),
                        "sample_sensitivity": out["sample_macro"]["sensitivity"],
                        "sample_precision": out["sample_macro"]["precision"],
                        "sample_f1": out["sample_macro"]["f1"],
                        "sample_fp_per_24h": out["sample_macro"]["fp_per_24h"],
                        "event_sensitivity": out["event_macro"]["sensitivity"],
                        "event_precision": out["event_macro"]["precision"],
                        "event_f1": out["event_macro"]["f1"],
                        "event_fp_per_24h": out["event_macro"]["fp_per_24h"],
                        "event_latency_sec_mean": out["event_macro"].get("latency_sec_mean", np.nan),
                        "event_latency_sec_median": out["event_macro"].get("latency_sec_median", np.nan),
                        "event_ref_true": int(out["record_df"]["event_ref_true"].sum()),
                        "event_tp": int(out["record_df"]["event_tp"].sum()),
                        "event_fp": int(out["record_df"]["event_fp"].sum()),
                        "sample_ref_true": int(out["record_df"]["sample_ref_true"].sum()),
                        "sample_tp": int(out["record_df"]["sample_tp"].sum()),
                        "sample_fp": int(out["record_df"]["sample_fp"].sum()),
                        "sample_micro_f1": out["sample_micro"]["f1"],
                        "event_micro_f1": out["event_micro"]["f1"],
                    }
                )
            details.append({"repeat": rep, "subject": subject, **{m: v for m, v in out_methods.items()}})
            continue  # next repeat

        # ── Mode B: chunk-based walk-forward ──────────────────────────────────
        chunks = proc.chunk_subject_recordings(recs, chunk_sec=3600.0 * test_hours, min_windows=1)
        if not chunks:
            continue

        # Find earliest fold where we have enough training data and ≥1 seen seizure
        cumulative_hours = 0.0
        cumulative_seizures = 0
        start_fold = None
        for idx, ch in enumerate(chunks):
            cumulative_hours += ch.duration_sec / 3600.0
            cumulative_seizures += len(ch.seizure_events_sec)
            if cumulative_hours >= initial_train_hours and (not require_seen_seizure_in_train or cumulative_seizures >= 1):
                start_fold = idx + 1
                break
        if start_fold is None or start_fold >= len(chunks):
            continue

        # Collect valid test folds
        candidate_indices = list(range(start_fold, len(chunks)))
        if require_test_seizure:
            candidate_indices = [
                i for i in candidate_indices
                if len(chunks[i].seizure_events_sec) > 0
            ]
        if not candidate_indices:
            continue

        test_idx = int(rng.choice(np.array(candidate_indices, dtype=np.int64)))

        if variable_train:
            train_pool = chunks[:test_idx]
        else:
            if fixed_train_hours is None:
                raise ValueError("fixed_train_hours must be set when variable_train=False")
            back = int(np.ceil(fixed_train_hours / test_hours))
            train_pool = chunks[max(0, test_idx - back):test_idx]

        test_pool = [chunks[test_idx]]

        try:
            prepared = fit_score_model(model_factory, train_pool, test_pool, split_cfg=split_cfg)
            out_methods = evaluate_threshold(prepared, threshold_cfg, post_cfg=post_cfg, event_cfg=event_cfg)
        except ValueError:
            continue

        for method_name, out in out_methods.items():
            repeat_rows.append(
                {
                    "repeat": rep,
                    "subject": subject,
                    "method": method_name,
                    "split_mode": "chunk_walk_forward",
                    "test_fold_idx": test_idx,
                    "threshold": float(out["threshold"]),
                    "n_test_recordings": int(len(test_pool)),
                    "n_test_seizures": int(proc.count_seizures(test_pool)),
                    "test_duration_hours": float(proc.total_duration_hours(test_pool)),
                    "sample_sensitivity": out["sample_macro"]["sensitivity"],
                    "sample_precision": out["sample_macro"]["precision"],
                    "sample_f1": out["sample_macro"]["f1"],
                    "sample_fp_per_24h": out["sample_macro"]["fp_per_24h"],
                    "event_sensitivity": out["event_macro"]["sensitivity"],
                    "event_precision": out["event_macro"]["precision"],
                    "event_f1": out["event_macro"]["f1"],
                    "event_fp_per_24h": out["event_macro"]["fp_per_24h"],
                    "event_latency_sec_mean": out["event_macro"].get("latency_sec_mean", np.nan),
                    "event_latency_sec_median": out["event_macro"].get("latency_sec_median", np.nan),
                    "sample_micro_f1": out["sample_micro"]["f1"],
                    "event_micro_f1": out["event_micro"]["f1"],
                }
            )
        details.append({"repeat": rep, "subject": subject, **{m: v for m, v in out_methods.items()}})

    _MC_REPEAT_COLS = [
        "repeat", "subject", "method", "split_mode", "test_fold_idx", "threshold",
        "n_test_recordings", "n_test_seizures", "test_duration_hours",
        "event_sensitivity", "event_precision", "event_f1", "event_fp_per_24h",
        "event_latency_sec_mean", "event_latency_sec_median",
        "event_ref_true", "event_tp", "event_fp",
        "sample_ref_true", "sample_tp", "sample_fp",
        "sample_sensitivity", "sample_precision", "sample_f1", "sample_fp_per_24h",
        "sample_micro_f1", "event_micro_f1",
    ]
    per_repeat_df = pd.DataFrame(repeat_rows, columns=_MC_REPEAT_COLS)
    summary_df = _build_metric_summary(per_repeat_df, metrics=SUMMARY_METRICS, group_col="method")

    return {
        "per_repeat_df": per_repeat_df,
        "summary_df": summary_df,
        "details": details,
    }




def _take_recent_history_by_hours(
    recordings: Sequence[proc.EEGRecording],
    *,
    hours: Optional[float],
) -> List[proc.EEGRecording]:
    """Return the most recent chronological recordings covering up to ``hours``.

    This helper keeps full recordings rather than cutting a seizure/test file into
    artificial one-hour chunks. It is used only for fixed-history causal runs.
    """
    recs = proc.sort_recordings(recordings)
    if hours is None:
        return list(recs)
    target_sec = float(hours) * 3600.0
    out_rev: List[proc.EEGRecording] = []
    acc = 0.0
    for rec in reversed(recs):
        out_rev.append(rec)
        acc += float(rec.duration_sec)
        if acc >= target_sec:
            break
    return list(reversed(out_rev))


def run_personalized_tscv_all_seizure_records_causal(
    recordings: Sequence[proc.EEGRecording],
    model_factory: Callable[[], Any],
    *,
    # Parameters kept compatible with the user's existing ``_mc_kwargs`` dict.
    n_repeats: Optional[int] = None,                 # ignored: deterministic full sweep
    initial_train_hours: float = 5.0,
    test_hours: Optional[float] = None,              # ignored: full seizure recordings are used
    variable_train: bool = True,
    fixed_train_hours: Optional[float] = None,
    min_subject_seizures: int = 2,
    min_subject_duration_hours: float = 1.5,
    max_test_folds: Optional[int] = None,
    require_test_seizure: Optional[bool] = None,     # ignored: every test fold has a seizure
    test_on_all_seizure_recs: Optional[bool] = None, # ignored: this function is causal by construction
    allow_non_chronological_split: Optional[bool] = None,  # ignored
    require_seen_seizure_in_train: bool = False,
    threshold_cfg: ThresholdConfig = ThresholdConfig(),
    post_cfg: PostProcessConfig = PostProcessConfig(),
    event_cfg: EventConfig = EventConfig(),
    split_cfg: SplitConfig = SplitConfig(),
    seed: int = 42,                                  # ignored; kept for API symmetry
) -> Dict[str, Any]:
    """Causal max-seizure evaluation using full seizure-containing recordings.

    For each subject and each seizure-containing recording ``r_i``:

        train/calibration history = recordings strictly before ``r_i``
        test fold                 = the full recording ``r_i``

    With the default ``SplitConfig(normal_only_train=True)``, the anomaly model
    is fitted only on prior seizure-free history and the threshold is calibrated
    on a later held-out subset of that same prior normal history. No seizure-free
    recording after the test seizure recording can enter the scaler, model, or
    threshold.

    This solves the temporal/causal leakage of the retrospective
    ``test_on_all_seizure_recs=True`` mode while still avoiding artificial
    one-hour test chunks and using every eligible full seizure recording.
    """
    del n_repeats, test_hours, require_test_seizure, test_on_all_seizure_recs
    del allow_non_chronological_split, seed

    by_subject = proc.group_by_subject(recordings)
    eligible = {
        s: recs for s, recs in by_subject.items()
        if proc.count_seizures(recs) >= min_subject_seizures
        and proc.total_duration_hours(recs) >= min_subject_duration_hours
    }
    if not eligible:
        raise ValueError("No subjects meet the minimum seizure/duration criteria.")

    fold_rows: List[Dict[str, Any]] = []
    details: List[Dict[str, Any]] = []
    skipped_rows: List[Dict[str, Any]] = []

    for subject, recs in tqdm(sorted(eligible.items()), desc="Subjects"):
        sorted_recs = proc.sort_recordings(recs)

        for rec_idx, test_rec in tqdm(enumerate(sorted_recs), total=len(sorted_recs), desc=f"{subject} Folds", leave=False):
            if len(test_rec.seizure_events_sec) == 0:
                continue

            prior_history = sorted_recs[:rec_idx]
            if not prior_history:
                skipped_rows.append({
                    "subject": subject,
                    "test_recording": test_rec.name,
                    "reason": "no_prior_history",
                })
                continue

            if require_seen_seizure_in_train and proc.count_seizures(prior_history) < 1:
                skipped_rows.append({
                    "subject": subject,
                    "test_recording": test_rec.name,
                    "reason": "no_prior_seen_seizure",
                })
                continue

            # For normal-only unsupervised training, the minimum history check is
            # based on prior seizure-free recordings.  For other modes, it is
            # based on all prior history.
            if split_cfg.normal_only_train:
                history_for_min = [r for r in prior_history if len(r.seizure_events_sec) == 0]
            else:
                history_for_min = list(prior_history)

            if proc.total_duration_hours(history_for_min) < float(initial_train_hours):
                skipped_rows.append({
                    "subject": subject,
                    "test_recording": test_rec.name,
                    "reason": "insufficient_prior_training_hours",
                })
                continue

            if variable_train:
                train_pool = list(prior_history)
            else:
                train_pool = _take_recent_history_by_hours(prior_history, hours=fixed_train_hours)

            test_pool = [test_rec]

            try:
                prepared = fit_score_model(model_factory, train_pool, test_pool, split_cfg=split_cfg)
                out_methods = evaluate_threshold(prepared, threshold_cfg, post_cfg=post_cfg, event_cfg=event_cfg)
            except ValueError as exc:
                skipped_rows.append({
                    "subject": subject,
                    "test_recording": test_rec.name,
                    "reason": f"fit_or_threshold_failed: {exc}",
                })
                continue

            for method_name, out in out_methods.items():
                fold_rows.append(
                    {
                        "subject": subject,
                        "method": method_name,
                        "split_mode": "causal_prior_history_full_seizure_record",
                        "test_recording": test_rec.name,
                        "test_record_index": int(rec_idx),
                        "threshold": float(out["threshold"]),
                        "n_train_recordings": int(len(train_pool)),
                        "train_duration_hours": float(proc.total_duration_hours(train_pool)),
                        "n_test_recordings": int(len(test_pool)),
                        "n_test_seizures": int(proc.count_seizures(test_pool)),
                        "test_duration_hours": float(proc.total_duration_hours(test_pool)),
                        "sample_sensitivity": out["sample_macro"]["sensitivity"],
                        "sample_precision": out["sample_macro"]["precision"],
                        "sample_f1": out["sample_macro"]["f1"],
                        "sample_fp_per_24h": out["sample_macro"]["fp_per_24h"],
                        "event_sensitivity": out["event_macro"]["sensitivity"],
                        "event_precision": out["event_macro"]["precision"],
                        "event_f1": out["event_macro"]["f1"],
                        "event_fp_per_24h": out["event_macro"]["fp_per_24h"],
                        "event_latency_sec_mean": out["event_macro"].get("latency_sec_mean", np.nan),
                        "event_latency_sec_median": out["event_macro"].get("latency_sec_median", np.nan),
                        "event_ref_true": int(out["record_df"]["event_ref_true"].sum()),
                        "event_tp": int(out["record_df"]["event_tp"].sum()),
                        "event_fp": int(out["record_df"]["event_fp"].sum()),
                        "sample_ref_true": int(out["record_df"]["sample_ref_true"].sum()),
                        "sample_tp": int(out["record_df"]["sample_tp"].sum()),
                        "sample_fp": int(out["record_df"]["sample_fp"].sum()),
                        "sample_micro_f1": out["sample_micro"]["f1"],
                        "event_micro_f1": out["event_micro"]["f1"],
                    }
                )

            details.append({
                "subject": subject,
                "test_recording": test_rec.name,
                "test_record_index": int(rec_idx),
                **{m: v for m, v in out_methods.items()},
            })

    _FOLD_COLS = [
        "subject", "method", "split_mode", "test_recording", "test_record_index",
        "threshold", "n_train_recordings", "train_duration_hours",
        "n_test_recordings", "n_test_seizures", "test_duration_hours",
        "event_sensitivity", "event_precision", "event_f1", "event_fp_per_24h",
        "event_latency_sec_mean", "event_latency_sec_median",
        "event_ref_true", "event_tp", "event_fp",
        "sample_ref_true", "sample_tp", "sample_fp",
        "sample_sensitivity", "sample_precision", "sample_f1", "sample_fp_per_24h",
        "sample_micro_f1", "event_micro_f1",
    ]
    fold_df = pd.DataFrame(fold_rows, columns=_FOLD_COLS)
    skipped_df = pd.DataFrame(skipped_rows, columns=["subject", "test_recording", "reason"])
    summary_df = _build_metric_summary(fold_df, metrics=SUMMARY_METRICS, group_col="method")

    return {
        "fold_df": fold_df,
        "skipped_df": skipped_df,
        "summary_df": summary_df,
        "details": details,
    }


# ---------------------------------------------------------------------------
# Sensitivity-first diagnostics
# ---------------------------------------------------------------------------


def all_positive_sanity_score(
    recordings: Sequence[proc.EEGRecording],
    *,
    event_cfg: EventConfig = EventConfig(),
) -> Dict[str, Any]:
    """Score a detector that predicts every window as positive.

    Expected result for seizure-containing test recordings: event_sensitivity
    and sample_sensitivity should be 1.0.  If not, the problem is in labels,
    window/event conversion, fold construction, or scoring rather than in PCA,
    AE, VAE, gMLP, or VAE-LSTM.
    """
    pred = {rec.name: np.ones(len(rec.window_starts_sec), dtype=bool) for rec in recordings}
    return score_predictions(recordings, pred, event_cfg=event_cfg)


def run_all_positive_sanity_szcore_tscv(
    recordings: Sequence[proc.EEGRecording],
    *,
    initial_train_hours: float = 5.0,
    test_hours: float = 1.0,
    variable_train: bool = True,
    fixed_train_hours: Optional[float] = None,
    min_subject_seizures: int = 3,
    min_subject_duration_hours: float = 1.5,
    require_seen_seizure_in_train: bool = True,
    split_cfg: SplitConfig = SplitConfig(),
    event_cfg: EventConfig = EventConfig(),
) -> Dict[str, Any]:
    """All-positive sanity check on the main SzCORE TSCV folds.

    A detector that predicts every test window as positive should obtain seizure
    sensitivity of 1.0 on subjects whose appended test epochs contain reference
    seizures.  If not, the issue is in labels, chunking, prediction-to-event
    conversion, or scoring rather than in the anomaly model.
    """
    if not variable_train and fixed_train_hours is None:
        raise ValueError("fixed_train_hours must be set when variable_train=False")

    by_subject = proc.group_by_subject(recordings)
    fold_rows: List[Dict[str, Any]] = []
    skipped_rows: List[Dict[str, Any]] = []
    record_dfs_by_subject: Dict[str, List[pd.DataFrame]] = {}

    for subject, recs in tqdm(sorted(by_subject.items()), desc="Subjects"):
        n_subject_seizures = proc.count_seizures(recs)
        subject_duration_h = proc.total_duration_hours(recs)
        if n_subject_seizures < min_subject_seizures or subject_duration_h < min_subject_duration_hours:
            continue
        chunks = proc.chunk_subject_recordings(recs, chunk_sec=3600.0 * float(test_hours), min_windows=1)
        start_fold = _szcore_start_fold_index(
            chunks,
            initial_train_hours=initial_train_hours,
            require_seen_seizure_in_train=require_seen_seizure_in_train,
        )
        if start_fold is None or start_fold >= len(chunks):
            skipped_rows.append({"subject": subject, "test_fold_idx": np.nan, "reason": "no_test_fold_after_initial_training_history"})
            continue
        for test_idx in tqdm(range(start_fold, len(chunks)), desc=f"{subject} Folds", leave=False):
            train_pool = list(chunks[:test_idx]) if variable_train else _take_recent_history_by_hours(chunks[:test_idx], hours=fixed_train_hours)
            test_pool = [chunks[test_idx]]
            try:
                # Match model-run fold eligibility: there must be enough past normal
                # data to create distinct fit and calibration subsets.
                _split_model_and_calibration_records(train_pool, split_cfg)
            except ValueError as exc:
                skipped_rows.append({"subject": subject, "test_fold_idx": int(test_idx), "reason": f"fit_or_threshold_failed: {exc}"})
                continue
            scored = all_positive_sanity_score(test_pool, event_cfg=event_cfg)
            out = {"threshold": np.nan, **scored}
            record_dfs_by_subject.setdefault(subject, []).append(scored["record_df"])
            fold_rows.append({
                "subject": subject,
                "method": "all_positive",
                "split_mode": "szcore_personalized_1h_tscv_normal_only_sanity" if split_cfg.normal_only_train else "szcore_personalized_1h_tscv_sanity",
                "test_fold_idx": int(test_idx),
                "test_recording": test_pool[0].name,
                "threshold": np.nan,
                "n_train_chunks": int(len(train_pool)),
                "train_duration_hours": float(proc.total_duration_hours(train_pool)),
                "n_train_seizures": int(proc.count_seizures(train_pool)),
                "n_test_recordings": int(len(test_pool)),
                "n_test_seizures": int(proc.count_seizures(test_pool)),
                "test_duration_hours": float(proc.total_duration_hours(test_pool)),
                "sample_sensitivity": out["sample_macro"]["sensitivity"],
                "sample_precision": out["sample_macro"]["precision"],
                "sample_f1": out["sample_macro"]["f1"],
                "sample_fp_per_24h": out["sample_macro"]["fp_per_24h"],
                "event_sensitivity": out["event_macro"]["sensitivity"],
                "event_precision": out["event_macro"]["precision"],
                "event_f1": out["event_macro"]["f1"],
                "event_fp_per_24h": out["event_macro"]["fp_per_24h"],
                "event_latency_sec_mean": out["event_macro"].get("latency_sec_mean", np.nan),
                "event_latency_sec_median": out["event_macro"].get("latency_sec_median", np.nan),
                "event_ref_true": int(out["record_df"]["event_ref_true"].sum()),
                "event_tp": int(out["record_df"]["event_tp"].sum()),
                "event_fp": int(out["record_df"]["event_fp"].sum()),
                "sample_ref_true": int(out["record_df"]["sample_ref_true"].sum()),
                "sample_tp": int(out["record_df"]["sample_tp"].sum()),
                "sample_fp": int(out["record_df"]["sample_fp"].sum()),
                "sample_micro_f1": out["sample_micro"]["f1"],
                "event_micro_f1": out["event_micro"]["f1"],
            })

    fold_df = pd.DataFrame(fold_rows)
    subject_rows: List[Dict[str, Any]] = []
    for subject, dfs in tqdm(sorted(record_dfs_by_subject.items()), desc="Subjects"):
        record_df = pd.concat(dfs, ignore_index=True)
        agg = _aggregate_record_df_counts(record_df)
        subj_folds = fold_df[fold_df["subject"] == subject] if not fold_df.empty else pd.DataFrame()
        subject_rows.append({
            "subject": subject,
            "method": "all_positive",
            "n_folds": int(len(dfs)),
            "n_seizure_folds": int(np.sum(subj_folds.get("n_test_seizures", pd.Series(dtype=float)).to_numpy(dtype=float) > 0)) if not subj_folds.empty else 0,
            "n_skipped_folds": int(sum(1 for r in skipped_rows if r.get("subject") == subject)),
            "mean_threshold": np.nan,
            "std_threshold": np.nan,
            "test_duration_hours": float(record_df["duration_sec"].sum() / 3600.0),
            **agg,
        })
    subject_df = pd.DataFrame(subject_rows)
    summary_df = _build_metric_summary(subject_df, metrics=SUMMARY_METRICS, group_col="method")
    return {
        "protocol": "szcore_personalized_tscv_all_positive_sanity",
        "fold_df": fold_df,
        "subject_df": subject_df,
        "skipped_df": pd.DataFrame(skipped_rows),
        "summary_df": summary_df,
    }


def validate_seizure_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Return rows that should not be mixed into a seizure-sensitivity table."""
    if df is None or df.empty:
        return pd.DataFrame()
    mask = np.zeros(len(df), dtype=bool)
    if "n_test_seizures" in df.columns:
        mask |= df["n_test_seizures"].fillna(0).to_numpy(dtype=float) <= 0
    if "event_ref_true" in df.columns:
        mask |= df["event_ref_true"].fillna(0).to_numpy(dtype=float) <= 0
    if "event_sensitivity" in df.columns:
        mask |= ~np.isfinite(df["event_sensitivity"].to_numpy(dtype=float))
    return df.loc[mask].copy().reset_index(drop=True)


def seizure_peak_percentiles(
    prepared: Mapping[str, Any],
    *,
    post_cfg: PostProcessConfig = PostProcessConfig(),
    event_cfg: EventConfig = EventConfig(),
) -> pd.DataFrame:
    """For each test seizure, compute how extreme the peak anomaly score is.

    Percentiles are relative to the held-out normal calibration scores after the
    same causal score smoothing used for evaluation.  Low percentiles for missed
    seizures indicate a model/feature sensitivity problem; high percentiles with
    missed detections point to threshold/eventization/post-processing issues.
    """
    calib_scores = prepared.get("calib_scores", prepared.get("fit_scores", prepared["train_scores"]))
    calib_pp = postprocess_scores(calib_scores, post_cfg)
    test_pp = postprocess_scores(prepared["test_scores"], post_cfg)
    calib = _finite_concat(calib_pp)
    if calib.size == 0:
        raise ValueError("No finite held-out calibration scores available.")
    calib_sorted = np.sort(calib)

    rows: List[Dict[str, Any]] = []
    for rec in prepared["test_recordings"]:
        scores = np.asarray(test_pp[rec.name], dtype=float)
        starts = np.asarray(rec.window_starts_sec, dtype=float)
        ends = np.asarray(rec.window_ends_sec, dtype=float)
        for onset, offset in rec.seizure_events_sec:
            onset = float(onset)
            offset = float(offset)
            ictal = (ends >= onset) & (starts <= offset)
            ext_s = max(0.0, onset - event_cfg.tolerance_start)
            ext_e = min(float(rec.duration_sec), offset + event_cfg.tolerance_end)
            extended = (ends >= ext_s) & (starts <= ext_e)

            def _peak_and_pct(mask: np.ndarray) -> Tuple[float, float, int]:
                if not np.any(mask):
                    return np.nan, np.nan, 0
                vals = scores[mask]
                vals = vals[np.isfinite(vals)]
                if vals.size == 0:
                    return np.nan, np.nan, int(np.sum(mask))
                peak = float(np.max(vals))
                pct = float(np.searchsorted(calib_sorted, peak, side="right") / len(calib_sorted))
                return peak, pct, int(vals.size)

            peak_i, pct_i, n_i = _peak_and_pct(ictal)
            peak_e, pct_e, n_e = _peak_and_pct(extended)
            rows.append({
                "subject": rec.subject,
                "recording": rec.name,
                "onset_sec": onset,
                "offset_sec": offset,
                "duration_sec": offset - onset,
                "n_ictal_windows": n_i,
                "peak_ictal_score": peak_i,
                "peak_ictal_calib_percentile": pct_i,
                "n_extended_windows": n_e,
                "peak_extended_score": peak_e,
                "peak_extended_calib_percentile": pct_e,
                "calibration_n_scores": int(len(calib_sorted)),
            })
    return pd.DataFrame(rows)


def run_all_positive_sanity_causal(
    recordings: Sequence[proc.EEGRecording],
    *,
    initial_train_hours: float = 5.0,
    variable_train: bool = True,
    fixed_train_hours: Optional[float] = None,
    min_subject_seizures: int = 2,
    min_subject_duration_hours: float = 1.5,
    require_seen_seizure_in_train: bool = False,
    split_cfg: SplitConfig = SplitConfig(),
    event_cfg: EventConfig = EventConfig(),
) -> Dict[str, Any]:
    """Run the all-positive sanity check on the same causal full-record folds."""
    del variable_train, fixed_train_hours  # fold eligibility only; no model is fitted
    by_subject = proc.group_by_subject(recordings)
    rows: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    for subject, recs in tqdm(sorted(by_subject.items()), desc="Subjects"):
        if proc.count_seizures(recs) < min_subject_seizures or proc.total_duration_hours(recs) < min_subject_duration_hours:
            continue
        sorted_recs = proc.sort_recordings(recs)
        for rec_idx, test_rec in tqdm(enumerate(sorted_recs), total=len(sorted_recs), desc=f"{subject} Folds", leave=False):
            if len(test_rec.seizure_events_sec) == 0:
                continue
            prior = sorted_recs[:rec_idx]
            if not prior:
                skipped.append({"subject": subject, "test_recording": test_rec.name, "reason": "no_prior_history"})
                continue
            if require_seen_seizure_in_train and proc.count_seizures(prior) < 1:
                skipped.append({"subject": subject, "test_recording": test_rec.name, "reason": "no_prior_seen_seizure"})
                continue
            hist = [r for r in prior if len(r.seizure_events_sec) == 0] if split_cfg.normal_only_train else list(prior)
            if proc.total_duration_hours(hist) < float(initial_train_hours):
                skipped.append({"subject": subject, "test_recording": test_rec.name, "reason": "insufficient_prior_training_hours"})
                continue
            scored = all_positive_sanity_score([test_rec], event_cfg=event_cfg)
            rows.append(_result_row(
                "all_positive",
                scored,
                extra={
                    "subject": subject,
                    "split_mode": "causal_prior_history_full_seizure_record",
                    "test_recording": test_rec.name,
                    "test_record_index": int(rec_idx),
                    "n_test_recordings": 1,
                    "n_test_seizures": int(proc.count_seizures([test_rec])),
                    "test_duration_hours": float(proc.total_duration_hours([test_rec])),
                },
            ))
    fold_df = pd.DataFrame(rows)
    summary_df = _build_metric_summary(fold_df, metrics=SUMMARY_METRICS, group_col="method")
    return {"fold_df": fold_df, "summary_df": summary_df, "skipped_df": pd.DataFrame(skipped)}


def run_seizure_peak_percentiles_szcore_tscv(
    recordings: Sequence[proc.EEGRecording],
    model_factory: Callable[[], Any],
    *,
    method_label: str = "model",
    initial_train_hours: float = 5.0,
    test_hours: float = 1.0,
    variable_train: bool = True,
    fixed_train_hours: Optional[float] = None,
    min_subject_seizures: int = 3,
    min_subject_duration_hours: float = 1.5,
    require_seen_seizure_in_train: bool = True,
    post_cfg: PostProcessConfig = PostProcessConfig(),
    event_cfg: EventConfig = EventConfig(),
    split_cfg: SplitConfig = SplitConfig(),
    max_folds: Optional[int] = None,
) -> pd.DataFrame:
    """Fit on SzCORE TSCV folds and audit seizure peak score percentiles."""
    if not variable_train and fixed_train_hours is None:
        raise ValueError("fixed_train_hours must be set when variable_train=False")

    rows: List[pd.DataFrame] = []
    n_done = 0
    by_subject = proc.group_by_subject(recordings)
    for subject, recs in tqdm(sorted(by_subject.items()), desc="Subjects"):
        if proc.count_seizures(recs) < min_subject_seizures or proc.total_duration_hours(recs) < min_subject_duration_hours:
            continue
        chunks = proc.chunk_subject_recordings(recs, chunk_sec=3600.0 * float(test_hours), min_windows=1)
        start_fold = _szcore_start_fold_index(
            chunks,
            initial_train_hours=initial_train_hours,
            require_seen_seizure_in_train=require_seen_seizure_in_train,
        )
        if start_fold is None or start_fold >= len(chunks):
            continue
        for test_idx in tqdm(range(start_fold, len(chunks)), desc=f"{subject} Folds", leave=False):
            test_pool = [chunks[test_idx]]
            if proc.count_seizures(test_pool) <= 0:
                continue
            train_pool = list(chunks[:test_idx]) if variable_train else _take_recent_history_by_hours(chunks[:test_idx], hours=fixed_train_hours)
            try:
                prepared = fit_score_model(model_factory, train_pool, test_pool, split_cfg=split_cfg)
                df = seizure_peak_percentiles(prepared, post_cfg=post_cfg, event_cfg=event_cfg)
            except ValueError:
                continue
            if not df.empty:
                df.insert(0, "method", method_label)
                df.insert(1, "split_mode", "szcore_personalized_1h_tscv_normal_only" if split_cfg.normal_only_train else "szcore_personalized_1h_tscv")
                df.insert(2, "test_fold_idx", int(test_idx))
                rows.append(df)
            n_done += 1
            if max_folds is not None and n_done >= int(max_folds):
                return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def run_seizure_peak_percentiles_causal(
    recordings: Sequence[proc.EEGRecording],
    model_factory: Callable[[], Any],
    *,
    method_label: str = "model",
    initial_train_hours: float = 5.0,
    variable_train: bool = True,
    fixed_train_hours: Optional[float] = None,
    min_subject_seizures: int = 2,
    min_subject_duration_hours: float = 1.5,
    require_seen_seizure_in_train: bool = False,
    post_cfg: PostProcessConfig = PostProcessConfig(),
    event_cfg: EventConfig = EventConfig(),
    split_cfg: SplitConfig = SplitConfig(),
    max_folds: Optional[int] = None,
) -> pd.DataFrame:
    """Fit the model on causal folds and return seizure peak percentile diagnostics."""
    rows: List[pd.DataFrame] = []
    n_done = 0
    by_subject = proc.group_by_subject(recordings)
    for subject, recs in tqdm(sorted(by_subject.items()), desc="Subjects"):
        if proc.count_seizures(recs) < min_subject_seizures or proc.total_duration_hours(recs) < min_subject_duration_hours:
            continue
        sorted_recs = proc.sort_recordings(recs)
        for rec_idx, test_rec in enumerate(sorted_recs):
            if len(test_rec.seizure_events_sec) == 0:
                continue
            prior = sorted_recs[:rec_idx]
            if not prior:
                continue
            if require_seen_seizure_in_train and proc.count_seizures(prior) < 1:
                continue
            hist = [r for r in prior if len(r.seizure_events_sec) == 0] if split_cfg.normal_only_train else list(prior)
            if proc.total_duration_hours(hist) < float(initial_train_hours):
                continue
            train_pool = list(prior) if variable_train else _take_recent_history_by_hours(prior, hours=fixed_train_hours)
            try:
                prepared = fit_score_model(model_factory, train_pool, [test_rec], split_cfg=split_cfg)
                df = seizure_peak_percentiles(prepared, post_cfg=post_cfg, event_cfg=event_cfg)
            except ValueError:
                continue
            if not df.empty:
                df.insert(0, "method", method_label)
                df.insert(1, "test_record_index", int(rec_idx))
                rows.append(df)
            n_done += 1
            if max_folds is not None and n_done >= int(max_folds):
                return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


