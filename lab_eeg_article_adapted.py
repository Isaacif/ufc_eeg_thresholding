"""Memory-safe article-style EEG seizure-detection benchmark on BIDS CHB-MIT.

Protocol
--------
For each subject:
    train = first N chronological recordings, default N=4
    test  = all later recordings from the same subject
    thresholds = original threshold family + article P98 operating point

This runner is intentionally streaming-oriented:
    * load one feature package at a time;
    * run one model at a time;
    * save result tables immediately;
    * discard heavy objects and clear Python/torch memory before continuing;
    * keep raw VAE-LSTM disabled by default so it can be run in a separate process.
"""
from __future__ import annotations

import gc
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

try:  # plotting is optional; the benchmark still runs if matplotlib is absent
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    HAVE_MATPLOTLIB = True
except Exception:  # pragma: no cover
    plt = None  # type: ignore
    Line2D = None  # type: ignore
    Patch = None  # type: ignore
    HAVE_MATPLOTLIB = False

try:
    from IPython.display import display  # type: ignore
except Exception:  # pragma: no cover
    def display(x: Any) -> None:
        print(x)

THIS_FILE = Path(__file__).resolve()
for candidate in [THIS_FILE.parent, THIS_FILE.parent.parent, Path.cwd()]:
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

try:
    from lib import algorithms
    from lib import experiments as exp
    from lib import processing_new as proc
except Exception:
    import algorithms  # type: ignore
    import experiments as exp  # type: ignore
    import processing_new as proc  # type: ignore


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_optional_float(name: str) -> Optional[float]:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return None
    return float(raw)


def _env_list(name: str, default: Sequence[str]) -> List[str]:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return list(default)
    return [x.strip() for x in raw.split(",") if x.strip()]


def _env_optional_int(name: str, default: Optional[int] = None) -> Optional[int]:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    value = int(raw)
    return value if value > 0 else None


def clear_runtime_memory() -> None:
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


# ---------------------------------------------------------------------------
# Dataset / output configuration
# ---------------------------------------------------------------------------
BIDS_ROOT = Path(os.environ.get("BIDS_ROOT", "/mnt/storage/BIDS_CHB-MIT"))
CACHE_ROOT = Path(os.environ.get("EEG_CACHE_ROOT", str(BIDS_ROOT / "cache_article_open_set")))
OUTPUT_DIR = Path(os.environ.get("EEG_OUTPUT_DIR", str(BIDS_ROOT / "results_article_open_set")))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_ROOT.mkdir(parents=True, exist_ok=True)

# Optional publication-style figures. Disabled by default to keep long runs
# memory-safe. Enable with MAKE_ARTICLE_PLOTS=1. The figures are generated from
# real scores/predictions returned by experiments.py; no other file is changed.
MAKE_ARTICLE_PLOTS = _env_bool("MAKE_ARTICLE_PLOTS", False)
PLOT_DIR = Path(os.environ.get("EEG_FIGURE_DIR", str(OUTPUT_DIR / "figures")))
PLOT_FORMATS = _env_list("PLOT_FORMATS", ["pdf", "png"])
PLOT_COLOR = _env_bool("PLOT_COLOR", True)
PLOT_DPI = int(os.environ.get("PLOT_DPI", "300"))
PLOT_MAX_FIGURES_PER_RUN = int(os.environ.get("PLOT_MAX_FIGURES_PER_RUN", "1"))
PLOT_THRESHOLD_METHODS = _env_list(
    "PLOT_THRESHOLD_METHODS",
    ["boxplot_upper", "bootstrap_upper", "boopi_upper"],
)
PLOT_DECISION_METHOD = os.environ.get("PLOT_DECISION_METHOD", "boxplot_upper").strip()
PLOT_SUBJECT = os.environ.get("PLOT_SUBJECT", "").strip() or None
PLOT_RECORDING = os.environ.get("PLOT_RECORDING", "").strip() or None
SAVE_PLOT_DATA = _env_bool("SAVE_PLOT_DATA", True)
if MAKE_ARTICLE_PLOTS:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

# Scaled arrays created during model fitting are memmaps.  Put them under the
# cache root by default instead of /tmp, so they live on the SSD path you chose.
os.environ.setdefault("SCALED_MEMMAP_DIR", str(CACHE_ROOT / "_scaled_memmaps"))
Path(os.environ["SCALED_MEMMAP_DIR"]).mkdir(parents=True, exist_ok=True)

SUBJECTS_ENV = _env_list("SUBJECTS", [])
SUBJECTS: Optional[Sequence[str]] = SUBJECTS_ENV or None

# Article used 2 s non-overlapping epochs; majority means >= about 1 s ictal
# overlap in a 2 s window.  Scoring itself still uses standardized seizure events.
WINDOW_SEC = float(os.environ.get("WINDOW_SEC", "2.0"))
STEP_SEC = float(os.environ.get("STEP_SEC", "2.0"))
LABEL_RULE = os.environ.get("LABEL_RULE", "majority")

MAX_RECORDINGS_PER_SUBJECT: Optional[int] = _env_optional_int("MAX_RECORDINGS_PER_SUBJECT")
MAX_TOTAL_DURATION_SEC: Optional[float] = _env_optional_float("MAX_TOTAL_DURATION_SEC")

# Use the full 18-channel BIDS bipolar montage for article-comparison runs.
# Reduced sets are meant as explicit performance/channel ablations.
CHANNEL_SET = os.environ.get("CHANNEL_SET", "full").strip().lower()
if CHANNEL_SET in {"full", "18", "article", "article18"}:
    SELECTED_CHANNELS = proc.CHB_MIT_BIPOLAR_CHANNELS
elif CHANNEL_SET in {"temporal_midline", "reduced10", "10"}:
    SELECTED_CHANNELS = proc.CHB_MIT_REDUCED_TEMPORAL_MIDLINE_CHANNELS
elif CHANNEL_SET in {"temporal", "temporal_only", "reduced8", "8"}:
    SELECTED_CHANNELS = proc.CHB_MIT_REDUCED_TEMPORAL_ONLY_CHANNELS
else:
    raise ValueError(
        "CHANNEL_SET must be one of: full, temporal_midline/reduced10, temporal_only/reduced8."
    )

# Two strongest full-dimensional feature packages from the PT-BR article table.
FEATURE_PACKAGES = _env_list("FEATURE_PACKAGES", ["article_dt_df", "article_vc_dt_df"])

ARTICLE_N_TRAIN_FILES = int(os.environ.get("ARTICLE_N_TRAIN_FILES", "4"))
ARTICLE_MIN_SUBJECT_SEIZURES = int(os.environ.get("ARTICLE_MIN_SUBJECT_SEIZURES", "1"))
REQUIRE_FUTURE_TEST_SEIZURE = _env_bool("REQUIRE_FUTURE_TEST_SEIZURE", False)
KEEP_DETAILS = _env_bool("KEEP_DETAILS", False)

# ---------------------------------------------------------------------------
# Models to run
# ---------------------------------------------------------------------------
RUN_PCA = _env_bool("RUN_PCA", True)
RUN_AUTOENCODER = _env_bool("RUN_AUTOENCODER", True)
RUN_VAE = _env_bool("RUN_VAE", True)
RUN_FEATURE_VAE_LSTM_ABLATION = _env_bool("RUN_FEATURE_VAE_LSTM_ABLATION", False)
# Raw is the main sequence model, but it is much heavier.  Run it in a separate
# process by setting RUN_RAW_VAE_LSTM_ARTICLE=1 after feature experiments finish.
RUN_RAW_VAE_LSTM_ARTICLE = _env_bool("RUN_RAW_VAE_LSTM_ARTICLE", False)
RUN_SUBJECT_INDEPENDENT = _env_bool("RUN_SUBJECT_INDEPENDENT", False)

NN_EPOCHS = int(os.environ.get("NN_EPOCHS", "60"))
NN_BATCH_SIZE = int(os.environ.get("NN_BATCH_SIZE", "256"))
NN_PATIENCE = int(os.environ.get("NN_PATIENCE", "10"))
NN_MIN_EPOCHS = int(os.environ.get("NN_MIN_EPOCHS", "10"))
MAX_TRAIN_WINDOWS = int(os.environ.get("MAX_TRAIN_WINDOWS", "50000"))
PCA_MAX_TRAIN_WINDOWS = _env_optional_int("PCA_MAX_TRAIN_WINDOWS", MAX_TRAIN_WINDOWS)
SEQ_LEN = int(os.environ.get("SEQ_LEN", "5"))
AE_HIDDEN_LAYERS = int(os.environ.get("AE_HIDDEN_LAYERS", "3"))

# ---------------------------------------------------------------------------
# Evaluation settings
# ---------------------------------------------------------------------------
threshold_cfg = exp.ThresholdConfig(
    method=os.environ.get("THRESHOLD_METHOD", "all"),
    quantile=_env_optional_float("THRESHOLD_QUANTILE"),
    article_p98_quantile=float(os.environ.get("ARTICLE_P98_QUANTILE", "0.98")),
    alpha=float(os.environ.get("THRESHOLD_ALPHA", "1e-3")),
    n_boot=int(os.environ.get("THRESHOLD_N_BOOT", "1000")),
    block_size=int(os.environ.get("THRESHOLD_BLOCK_SIZE", "60")),
    boxplot_w=float(os.environ.get("BOXPLOT_W", "1.5")),
    window_sec=WINDOW_SEC,
)

post_cfg = exp.PostProcessConfig(
    smooth_width=int(os.environ.get("SMOOTH_WIDTH", "1")),
    persistence=int(os.environ.get("PERSISTENCE", "1")),
    threshold_direction="high",
    baseline_subtract_width=_env_optional_int("BASELINE_SUBTRACT_WIDTH", 900),
)

event_cfg = exp.EventConfig(
    tolerance_start=float(os.environ.get("EVENT_TOLERANCE_START", "30.0")),
    tolerance_end=float(os.environ.get("EVENT_TOLERANCE_END", "60.0")),
    min_overlap=float(os.environ.get("EVENT_MIN_OVERLAP", "0.0")),
    max_event_duration=float(os.environ.get("EVENT_MAX_DURATION", str(5 * 60.0))),
    min_duration_between_events=float(os.environ.get("EVENT_MIN_GAP", "90.0")),
)

nn_train_cfg = algorithms.TrainConfig(
    batch_size=NN_BATCH_SIZE,
    val_fraction=float(os.environ.get("NN_VAL_FRACTION", "0.10")),
    patience=NN_PATIENCE,
    min_epochs=NN_MIN_EPOCHS,
    max_train_windows=MAX_TRAIN_WINDOWS,
)

article_cfg = exp.ArticleSequentialConfig(
    n_train_files=ARTICLE_N_TRAIN_FILES,
    scaler_method=os.environ.get("SCALER_METHOD", "standard"),
)
article_cfg_nn = replace(article_cfg, fit_kwargs={"epochs": NN_EPOCHS, "cfg": nn_train_cfg})
article_cfg_vae = replace(
    article_cfg,
    fit_kwargs={"epochs": NN_EPOCHS, "cfg": nn_train_cfg},
    score_kwargs={"score_type": "recon_mse"},
)
article_cfg_feature_vae_lstm = replace(
    article_cfg,
    fit_kwargs={"epochs_vae": NN_EPOCHS, "epochs_pred": NN_EPOCHS, "cfg": nn_train_cfg},
    score_kwargs={"score_type": "feature_pred_mse"},
)
RAW_SCORE_TYPE = os.environ.get("RAW_SCORE_TYPE", "latent_pred_mse")
article_cfg_raw_vae_lstm = replace(
    article_cfg,
    fit_kwargs={"epochs_vae": NN_EPOCHS, "epochs_pred": NN_EPOCHS, "cfg": nn_train_cfg},
    # latent_pred_mse is the safest default for raw VAE-LSTM runs: it scores
    # prediction error directly in latent space and avoids reconstructing every
    # raw target window during evaluation. Set RAW_SCORE_TYPE=pred_recon_nll
    # only for the heavier reconstruction-NLL operating point.
    score_kwargs={"score_type": RAW_SCORE_TYPE},
)

subject_independent_split_cfg = exp.SplitConfig(
    scaler_method=os.environ.get("SI_SCALER_METHOD", "standard"),
    normal_only_train=_env_bool("SI_NORMAL_ONLY_TRAIN", False),
    calibration_fraction=float(os.environ.get("SI_CALIBRATION_FRACTION", "0.25")),
    min_calibration_records=int(os.environ.get("SI_MIN_CALIBRATION_RECORDS", "1")),
    allow_calibration_reuse=_env_bool("SI_ALLOW_CALIBRATION_REUSE", True),
)
subject_independent_split_cfg_nn = replace(
    subject_independent_split_cfg,
    fit_kwargs={"epochs": NN_EPOCHS, "cfg": nn_train_cfg},
)
subject_independent_split_cfg_vae = replace(
    subject_independent_split_cfg_nn,
    score_kwargs={"score_type": "recon_mse"},
)
subject_independent_split_cfg_vae_lstm = replace(
    subject_independent_split_cfg,
    fit_kwargs={"epochs_vae": NN_EPOCHS, "epochs_pred": NN_EPOCHS, "cfg": nn_train_cfg},
    score_kwargs={"score_type": "feature_pred_mse"},
)


# ---------------------------------------------------------------------------
# Loading / reporting helpers
# ---------------------------------------------------------------------------
def _load_records(feature_type: str, *, representation: str = "features"):
    cache_name = f"{representation}_{feature_type}_{CHANNEL_SET}_{WINDOW_SEC:g}s_{STEP_SEC:g}s"
    return proc.load_bids_dataset(
        BIDS_ROOT,
        subjects=SUBJECTS,
        representation=representation,
        feature_type=feature_type,
        window_sec=WINDOW_SEC,
        step_sec=STEP_SEC,
        selected_channels=SELECTED_CHANNELS,
        label_rule=LABEL_RULE,  # type: ignore[arg-type]
        bandpass=proc.DEFAULT_BANDPASS,
        notch_freqs=proc.DEFAULT_NOTCH_FREQS,
        artifact_z_clip=float(os.environ.get("ARTIFACT_Z_CLIP", "30.0")),
        cache_dir=CACHE_ROOT / cache_name,
        max_recordings_per_subject=MAX_RECORDINGS_PER_SUBJECT,
        max_total_duration_sec=MAX_TOTAL_DURATION_SEC,
    )


if not BIDS_ROOT.exists():
    raise FileNotFoundError(f"BIDS_ROOT does not exist: {BIDS_ROOT}. Set BIDS_ROOT=/path/to/BIDS_CHB-MIT.")


def save_table(name: str, df: pd.DataFrame) -> None:
    path = OUTPUT_DIR / f"{name}.csv"
    df.to_csv(path, index=False)
    print(f"saved: {path}", flush=True)


def _safe_name(name: str) -> str:
    return name.replace("/", "_").replace(" ", "_").replace("+", "plus")


combined_rows: List[pd.DataFrame] = []


def flush_combined_summary() -> None:
    if not combined_rows:
        return
    combined_summary = pd.concat(combined_rows, ignore_index=True)
    save_table("combined_summary", combined_summary)


def show_summary(label: str, result: dict[str, Any]) -> None:
    print(f"\n=== {label} ===", flush=True)
    summary = result.get("summary_df", pd.DataFrame())
    display(summary)
    if isinstance(summary, pd.DataFrame) and not summary.empty:
        save_table(f"{_safe_name(label)}_summary", summary)

    for key in ["subject_df", "fold_df", "per_split_df", "skipped_df"]:
        df = result.get(key)
        if isinstance(df, pd.DataFrame) and not df.empty:
            save_table(f"{_safe_name(label)}_{key}", df)


def append_combined(label: str, result: dict[str, Any]) -> None:
    df = result.get("summary_df")
    if isinstance(df, pd.DataFrame) and not df.empty:
        tmp = df.copy()
        tmp.insert(0, "run", label)
        tmp.insert(1, "protocol", result.get("protocol", "unknown"))
        combined_rows.append(tmp)
        flush_combined_summary()


def _method_pretty_name(method: str) -> str:
    labels = {
        "boxplot_upper": "Box-Plot",
        "bootstrap_upper": "P-Value",
        "boopi_upper": "BOOPI",
        "bootstrap_boxplot_upper": "Bootstrap Box-Plot",
        "empirical_upper": "Quantil empírico",
        "fp_target_composite_upper": "Comp. FP/24h",
        "bootstrap_composite_alarm_upper": "Bootstrap alarm",
        "article_p98": "P98",
        "p98": "P98",
        "quantile": "Quantil empírico",
        "barreto_pvalue": "P-Value",
        "barreto_boxplot": "Box-Plot",
        "mad_upper": "Robust MAD",
        "trimmed_boxplot_upper": "Trimmed Box-Plot",
        "trimmed_boopi_upper": "Trimmed BOOPI",
    }
    return labels.get(method, method.replace("_", " "))


def _method_linestyle(method: str):
    styles = {
        "boxplot_upper": (0, (5, 3)),
        "bootstrap_upper": (0, (8, 3, 2, 3)),
        "boopi_upper": (0, (1, 2)),
        "bootstrap_boxplot_upper": (0, (3, 2, 1, 2)),
        "empirical_upper": (0, (6, 2)),
        "fp_target_composite_upper": (0, (1, 1, 5, 2)),
        "article_p98": (0, (2, 2)),
        "mad_upper": (0, (4, 4)),
        "trimmed_boxplot_upper": (0, (5, 2, 1, 2)),
        "trimmed_boopi_upper": (0, (2, 1, 2, 1)),
    }
    return styles.get(method, "--")


def _model_title(label: str) -> Tuple[str, str]:
    low = label.lower()
    if "raw_vae_lstm" in low or "vae_lstm" in low:
        return "VAE-LSTM", "Comparação de limiares no VAE-LSTM"
    if "pca" in low:
        return "PCA", "Comparação de limiares no PCA"
    if "nlae" in low or "autoencoder" in low:
        return "NLAE", "Comparação de limiares no NLAE"
    if "vae" in low:
        return "VAE", "Comparação de limiares no VAE"
    return "Detector", "Comparação de limiares do detector"


def _configure_publication_style() -> None:
    if not HAVE_MATPLOTLIB:
        return
    plt.rcParams.update({  # type: ignore[union-attr]
        "font.family": "serif",
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "savefig.bbox": "tight",
    })


def _method_payloads_from_detail(detail: Mapping[str, Any]) -> Dict[str, Mapping[str, Any]]:
    return {
        str(k): v
        for k, v in detail.items()
        if isinstance(v, Mapping)
        and "threshold" in v
        and "test_scores_pp" in v
        and "test_pred" in v
    }


def _select_decision_method(method_payloads: Mapping[str, Mapping[str, Any]]) -> Optional[str]:
    candidates = [PLOT_DECISION_METHOD] + PLOT_THRESHOLD_METHODS + ["article_p98"] + list(method_payloads.keys())
    seen: set[str] = set()
    for m in candidates:
        if not m or m in seen:
            continue
        seen.add(m)
        if m in method_payloads:
            return m
    return None


def _finite_scores(score: Sequence[float]) -> np.ndarray:
    arr = np.asarray(score, dtype=np.float64)
    return arr[np.isfinite(arr)]


def _collect_plot_candidates(
    label: str,
    records: Sequence[proc.EEGRecording],
    result: Mapping[str, Any],
) -> List[Tuple[Tuple[float, ...], Mapping[str, Any], str, proc.EEGRecording]]:
    rec_by_name = {rec.name: rec for rec in records}
    candidates: List[Tuple[Tuple[float, ...], Mapping[str, Any], str, proc.EEGRecording]] = []

    for detail in result.get("details", []) or []:
        if not isinstance(detail, Mapping):
            continue
        subject = str(detail.get("subject", ""))
        if PLOT_SUBJECT is not None and subject != PLOT_SUBJECT:
            continue
        method_payloads = _method_payloads_from_detail(detail)
        if not method_payloads:
            continue
        decision_method = _select_decision_method(method_payloads)
        if decision_method is None:
            continue

        payload = method_payloads[decision_method]
        score_dict = payload.get("test_scores_pp", {})
        pred_dict = payload.get("test_pred", {})
        if not isinstance(score_dict, Mapping) or not isinstance(pred_dict, Mapping):
            continue

        for rec_name, scores in score_dict.items():
            rec = rec_by_name.get(str(rec_name))
            if rec is None:
                continue
            if PLOT_RECORDING is not None and PLOT_RECORDING not in rec.name:
                continue
            pred = pred_dict.get(rec.name)
            finite = _finite_scores(scores)
            if finite.size == 0 or pred is None:
                continue
            pred_arr = np.asarray(pred, dtype=bool)
            has_seizure = 1.0 if len(rec.seizure_events_sec) > 0 else 0.0
            has_alarm = 1.0 if int(np.sum(pred_arr)) > 0 else 0.0
            peak = float(np.nanmax(finite)) if finite.size else -np.inf
            requested_bonus = 1.0 if (PLOT_SUBJECT is not None or PLOT_RECORDING is not None) else 0.0
            priority = (requested_bonus, has_seizure, has_alarm, float(np.sum(pred_arr)), peak)
            candidates.append((priority, detail, decision_method, rec))

    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates


def _window_true_mask(rec: proc.EEGRecording) -> np.ndarray:
    try:
        y = np.asarray(rec.y, dtype=int)
        if y.shape[0] == rec.window_starts_sec.shape[0]:
            return y.astype(bool)
    except Exception:
        pass
    mask = np.zeros(rec.window_starts_sec.shape[0], dtype=bool)
    for i, (t0, t1) in enumerate(zip(rec.window_starts_sec, rec.window_ends_sec)):
        for s, e in rec.seizure_events_sec:
            if max(0.0, min(float(t1), float(e)) - max(float(t0), float(s))) > 0.0:
                mask[i] = True
                break
    return mask


def _make_threshold_figure(
    *,
    label: str,
    detail: Mapping[str, Any],
    decision_method: str,
    rec: proc.EEGRecording,
) -> Optional[Path]:
    if not HAVE_MATPLOTLIB:
        print("WARNING: matplotlib is not available; skipping article figures.", flush=True)
        return None

    method_payloads = _method_payloads_from_detail(detail)
    if decision_method not in method_payloads:
        return None
    decision_payload = method_payloads[decision_method]

    scores = np.asarray(decision_payload["test_scores_pp"][rec.name], dtype=np.float64)
    pred = np.asarray(decision_payload["test_pred"][rec.name], dtype=bool)
    starts = np.asarray(rec.window_starts_sec, dtype=np.float64)
    ends = np.asarray(rec.window_ends_sec, dtype=np.float64)
    n = min(len(scores), len(pred), len(starts), len(ends))
    if n == 0:
        return None
    scores = scores[:n]
    pred = pred[:n]
    starts = starts[:n]
    ends = ends[:n]
    centers = 0.5 * (starts + ends)

    threshold_methods = [m for m in PLOT_THRESHOLD_METHODS if m in method_payloads]
    if not threshold_methods:
        threshold_methods = [decision_method]
    thresholds = [(m, float(method_payloads[m]["threshold"])) for m in threshold_methods]

    _configure_publication_style()
    model_short, title = _model_title(label)
    fig, axes = plt.subplots(  # type: ignore[union-attr]
        2,
        1,
        figsize=(7.2, 4.8),
        gridspec_kw={"height_ratios": [1.45, 0.95], "hspace": 0.34},
        constrained_layout=False,
    )
    ax0, ax1 = axes

    for s, e in rec.seizure_events_sec:
        for ax in axes:
            ax.axvspan(float(s), float(e), color="0.86", alpha=0.9, zorder=0, linewidth=0)

    score_color = "#1f77b4" if PLOT_COLOR else "black"
    ax0.plot(centers, scores, color=score_color, linewidth=0.75, label=f"{model_short} score", zorder=3)
    for method, th in thresholds:
        ax0.axhline(
            th,
            color="black",
            linestyle=_method_linestyle(method),
            linewidth=0.95,
            label=f"{_method_pretty_name(method)} ({th:.3g})",
            zorder=2,
        )
    ax0.set_title(title, fontweight="bold", pad=6)
    ax0.set_ylabel("Score de anomalia")
    ax0.set_xlabel("Tempo (s)")
    ax0.text(-0.075, 1.06, "(a)", transform=ax0.transAxes, fontsize=12, fontweight="bold")

    finite = scores[np.isfinite(scores)]
    ymax_candidates = []
    if finite.size > 0:
        # Cap visual spikes to 99.5th percentile or max threshold * 2 so thresholds remain visible
        p99 = float(np.percentile(finite, 99.5))
        th_max = max((float(th) for _, th in thresholds), default=0.0)
        ymax_candidates.append(min(float(np.max(finite)), max(p99 * 1.5, th_max * 3.0, 1.0)))
    else:
        ymax_candidates.append(1.0)
    ymax_candidates.extend(float(th) for _, th in thresholds)
    ymax = max(ymax_candidates)
    ymin = min(0.0, float(np.min(finite)) if finite.size else 0.0)
    pad = 0.06 * max(ymax - ymin, 1e-12)
    ax0.set_ylim(ymin - pad, ymax + pad)
    ax0.set_xlim(0.0, max(float(rec.duration_sec), float(np.max(ends))))

    handles0 = [Line2D([0], [0], color=score_color, linewidth=0.8, label=f"{model_short} score")]  # type: ignore[misc]
    if rec.seizure_events_sec:
        handles0.append(Patch(facecolor="0.86", edgecolor="0.86", label="Crises reais"))  # type: ignore[misc]
    for method, th in thresholds:
        handles0.append(Line2D(  # type: ignore[misc]
            [0], [0], color="black", linestyle=_method_linestyle(method), linewidth=0.95,
            label=f"{_method_pretty_name(method)} ({th:.3g})",
        ))
    ax0.legend(handles=handles0, loc="upper right", frameon=True, framealpha=1.0, borderpad=0.35)

    x_step = np.r_[starts, ends[-1]]
    y_step = np.r_[pred.astype(float), float(pred[-1])]
    ax1.step(x_step, y_step, where="post", color="black", linewidth=1.25, label="Alarme")
    ax1.set_title("Decisão final do sistema", fontweight="bold", pad=6)
    ax1.set_xlabel("Tempo (s)")
    ax1.set_yticks([0.0, 1.0])
    ax1.set_yticklabels(["Normal", "Crise"])
    ax1.set_ylim(-0.15, 1.15)
    ax1.set_xlim(ax0.get_xlim())
    ax1.grid(axis="y", linestyle=(0, (4, 4)), linewidth=0.7, color="0.75")
    ax1.text(-0.075, 1.06, "(b)", transform=ax1.transAxes, fontsize=12, fontweight="bold")
    handles1 = [Line2D([0], [0], color="black", linewidth=1.25, label="Alarme")]  # type: ignore[misc]
    if rec.seizure_events_sec:
        handles1.append(Patch(facecolor="0.86", edgecolor="0.86", label="Crises reais"))  # type: ignore[misc]
    ax1.legend(handles=handles1, loc="upper right", frameon=True, framealpha=1.0, borderpad=0.35)

    for ax in axes:
        ax.tick_params(top=True, right=True)
        for spine in ax.spines.values():
            spine.set_linewidth(0.8)

    fig_name_base = _safe_name(f"{label}_{detail.get('subject', rec.subject)}_{rec.name}_{decision_method}_thresholds")
    first_path: Optional[Path] = None
    for fmt in PLOT_FORMATS:
        fmt = fmt.lower().lstrip(".")
        out_path = PLOT_DIR / f"{fig_name_base}.{fmt}"
        if fmt in {"png", "jpg", "jpeg", "tif", "tiff"}:
            fig.savefig(out_path, dpi=PLOT_DPI)
        else:
            fig.savefig(out_path)
        print(f"saved figure: {out_path}", flush=True)
        if first_path is None:
            first_path = out_path
    plt.close(fig)  # type: ignore[union-attr]

    if SAVE_PLOT_DATA:
        true_mask = _window_true_mask(rec)[:n]
        trace_df = pd.DataFrame({
            "time_center_sec": centers,
            "window_start_sec": starts,
            "window_end_sec": ends,
            "score": scores,
            "alarm": pred.astype(int),
            "ground_truth_window": true_mask.astype(int),
        })
        trace_path = PLOT_DIR / f"{fig_name_base}_trace.csv"
        trace_df.to_csv(trace_path, index=False)
        th_df = pd.DataFrame({"method": [m for m, _ in thresholds], "threshold": [th for _, th in thresholds]})
        th_path = PLOT_DIR / f"{fig_name_base}_thresholds.csv"
        th_df.to_csv(th_path, index=False)
        print(f"saved figure data: {trace_path}", flush=True)

    return first_path


def maybe_make_article_plots(label: str, records: Sequence[proc.EEGRecording], result: Mapping[str, Any]) -> None:
    if not MAKE_ARTICLE_PLOTS:
        return
    if not HAVE_MATPLOTLIB:
        print("WARNING: MAKE_ARTICLE_PLOTS=1 but matplotlib is unavailable; no plots were generated.", flush=True)
        return
    details = result.get("details", []) or []
    if not details:
        print(
            "WARNING: no detail payloads available for plotting. "
            "The script automatically requests details when MAKE_ARTICLE_PLOTS=1; "
            "check that the current experiments.py supports keep_details.",
            flush=True,
        )
        return

    candidates = _collect_plot_candidates(label, records, result)
    if not candidates:
        print(f"WARNING: no valid plotting candidate found for {label}.", flush=True)
        return

    n_make = max(0, min(int(PLOT_MAX_FIGURES_PER_RUN), len(candidates)))
    made_keys: set[Tuple[str, str]] = set()
    made = 0
    for _, detail, decision_method, rec in candidates:
        key = (str(detail.get("subject", rec.subject)), rec.name)
        if key in made_keys:
            continue
        made_keys.add(key)
        _make_threshold_figure(label=label, detail=detail, decision_method=decision_method, rec=rec)
        made += 1
        if made >= n_make:
            break


def run_article_model(
    label: str,
    records: Sequence[proc.EEGRecording],
    model_factory: Callable[[], Any],
    *,
    cfg: exp.ArticleSequentialConfig,
) -> None:
    print(f"\nRunning {label}...", flush=True)
    result = exp.run_article_open_set_sequential(
        records,
        model_factory=model_factory,
        article_cfg=cfg,
        threshold_cfg=threshold_cfg,
        post_cfg=post_cfg,
        event_cfg=event_cfg,
        min_subject_seizures=ARTICLE_MIN_SUBJECT_SEIZURES,
        require_future_test_seizure=REQUIRE_FUTURE_TEST_SEIZURE,
        keep_details=(KEEP_DETAILS or MAKE_ARTICLE_PLOTS),
    )
    show_summary(label, result)
    append_combined(label, result)
    maybe_make_article_plots(label, records, result)
    del result
    clear_runtime_memory()


def run_subject_independent_model(
    label: str,
    records: Sequence[proc.EEGRecording],
    model_factory: Callable[[], Any],
    *,
    split_cfg: exp.SplitConfig,
) -> None:
    print(f"\nRunning {label}...", flush=True)
    result = exp.run_repeated_group_split(
        records,
        model_factory=model_factory,
        n_repeats=int(os.environ.get("SI_N_REPEATS", "50")),
        test_size=float(os.environ.get("SI_TEST_SIZE", "0.20")),
        threshold_cfg=threshold_cfg,
        post_cfg=post_cfg,
        event_cfg=event_cfg,
        split_cfg=split_cfg,
        seed=int(os.environ.get("SI_SEED", "42")),
        require_test_seizure=_env_bool("SI_REQUIRE_TEST_SEIZURE", True),
        keep_details=KEEP_DETAILS,
    )
    show_summary(label, result)
    append_combined(label, result)
    del result
    clear_runtime_memory()


# ---------------------------------------------------------------------------
# Main experiments: one feature package at a time
# ---------------------------------------------------------------------------
print(
    f"Configuration: window={WINDOW_SEC:g}s step={STEP_SEC:g}s | channel_set={CHANNEL_SET} "
    f"({len(SELECTED_CHANNELS)} channels) | keep_details={KEEP_DETAILS} | "
    f"make_plots={MAKE_ARTICLE_PLOTS}",
    flush=True,
)
print(f"SCALED_MEMMAP_DIR={os.environ['SCALED_MEMMAP_DIR']}", flush=True)
if MAKE_ARTICLE_PLOTS:
    print(f"FIGURE_DIR={PLOT_DIR}", flush=True)

RUN_ANY_FEATURE_MODEL = RUN_PCA or RUN_AUTOENCODER or RUN_VAE or RUN_FEATURE_VAE_LSTM_ABLATION

if not RUN_ANY_FEATURE_MODEL:
    print("Skipping feature-package loading because all feature models are disabled.", flush=True)
else:
    for pkg in tqdm(FEATURE_PACKAGES, desc="Feature packages", unit="package", dynamic_ncols=True):
        print(f"\nLoading feature package: {pkg}", flush=True)
        recs = _load_records(pkg, representation="features")
        input_dim = int(recs[0].X.shape[-1])
        pkg_label = _safe_name(pkg)
        print(
            f"  records: {len(recs)} | subjects: {len(proc.group_by_subject(recs))} | dim: {input_dim}",
            flush=True,
        )

        if RUN_PCA:
            label = f"article_personalized_{pkg_label}_pca99_spe"
            run_article_model(
                label,
                recs,
                model_factory=lambda: algorithms.PCADetector(
                    n_components=0.99,
                    score_type="spe",
                    max_train_windows=PCA_MAX_TRAIN_WINDOWS,
                ),
                cfg=article_cfg,
            )
            if RUN_SUBJECT_INDEPENDENT:
                si_label = f"subject_independent_{pkg_label}_pca99_spe"
                run_subject_independent_model(
                    si_label,
                    recs,
                    model_factory=lambda: algorithms.PCADetector(
                        n_components=0.99,
                        score_type="spe",
                        max_train_windows=PCA_MAX_TRAIN_WINDOWS,
                    ),
                    split_cfg=subject_independent_split_cfg,
                )

        if RUN_AUTOENCODER:
            label = f"article_personalized_{pkg_label}_nlae{AE_HIDDEN_LAYERS}"
            run_article_model(
                label,
                recs,
                model_factory=lambda input_dim=input_dim: algorithms.ArticleNLAEDetector(
                    input_dim=input_dim,
                    n_hidden_layers=AE_HIDDEN_LAYERS,
                    lr=float(os.environ.get("AE_LR", "1e-3")),
                ),
                cfg=article_cfg_nn,
            )
            if RUN_SUBJECT_INDEPENDENT:
                si_label = f"subject_independent_{pkg_label}_nlae{AE_HIDDEN_LAYERS}"
                run_subject_independent_model(
                    si_label,
                    recs,
                    model_factory=lambda input_dim=input_dim: algorithms.ArticleNLAEDetector(
                        input_dim=input_dim,
                        n_hidden_layers=AE_HIDDEN_LAYERS,
                        lr=float(os.environ.get("AE_LR", "1e-3")),
                    ),
                    split_cfg=subject_independent_split_cfg_nn,
                )

        if RUN_VAE:
            label = f"article_personalized_{pkg_label}_vae_recon"
            run_article_model(
                label,
                recs,
                model_factory=lambda input_dim=input_dim: algorithms.VAEDetector(
                    input_dim=input_dim,
                    latent_dim=int(os.environ.get("VAE_LATENT_DIM", "16")),
                    hidden_dims=(128, 64),
                    beta=float(os.environ.get("VAE_BETA", "1e-3")),
                    lr=float(os.environ.get("VAE_LR", "1e-3")),
                ),
                cfg=article_cfg_vae,
            )
            if RUN_SUBJECT_INDEPENDENT:
                si_label = f"subject_independent_{pkg_label}_vae_recon"
                run_subject_independent_model(
                    si_label,
                    recs,
                    model_factory=lambda input_dim=input_dim: algorithms.VAEDetector(
                        input_dim=input_dim,
                        latent_dim=int(os.environ.get("VAE_LATENT_DIM", "16")),
                        hidden_dims=(128, 64),
                        beta=float(os.environ.get("VAE_BETA", "1e-3")),
                        lr=float(os.environ.get("VAE_LR", "1e-3")),
                    ),
                    split_cfg=subject_independent_split_cfg_vae,
                )

        if RUN_FEATURE_VAE_LSTM_ABLATION:
            label = f"article_personalized_{pkg_label}_feature_vae_lstm_ablation"
            run_article_model(
                label,
                recs,
                model_factory=lambda input_dim=input_dim: algorithms.VAELSTMDetector(
                    input_dim=input_dim,
                    seq_len=SEQ_LEN,
                    latent_dim=int(os.environ.get("VAE_LSTM_LATENT_DIM", "16")),
                    vae_hidden=(128, 64),
                    pred_hidden=64,
                    pred_layers=1,
                    beta=float(os.environ.get("VAE_LSTM_BETA", "1e-3")),
                    lr_vae=float(os.environ.get("VAE_LSTM_LR_VAE", "1e-3")),
                    lr_pred=float(os.environ.get("VAE_LSTM_LR_PRED", "1e-3")),
                ),
                cfg=article_cfg_feature_vae_lstm,
            )

        # Release this package before moving to the next feature family.
        del recs
        clear_runtime_memory()

# Raw VAE-LSTM is loaded after all feature packages and only if explicitly enabled.
if RUN_RAW_VAE_LSTM_ARTICLE:
    print("\nLoading raw-window records for article-style raw VAE-LSTM...", flush=True)
    print(
        f"  raw settings: device={getattr(algorithms, 'DEVICE', 'unknown')} | "
        f"score_type={RAW_SCORE_TYPE} | seq_len={SEQ_LEN} | batch={NN_BATCH_SIZE} | "
        f"max_train_windows={MAX_TRAIN_WINDOWS}",
        flush=True,
    )
    raw_recs = _load_records("raw_windows", representation="raw")
    print(
        f"  raw records: {len(raw_recs)} | subjects: {len(proc.group_by_subject(raw_recs))} "
        f"| window shape: {raw_recs[0].X.shape[1:]}",
        flush=True,
    )
    label = "article_personalized_raw_vae_lstm"
    run_article_model(
        label,
        raw_recs,
        model_factory=lambda: algorithms.VAELSTMArticleDetector(
            seq_len=SEQ_LEN,
            latent_dim=int(os.environ.get("RAW_VAE_LSTM_LATENT_DIM", "16")),
            conv_channels=tuple(int(x) for x in os.environ.get("RAW_VAE_CONV_CHANNELS", "16,32,64").split(",")),
            vae_hidden=int(os.environ.get("RAW_VAE_HIDDEN", "128")),
            pred_hidden=int(os.environ.get("RAW_PRED_HIDDEN", "64")),
            pred_layers=int(os.environ.get("RAW_PRED_LAYERS", "1")),
            pred_dropout=float(os.environ.get("RAW_PRED_DROPOUT", "0.0")),
            score_aggregation=os.environ.get("RAW_SCORE_AGGREGATION", "sum"),  # type: ignore[arg-type]
            window_attr="X",
        ),
        cfg=article_cfg_raw_vae_lstm,
    )
    del raw_recs
    clear_runtime_memory()

flush_combined_summary()
print("\nCompleted article-style Open-Set sequential evaluation with SzCORE-compatible metrics.", flush=True)
