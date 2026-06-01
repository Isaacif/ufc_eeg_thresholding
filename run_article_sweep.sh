#!/usr/bin/env bash
# Article-style EEG experiment sweep with two post-processing operating points.
#
# What this script does:
#   1. runs feature-based models first;
#   2. runs raw VAE-LSTM only after feature runs finish;
#   3. sweeps only two post-processing settings:
#          PERSISTENCE=3, SMOOTH_WIDTH=1
#          PERSISTENCE=5, SMOOTH_WIDTH=3
#   4. uses CHANNEL_SET=temporal_midline by default;
#   5. saves each run in an isolated folder so previous results are not touched;
#   6. starts a fresh Python process per run to release RAM/VRAM between runs.
#
# Typical use:
#   chmod +x run_article_sweep_two_points.sh
#   ./run_article_sweep_two_points.sh
#
# Useful overrides:
#   BIDS_ROOT=/mnt/storage/BIDS_CHB-MIT ./run_article_sweep_two_points.sh
#   RUN_FEATURE_SWEEP=0 RUN_RAW_SWEEP=1 ./run_article_sweep_two_points.sh
#   FEATURE_PACKAGE_VALUES="article_dt_df" ./run_article_sweep_two_points.sh

set -uo pipefail

# Avoid OSError: [Errno 24] Too many open files when many memmaps are opened.
ulimit -n 16384 2>/dev/null || true

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$SCRIPT_DIR}"
PYTHON_SCRIPT="${PYTHON_SCRIPT:-$PROJECT_DIR/lab_eeg_article_adapted.py}"

BIDS_ROOT="${BIDS_ROOT:-/mnt/storage/BIDS_CHB-MIT}"
CACHE_ROOT="${EEG_CACHE_ROOT:-$BIDS_ROOT/cache_article_open_set}"

RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
BASE_OUTPUT_DIR="${BASE_OUTPUT_DIR:-$BIDS_ROOT/results_article_sweep_temporal_midline_2points_$RUN_STAMP}"
STATUS_CSV="$BASE_OUTPUT_DIR/run_status.csv"

# Optional virtual environment. Leave VENV_PATH empty to skip activation.
VENV_PATH="${VENV_PATH:-/home/isaaclimadesousa/Documentos/ppgeti-res/.venv}"

# -----------------------------------------------------------------------------
# Global experiment setup
# -----------------------------------------------------------------------------
WINDOW_SEC="${WINDOW_SEC:-2}"
STEP_SEC="${STEP_SEC:-2}"
ARTICLE_N_TRAIN_FILES="${ARTICLE_N_TRAIN_FILES:-6}"
THRESHOLD_METHOD="${THRESHOLD_METHOD:-all_full}"
THRESHOLD_ALPHA="${THRESHOLD_ALPHA:-1e-3}"
THRESHOLD_N_BOOT="${THRESHOLD_N_BOOT:-1000}"
THRESHOLD_BLOCK_SIZE="${THRESHOLD_BLOCK_SIZE:-30}"
BOXPLOT_W="${BOXPLOT_W:-1.5}"

# Article-compatible z-score scaling.
SCALER_METHOD="${SCALER_METHOD:-standard}"

# Channel set: full | temporal_midline | temporal_only
# Default changed from full to temporal_midline for the reduced/channel-comparable run.
CHANNEL_SET="${CHANNEL_SET:-full}"

# Feature packages to run separately. Keep as space-separated values.
FEATURE_PACKAGE_VALUES="${FEATURE_PACKAGE_VALUES:-article_dt_df article_vc_dt_df}"

# Sweep exactly these two operating points. Format: persistence:smooth_width
POSTPROCESS_PAIRS="${POSTPROCESS_PAIRS:-5:3 10:3}"
RAW_POSTPROCESS_PAIRS="${RAW_POSTPROCESS_PAIRS:-$POSTPROCESS_PAIRS}"

# Plotting. Requires lab_eeg_article_adapted.py with MAKE_ARTICLE_PLOTS support.
MAKE_ARTICLE_PLOTS="${MAKE_ARTICLE_PLOTS:-1}"
KEEP_DETAILS="${KEEP_DETAILS:-$MAKE_ARTICLE_PLOTS}"
PLOT_THRESHOLD_METHODS="${PLOT_THRESHOLD_METHODS:-bootstrap_composite_alarm_upper,boopi_upper,boxplot_upper,bootstrap_boxplot_upper,mad_upper,trimmed_boxplot_upper,trimmed_boopi_upper,article_p98}"
PLOT_DECISION_METHOD="${PLOT_DECISION_METHOD:-bootstrap_composite_alarm_upper}"
PLOT_MAX_FIGURES_PER_RUN="${PLOT_MAX_FIGURES_PER_RUN:-3}"
PLOT_FORMATS="${PLOT_FORMATS:-pdf,png}"
PLOT_SUBJECT="${PLOT_SUBJECT:-}"
PLOT_RECORDING="${PLOT_RECORDING:-}"

# Model flags for feature-based runs.
RUN_FEATURE_SWEEP="${RUN_FEATURE_SWEEP:-1}"
RUN_PCA_FEATURE="${RUN_PCA_FEATURE:-1}"
RUN_AUTOENCODER_FEATURE="${RUN_AUTOENCODER_FEATURE:-1}"
RUN_VAE_FEATURE="${RUN_VAE_FEATURE:-1}"
RUN_FEATURE_VAE_LSTM_ABLATION="${RUN_FEATURE_VAE_LSTM_ABLATION:-0}"
RUN_SUBJECT_INDEPENDENT="${RUN_SUBJECT_INDEPENDENT:-0}"
SUBJECTS="${SUBJECTS:-sub-01,sub-03,sub-05,sub-07,sub-14,sub-18}"

# Raw VAE-LSTM run after feature-based runs.
RUN_RAW_SWEEP="${RUN_RAW_SWEEP:-1}"
RAW_SCORE_TYPE="${RAW_SCORE_TYPE:-pred_recon_nll}"
SEQ_LEN="${SEQ_LEN:-5}"
RAW_VAE_LSTM_LATENT_DIM="${RAW_VAE_LSTM_LATENT_DIM:-16}"
RAW_VAE_CONV_CHANNELS="${RAW_VAE_CONV_CHANNELS:-16,32,64}"
RAW_VAE_HIDDEN="${RAW_VAE_HIDDEN:-128}"
RAW_PRED_HIDDEN="${RAW_PRED_HIDDEN:-64}"
RAW_PRED_LAYERS="${RAW_PRED_LAYERS:-1}"
RAW_SCORE_AGGREGATION="${RAW_SCORE_AGGREGATION:-sum}"

# Training/resource limits for feature-based runs.
NN_EPOCHS="${NN_EPOCHS:-40}"
NN_BATCH_SIZE="${NN_BATCH_SIZE:-128}"
NN_PATIENCE="${NN_PATIENCE:-8}"
NN_MIN_EPOCHS="${NN_MIN_EPOCHS:-8}"
MAX_TRAIN_WINDOWS="${MAX_TRAIN_WINDOWS:-20000}"
PCA_MAX_TRAIN_WINDOWS="${PCA_MAX_TRAIN_WINDOWS:-50000}"
SCALER_MAX_ROWS="${SCALER_MAX_ROWS:-100000}"

# Slightly longer raw VAE-LSTM training. These override NN_* only for raw runs.
RAW_NN_EPOCHS="${RAW_NN_EPOCHS:-60}"
RAW_NN_PATIENCE="${RAW_NN_PATIENCE:-12}"
RAW_NN_MIN_EPOCHS="${RAW_NN_MIN_EPOCHS:-12}"
RAW_MAX_TRAIN_WINDOWS="${RAW_MAX_TRAIN_WINDOWS:-30000}"
RAW_NN_BATCH_SIZE="${RAW_NN_BATCH_SIZE:-128}"

# CPU/GPU stability controls.
FORCE_CPU="${FORCE_CPU:-0}"
TORCH_NUM_THREADS="${TORCH_NUM_THREADS:-2}"
TORCH_NUM_INTEROP_THREADS="${TORCH_NUM_INTEROP_THREADS:-1}"
OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-2}"

# Optional timeout; examples: RUN_TIMEOUT="8h" or empty for no timeout.
RUN_TIMEOUT="${RUN_TIMEOUT:-}"
RUN_COOLDOWN_SEC="${RUN_COOLDOWN_SEC:-20}"

# Drop Linux page cache between runs. Default off because it requires sudo and is
# usually unnecessary; process exit already releases actual RAM/VRAM.
DROP_CACHES_BETWEEN_RUNS="${DROP_CACHES_BETWEEN_RUNS:-0}"

# -----------------------------------------------------------------------------
# Setup
# -----------------------------------------------------------------------------
mkdir -p "$BASE_OUTPUT_DIR" "$CACHE_ROOT"

if [[ ! -f "$PYTHON_SCRIPT" ]]; then
  echo "ERROR: PYTHON_SCRIPT not found: $PYTHON_SCRIPT" >&2
  echo "Set PROJECT_DIR=/path/to/eeg_article_adapted or PYTHON_SCRIPT=/path/to/lab_eeg_article_adapted.py" >&2
  exit 2
fi

if [[ ! -d "$BIDS_ROOT" ]]; then
  echo "ERROR: BIDS_ROOT does not exist: $BIDS_ROOT" >&2
  exit 2
fi

if [[ -n "$VENV_PATH" && -f "$VENV_PATH/bin/activate" ]]; then
  # shellcheck disable=SC1090
  source "$VENV_PATH/bin/activate"
fi

printf 'timestamp,status,phase,run_id,feature_package,persistence,smooth_width,channel_set,output_dir,log_file,exit_code\n' > "$STATUS_CSV"

cat > "$BASE_OUTPUT_DIR/sweep_config.env" <<EOF_CONFIG
PROJECT_DIR=$PROJECT_DIR
PYTHON_SCRIPT=$PYTHON_SCRIPT
BIDS_ROOT=$BIDS_ROOT
CACHE_ROOT=$CACHE_ROOT
BASE_OUTPUT_DIR=$BASE_OUTPUT_DIR
WINDOW_SEC=$WINDOW_SEC
STEP_SEC=$STEP_SEC
ARTICLE_N_TRAIN_FILES=$ARTICLE_N_TRAIN_FILES
THRESHOLD_METHOD=$THRESHOLD_METHOD
THRESHOLD_ALPHA=$THRESHOLD_ALPHA
THRESHOLD_N_BOOT=$THRESHOLD_N_BOOT
THRESHOLD_BLOCK_SIZE=$THRESHOLD_BLOCK_SIZE
BOXPLOT_W=$BOXPLOT_W
SCALER_METHOD=$SCALER_METHOD
CHANNEL_SET=$CHANNEL_SET
FEATURE_PACKAGE_VALUES=$FEATURE_PACKAGE_VALUES
POSTPROCESS_PAIRS=$POSTPROCESS_PAIRS
RAW_POSTPROCESS_PAIRS=$RAW_POSTPROCESS_PAIRS
MAKE_ARTICLE_PLOTS=$MAKE_ARTICLE_PLOTS
KEEP_DETAILS=$KEEP_DETAILS
PLOT_THRESHOLD_METHODS=$PLOT_THRESHOLD_METHODS
PLOT_DECISION_METHOD=$PLOT_DECISION_METHOD
RUN_FEATURE_SWEEP=$RUN_FEATURE_SWEEP
RUN_RAW_SWEEP=$RUN_RAW_SWEEP
RAW_SCORE_TYPE=$RAW_SCORE_TYPE
SEQ_LEN=$SEQ_LEN
RAW_NN_EPOCHS=$RAW_NN_EPOCHS
RAW_NN_PATIENCE=$RAW_NN_PATIENCE
RAW_NN_MIN_EPOCHS=$RAW_NN_MIN_EPOCHS
RAW_MAX_TRAIN_WINDOWS=$RAW_MAX_TRAIN_WINDOWS
RAW_NN_BATCH_SIZE=$RAW_NN_BATCH_SIZE
EOF_CONFIG

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
safe_name() {
  local s="$1"
  s="${s// /_}"
  s="${s//\//_}"
  s="${s//\\/_}"
  s="${s//:/_}"
  s="${s//;/_}"
  s="${s//,/__}"
  echo "$s"
}

cleanup_between_runs() {
  sync || true

  if [[ "$DROP_CACHES_BETWEEN_RUNS" == "1" ]]; then
    if command -v sudo >/dev/null 2>&1; then
      sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches' || true
    fi
  fi

  if command -v free >/dev/null 2>&1; then
    free -h || true
  fi

  sleep "$RUN_COOLDOWN_SEC"
}

record_status() {
  local status="$1"
  local phase="$2"
  local run_id="$3"
  local feature_package="$4"
  local persistence="$5"
  local smooth_width="$6"
  local out_dir="$7"
  local log_file="$8"
  local exit_code="$9"

  printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
    "$(date -Is)" "$status" "$phase" "$run_id" "$feature_package" \
    "$persistence" "$smooth_width" "$CHANNEL_SET" "$out_dir" "$log_file" "$exit_code" \
    >> "$STATUS_CSV"
}

run_python_case() {
  local phase="$1"
  local feature_package="$2"
  local persistence="$3"
  local smooth_width="$4"
  shift 4

  local run_id
  if [[ "$phase" == "features" ]]; then
    run_id="features__${CHANNEL_SET}__$(safe_name "$feature_package")__p${persistence}__sw${smooth_width}"
  else
    run_id="raw_vae_lstm__${CHANNEL_SET}__p${persistence}__sw${smooth_width}__seq${SEQ_LEN}__$(safe_name "$RAW_SCORE_TYPE")"
  fi

  local run_dir="$BASE_OUTPUT_DIR/$run_id"
  local fig_dir="$run_dir/figures"
  local log_file="$run_dir/run.log"
  mkdir -p "$run_dir" "$fig_dir"

  cat > "$run_dir/run_metadata.env" <<EOF_META
phase=$phase
run_id=$run_id
feature_package=$feature_package
persistence=$persistence
smooth_width=$smooth_width
channel_set=$CHANNEL_SET
output_dir=$run_dir
figure_dir=$fig_dir
log_file=$log_file
EOF_META

  echo ""
  echo "======================================================================"
  echo "RUN: $run_id"
  echo "OUTPUT: $run_dir"
  echo "LOG: $log_file"
  echo "======================================================================"

  local status exit_code

  if [[ -n "$RUN_TIMEOUT" ]]; then
    timeout "$RUN_TIMEOUT" env "$@" python -u "$PYTHON_SCRIPT" 2>&1 | tee "$log_file"
    exit_code=${PIPESTATUS[0]}
  else
    env "$@" python -u "$PYTHON_SCRIPT" 2>&1 | tee "$log_file"
    exit_code=${PIPESTATUS[0]}
  fi

  if [[ "$exit_code" -eq 0 ]]; then
    status="OK"
  else
    status="FAIL"
  fi

  record_status "$status" "$phase" "$run_id" "$feature_package" "$persistence" "$smooth_width" "$run_dir" "$log_file" "$exit_code"
  cleanup_between_runs

  return 0
}

common_env_args() {
  printf '%s\0' \
    "PYTHONUNBUFFERED=1" \
    "MPLBACKEND=Agg" \
    "BIDS_ROOT=$BIDS_ROOT" \
    "EEG_CACHE_ROOT=$CACHE_ROOT" \
    "WINDOW_SEC=$WINDOW_SEC" \
    "STEP_SEC=$STEP_SEC" \
    "ARTICLE_N_TRAIN_FILES=$ARTICLE_N_TRAIN_FILES" \
    "THRESHOLD_METHOD=$THRESHOLD_METHOD" \
    "THRESHOLD_ALPHA=$THRESHOLD_ALPHA" \
    "THRESHOLD_N_BOOT=$THRESHOLD_N_BOOT" \
    "THRESHOLD_BLOCK_SIZE=$THRESHOLD_BLOCK_SIZE" \
    "BOXPLOT_W=$BOXPLOT_W" \
    "SCALER_METHOD=$SCALER_METHOD" \
    "CHANNEL_SET=$CHANNEL_SET" \
    "MAKE_ARTICLE_PLOTS=$MAKE_ARTICLE_PLOTS" \
    "KEEP_DETAILS=$KEEP_DETAILS" \
    "PLOT_THRESHOLD_METHODS=$PLOT_THRESHOLD_METHODS" \
    "PLOT_DECISION_METHOD=$PLOT_DECISION_METHOD" \
    "PLOT_MAX_FIGURES_PER_RUN=$PLOT_MAX_FIGURES_PER_RUN" \
    "PLOT_FORMATS=$PLOT_FORMATS" \
    "PLOT_SUBJECT=$PLOT_SUBJECT" \
    "PLOT_RECORDING=$PLOT_RECORDING" \
    "RUN_SUBJECT_INDEPENDENT=$RUN_SUBJECT_INDEPENDENT" \
    "PCA_MAX_TRAIN_WINDOWS=$PCA_MAX_TRAIN_WINDOWS" \
    "SUBJECTS=$SUBJECTS" \
    "SCALER_MAX_ROWS=$SCALER_MAX_ROWS" \
    "FORCE_CPU=$FORCE_CPU" \
    "TORCH_NUM_THREADS=$TORCH_NUM_THREADS" \
    "TORCH_NUM_INTEROP_THREADS=$TORCH_NUM_INTEROP_THREADS" \
    "OMP_NUM_THREADS=$OMP_NUM_THREADS" \
    "MKL_NUM_THREADS=$MKL_NUM_THREADS" \
    "OPENBLAS_NUM_THREADS=$OPENBLAS_NUM_THREADS" \
    "NUMEXPR_NUM_THREADS=$NUMEXPR_NUM_THREADS"
}

build_common_env_array() {
  COMMON_ENV=()
  while IFS= read -r -d '' item; do
    COMMON_ENV+=("$item")
  done < <(common_env_args)
}

parse_pair() {
  local pair="$1"
  PAIR_PERSISTENCE="${pair%%:*}"
  PAIR_SMOOTH="${pair##*:}"
  if [[ -z "$PAIR_PERSISTENCE" || -z "$PAIR_SMOOTH" || "$PAIR_PERSISTENCE" == "$PAIR_SMOOTH" && "$pair" != *:* ]]; then
    echo "ERROR: invalid pair '$pair'. Expected format persistence:smooth_width, e.g. 3:1" >&2
    exit 2
  fi
}

# -----------------------------------------------------------------------------
# Feature-based runs first
# -----------------------------------------------------------------------------
if [[ "$RUN_FEATURE_SWEEP" == "1" ]]; then
  read -r -a FEATURE_PACKAGES <<< "$FEATURE_PACKAGE_VALUES"
  read -r -a PAIRS <<< "$POSTPROCESS_PAIRS"

  for feature_package in "${FEATURE_PACKAGES[@]}"; do
    for pair in "${PAIRS[@]}"; do
      parse_pair "$pair"
      persistence="$PAIR_PERSISTENCE"
      smooth_width="$PAIR_SMOOTH"

      build_common_env_array
      run_id="features__${CHANNEL_SET}__$(safe_name "$feature_package")__p${persistence}__sw${smooth_width}"
      run_dir="$BASE_OUTPUT_DIR/$run_id"
      fig_dir="$run_dir/figures"

      run_python_case "features" "$feature_package" "$persistence" "$smooth_width" \
        "${COMMON_ENV[@]}" \
        "EEG_OUTPUT_DIR=$run_dir" \
        "EEG_FIGURE_DIR=$fig_dir" \
        "FEATURE_PACKAGES=$feature_package" \
        "PERSISTENCE=$persistence" \
        "SMOOTH_WIDTH=$smooth_width" \
        "NN_EPOCHS=$NN_EPOCHS" \
        "NN_BATCH_SIZE=$NN_BATCH_SIZE" \
        "NN_PATIENCE=$NN_PATIENCE" \
        "NN_MIN_EPOCHS=$NN_MIN_EPOCHS" \
        "MAX_TRAIN_WINDOWS=$MAX_TRAIN_WINDOWS" \
        "RUN_PCA=$RUN_PCA_FEATURE" \
        "RUN_AUTOENCODER=$RUN_AUTOENCODER_FEATURE" \
        "RUN_VAE=$RUN_VAE_FEATURE" \
        "RUN_FEATURE_VAE_LSTM_ABLATION=$RUN_FEATURE_VAE_LSTM_ABLATION" \
        "RUN_RAW_VAE_LSTM_ARTICLE=0"
    done
  done
fi

# -----------------------------------------------------------------------------
# Raw VAE-LSTM runs after feature-based runs
# -----------------------------------------------------------------------------
if [[ "$RUN_RAW_SWEEP" == "1" ]]; then
  read -r -a RAW_PAIRS <<< "$RAW_POSTPROCESS_PAIRS"

  for pair in "${RAW_PAIRS[@]}"; do
    parse_pair "$pair"
    persistence="$PAIR_PERSISTENCE"
    smooth_width="$PAIR_SMOOTH"

    build_common_env_array
    run_id="raw_vae_lstm__${CHANNEL_SET}__p${persistence}__sw${smooth_width}__seq${SEQ_LEN}__$(safe_name "$RAW_SCORE_TYPE")"
    run_dir="$BASE_OUTPUT_DIR/$run_id"
    fig_dir="$run_dir/figures"

    run_python_case "raw" "raw" "$persistence" "$smooth_width" \
      "${COMMON_ENV[@]}" \
      "EEG_OUTPUT_DIR=$run_dir" \
      "EEG_FIGURE_DIR=$fig_dir" \
      "PERSISTENCE=$persistence" \
      "SMOOTH_WIDTH=$smooth_width" \
      "RUN_PCA=0" \
      "RUN_AUTOENCODER=0" \
      "RUN_VAE=0" \
      "RUN_FEATURE_VAE_LSTM_ABLATION=0" \
      "RUN_RAW_VAE_LSTM_ARTICLE=1" \
      "RAW_SCORE_TYPE=$RAW_SCORE_TYPE" \
      "SEQ_LEN=$SEQ_LEN" \
      "RAW_VAE_LSTM_LATENT_DIM=$RAW_VAE_LSTM_LATENT_DIM" \
      "RAW_VAE_CONV_CHANNELS=$RAW_VAE_CONV_CHANNELS" \
      "RAW_VAE_HIDDEN=$RAW_VAE_HIDDEN" \
      "RAW_PRED_HIDDEN=$RAW_PRED_HIDDEN" \
      "RAW_PRED_LAYERS=$RAW_PRED_LAYERS" \
      "RAW_SCORE_AGGREGATION=$RAW_SCORE_AGGREGATION" \
      "NN_EPOCHS=$RAW_NN_EPOCHS" \
      "NN_BATCH_SIZE=$RAW_NN_BATCH_SIZE" \
      "NN_PATIENCE=$RAW_NN_PATIENCE" \
      "NN_MIN_EPOCHS=$RAW_NN_MIN_EPOCHS" \
      "MAX_TRAIN_WINDOWS=$RAW_MAX_TRAIN_WINDOWS"
  done
fi

# -----------------------------------------------------------------------------
# Final index
# -----------------------------------------------------------------------------
cat > "$BASE_OUTPUT_DIR/README_runs.txt" <<EOF_README
Sweep finished at: $(date -Is)
Base output: $BASE_OUTPUT_DIR
Status CSV: $STATUS_CSV

Post-processing pairs:
  $POSTPROCESS_PAIRS

Channel set:
  $CHANNEL_SET

Raw VAE-LSTM settings:
  RAW_SCORE_TYPE=$RAW_SCORE_TYPE
  SCALER_METHOD=$SCALER_METHOD
  SEQ_LEN=$SEQ_LEN
  RAW_NN_EPOCHS=$RAW_NN_EPOCHS
  RAW_NN_PATIENCE=$RAW_NN_PATIENCE
  RAW_NN_MIN_EPOCHS=$RAW_NN_MIN_EPOCHS
  RAW_MAX_TRAIN_WINDOWS=$RAW_MAX_TRAIN_WINDOWS

Each run has:
  run.log
  run_metadata.env
  CSV tables generated by lab_eeg_article_adapted.py
  figures/*.pdf and/or figures/*.png when MAKE_ARTICLE_PLOTS=1
  figures/*_trace.csv and figures/*_thresholds.csv when plotting is enabled

Feature runs were executed before raw VAE-LSTM runs to reduce memory pressure.
Memory/VRAM is released by ending each Python process between runs.
EOF_README

echo ""
echo "Sweep complete. Status: $STATUS_CSV"
echo "Base output directory: $BASE_OUTPUT_DIR"
