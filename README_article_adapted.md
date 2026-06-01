# Article-style EEG benchmark adaptation

This folder contains adapted versions of the project files:

- `processing_new.py`: adds PT-BR article feature packages VC, DT, DF, VC+DT, VC+DF, DT+DF, and VC+DT+DF.
- `algorithms.py`: adds `ArticleNLAEDetector`, a logistic-hidden-layer MLP autoencoder with the article's 1/3-hidden-layer style.
- `experiments.py`: adds `ArticleSequentialConfig`, article-style Open-Set sequential training/evaluation functions, and an `article_p98` threshold alias.
- `lab_eeg_article_adapted.py`: a runnable experiment script centered on BIDS CHB-MIT, article feature packages, article sequential splitting, and SzCORE-compatible scoring.

## Default experiment

The default runner uses:

- 2 s non-overlapping windows (`WINDOW_SEC=2`, `STEP_SEC=2`)
- feature packages: `article_dt_df` and `article_vc_dt_df`
- personalized article split: first 4 chronological recordings for training, all later recordings for testing
- Open-Set training assumption: the first recordings are used as training data without removing ictal windows
- thresholds: the original threshold family (`THRESHOLD_METHOD=all`) plus the article P98 operating point (`article_p98`)
- scoring: the existing sample/event SzCORE-style scoring functions

Run from this folder or copy the files into your repo/lib layout:

```bash
BIDS_ROOT=/path/to/BIDS_CHB-MIT WINDOW_SEC=2 STEP_SEC=2 ARTICLE_N_TRAIN_FILES=4 python lab_eeg_article_adapted.py
```

## Progress bars

The runner now shows progress during BIDS loading, feature-package iteration, subject-level sequential evaluation, and neural-network training epochs. In a plain terminal this uses `tqdm`; in notebook-like environments it falls back to the appropriate `tqdm.auto` display.

## Useful toggles

```bash
# Run only one feature package
FEATURE_PACKAGES=article_df python lab_eeg_article_adapted.py

# Run only the article P98 operating point, instead of the full threshold family
THRESHOLD_METHOD=article_p98 python lab_eeg_article_adapted.py

# Use the two default top full-dimensional article packages
FEATURE_PACKAGES=article_dt_df,article_vc_dt_df python lab_eeg_article_adapted.py

# Disable raw VAE-LSTM for a faster feature-only run
RUN_RAW_VAE_LSTM_ARTICLE=0 python lab_eeg_article_adapted.py

# Enable feature VAE-LSTM only as an ablation
RUN_FEATURE_VAE_LSTM_ABLATION=1 python lab_eeg_article_adapted.py

# Run subject-independent repeated grouped Monte Carlo separately
RUN_SUBJECT_INDEPENDENT=1 SI_N_REPEATS=50 python lab_eeg_article_adapted.py
```

## Feature package names

Accepted article feature names:

- `article_vc` or `vc`
- `article_dt` or `dt`
- `article_df` or `df`
- `article_vc_dt` or `vc_dt`
- `article_vc_df` or `vc_df`
- `article_dt_df` or `dt_df`
- `article_vc_dt_df`, `article_all`, or `vc_dt_df`

Raw-window sequence models must use `representation="raw"`; engineered-feature models must use `representation="features"`.
