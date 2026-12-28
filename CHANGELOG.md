# Changelog

## 1.0.0
- Trained weather-only Ridge Regression and PyTorch LSTM on real 2020-2024 data.
- Added LSTM results to the Streamlit dashboard and fixed chart display issues.
- Final models do not use Sentinel-2 imagery; the CNN and CNN-LSTM code is not part of the reported results.
- Rewrote the README and removed extra files.
  
## 0.4.0
- Stage-limited features, baselines, CNN, LSTM and CNN-LSTM, one-time test evaluation, leave-one-year-out.
- Streamlit app with a labelled demo mode; `scripts/run_demo.py`; pipeline tests (69 tests in total).

## 0.3.0
- Boundaries, weather, Sentinel-2 export and time-series assembly (not yet run on real data).

## 0.2.0
- Yield PDF extraction, source selection, documented typo overrides, merged repeated tables, split guards.

## 0.1.0
- Scope, data format, folder structure, requirements.
