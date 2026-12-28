WEATHER-ONLY BASELINE PATCH

Purpose:
  Train a quick, honest baseline from your real district-season yield data and
  real 18-dekad ERA5 weather data. It does not pretend to be a CNN/LSTM or use
  the single Faisalabad satellite preview as full-coverage satellite input.

Install into the project:
  Extract this ZIP into the root folder of crop-yield-prediction and merge folders.
  It adds: src/models/train_weather_baseline.py

Run:
  python -m src.models.train_weather_baseline

Expected input files:
  data/processed/yield.csv
  data/processed/weather_dekad.csv
  configs/config.yaml with split train=[2020,2021,2022], validation=[2023], test=[2024]

Outputs:
  reports/models/weather_only/selected_model.joblib
  reports/models/weather_only/selection.json
  reports/models/full/predictions_train_val.csv
  reports/metrics/test_predictions_full.csv
  reports/metrics/weather_only_metrics.csv

Dashboard (after successful model run):
  streamlit run app/streamlit_app.py

Scope:
  Seasonal aggregate weather features + district ID; train 2020-2022,
  validation 2023, held-out test 2024. This is a weather-only baseline, not a
  multimodal deep-learning result.
