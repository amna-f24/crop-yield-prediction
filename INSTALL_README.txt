CROP YIELD PROJECT - FINAL PATCH

This is a PATCH, not a replacement for the full project archive.
Copy/merge these paths into your existing crop-yield-prediction folder:
  app/streamlit_app.py
  src/models/train_weather_baseline.py
  src/models/__init__.py

The weather-only model has already been trained in the user's project. Do not retrain unless needed.
To launch the refreshed dashboard from the project root with the virtual environment active:
  python -m streamlit run app/streamlit_app.py

If prediction output files are missing, first run:
  python -m src.models.train_weather_baseline

Dashboard input files:
  reports/models/full/predictions_train_val.csv
  reports/metrics/test_predictions_full.csv

The current trained model is weather-only. The separately processed Sentinel-2 Faisalabad sample was not used as model input. CNN-LSTM is not included in this patch.
The original ZIP was structurally valid but its README and dashboard were older than the latest real-data work. Keep the existing data/, configs/, reports/, and other project folders; this patch only replaces/adds the files listed above.
