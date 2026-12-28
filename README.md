# Wheat Crop Yield Prediction

Wheat yield prediction for 36 districts of Punjab, Pakistan, using historical weather data.
ANN & DL semester project, NUTECH Islamabad.

**Team:** Eshal Azhar (F24607111), Amna Abubakar (F24607063), Pakeeza Tayyab (F24607083)

## Data
- Yield: Punjab Crop Reporting Service Rabi estimates, harvest years 2020-2024 (180 district-season records).
- Weather: ERA5 via the Open-Meteo Historical Weather API, 18 dekads per season
  (rainfall, solar radiation, max and min temperature, relative humidity).
- Split: train 2020-2022, validation 2023, test 2024.

## Results on the 2024 test set
| Model | MAE (t/ha) | RMSE (t/ha) | R² |
|---|---|---|---|
| Ridge Regression | 0.2647 | 0.3118 | 0.7595 |
| LSTM (PyTorch) | 0.2933 | 0.3582 | 0.6826 |
| District mean baseline | 0.3889 | 0.4136 | 0.5769 |

Ridge performed best on the test set.

## Setup (Windows PowerShell, Python 3.11 or 3.12)
```
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run the dashboard
```
python -m streamlit run app/streamlit_app.py
```

## Retrain the models
```
python -m src.models.train_weather_baseline
python -m src.models.train_weather_lstm
```

## Folders
- `app/` Streamlit dashboard
- `src/` data preparation and model code
- `configs/` settings
- `data/` input and processed data
- `reports/` metrics, predictions and saved models
- `tests/` tests

## Limitations
- Small dataset and a single test year.
- Satellite (Sentinel-2) imagery is not used by the trained models.
- This is a research prototype, not an official forecast.
