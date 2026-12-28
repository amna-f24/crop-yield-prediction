from pathlib import Path
import json
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

FEATURES = ["rain_mm", "solar_mj_m2", "tmax_c", "tmin_c", "rh_pct"]
OUTPUT_DIR = Path("reports/models/weather_lstm")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load data
weather = pd.read_csv("data/processed/weather_dekad.csv")
yield_data = pd.read_csv("data/processed/yield.csv")

# Validate input data
if weather.duplicated(["district_id", "season", "step"]).any():
    raise ValueError("Duplicate weather rows found.")

if weather[FEATURES].isna().any().any():
    raise ValueError("Missing weather values found.")

if yield_data.duplicated(["district_id", "season"]).any():
    raise ValueError("Duplicate yield rows found.")

# Create one sequence for every district-season
weather = weather.sort_values(["district_id", "season", "step"])
yield_data = yield_data.sort_values(["district_id", "season"])

X_list = []
y_list = []
metadata = []

for row in yield_data.itertuples(index=False):
    part = weather[
        (weather["district_id"] == row.district_id) &
        (weather["season"] == row.season)
    ].sort_values("step")

    if len(part) != 18 or part["step"].tolist() != list(range(1, 19)):
        raise ValueError(
            f"Expected 18 weather steps for {row.district_id}, {row.season}"
        )

    X_list.append(part[FEATURES].to_numpy(dtype=np.float32))
    y_list.append(float(row.yield_t_ha))
    metadata.append({
        "district_id": row.district_id,
        "season": int(row.season)
    })

X = np.stack(X_list)
y = np.array(y_list, dtype=np.float32)
meta = pd.DataFrame(metadata)

# Chronological split
train_idx = np.where(meta.season.isin([2020, 2021, 2022]))[0]
val_idx = np.where(meta.season == 2023)[0]
test_idx = np.where(meta.season == 2024)[0]

if min(len(train_idx), len(val_idx), len(test_idx)) == 0:
    raise ValueError("One of the chronological data splits is empty.")

# Scale features using training data only
feature_mean = X[train_idx].mean(axis=(0, 1), keepdims=True)
feature_std = X[train_idx].std(axis=(0, 1), keepdims=True)
feature_std[feature_std == 0] = 1.0
X = (X - feature_mean) / feature_std

# Scale target using training data only
target_mean = y[train_idx].mean()
target_std = y[train_idx].std()
if target_std == 0:
    target_std = 1.0
y_scaled = (y - target_mean) / target_std

device = torch.device("cpu")
X_tensor = torch.tensor(X, dtype=torch.float32, device=device)
y_tensor = torch.tensor(y_scaled, dtype=torch.float32, device=device)

# LSTM model
class WeatherLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=5,
            hidden_size=32,
            num_layers=1,
            batch_first=True
        )
        self.head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        _, (hidden, _) = self.lstm(x)
        return self.head(hidden[-1]).squeeze(1)

model = WeatherLSTM().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_function = nn.MSELoss()

best_val_rmse = float("inf")
best_state = None
best_epoch = 0
patience = 15
wait = 0
max_epochs = 150

# Train and select epoch using validation data
for epoch in range(1, max_epochs + 1):
    model.train()
    order = np.random.permutation(train_idx)

    for start in range(0, len(order), 16):
        batch = order[start:start + 16]
        prediction = model(X_tensor[batch])
        loss = loss_function(prediction, y_tensor[batch])

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        val_prediction = model(X_tensor[val_idx]).cpu().numpy()
        val_prediction = val_prediction * target_std + target_mean
        val_rmse = float(np.sqrt(mean_squared_error(y[val_idx], val_prediction)))

    if val_rmse < best_val_rmse:
        best_val_rmse = val_rmse
        best_epoch = epoch
        best_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }
        wait = 0
    else:
        wait += 1

    if epoch == 1 or epoch % 10 == 0:
        print(f"Epoch {epoch:3d} | Validation RMSE: {val_rmse:.4f} t/ha")

    if wait >= patience:
        print("Early stopping.")
        break

# Restore best validation model
if best_state is None:
    raise RuntimeError("Training did not produce a valid model.")

model.load_state_dict(best_state)
model.eval()

# Evaluate the test year once
with torch.no_grad():
    test_prediction = model(X_tensor[test_idx]).cpu().numpy()
    test_prediction = test_prediction * target_std + target_mean

actual = y[test_idx]
metrics = {
    "model": "Weather-Based LSTM",
    "train_samples": int(len(train_idx)),
    "validation_samples": int(len(val_idx)),
    "test_samples": int(len(test_idx)),
    "best_epoch": int(best_epoch),
    "validation_rmse_t_ha": float(best_val_rmse),
    "test_mae_t_ha": float(mean_absolute_error(actual, test_prediction)),
    "test_rmse_t_ha": float(np.sqrt(mean_squared_error(actual, test_prediction))),
    "test_r2": float(r2_score(actual, test_prediction))
}

# Save model, predictions and metrics separately
torch.save({
    "state_dict": model.state_dict(),
    "feature_mean": feature_mean,
    "feature_std": feature_std,
    "target_mean": float(target_mean),
    "target_std": float(target_std),
    "features": FEATURES,
    "best_epoch": best_epoch
}, OUTPUT_DIR / "weather_lstm.pt")

predictions = meta.iloc[test_idx].copy()
predictions["actual_yield_t_ha"] = actual
predictions["predicted_yield_t_ha"] = test_prediction
predictions.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

(OUTPUT_DIR / "metrics.json").write_text(
    json.dumps(metrics, indent=2),
    encoding="utf-8"
)

print("\nLSTM training completed.")
print(json.dumps(metrics, indent=2))
print(f"\nSaved files in: {OUTPUT_DIR}")
