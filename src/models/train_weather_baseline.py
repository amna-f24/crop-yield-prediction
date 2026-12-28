"""Fast, honest weather-only wheat-yield baseline.

Reads data/processed/yield.csv and weather_dekad.csv, aggregates 18 dekads
per district-season, selects Ridge/Random Forest on the validation year, and
scores the selected model once on the held-out test year.

Run: python -m src.models.train_weather_baseline
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path.cwd()
CONFIG = ROOT / "configs" / "config.yaml"
YIELD_FILE = ROOT / "data" / "processed" / "yield.csv"
WEATHER_FILE = ROOT / "data" / "processed" / "weather_dekad.csv"
NUMERIC = [
    "rain_total_mm", "solar_total_mj_m2", "tmax_mean_c", "tmin_mean_c",
    "rh_mean_pct", "tmax_max_c", "tmin_min_c", "wet_dekads",
]
CATEGORICAL = ["district_id"]


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def metric_row(name, y_true, y_pred, split):
    return {
        "model": name,
        "split": split,
        "n": int(len(y_true)),
        "mae_t_ha": float(mean_absolute_error(y_true, y_pred)),
        "rmse_t_ha": rmse(y_true, y_pred),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan"),
    }


def make_pipeline(estimator):
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    prep = ColumnTransformer([
        ("numeric", numeric, NUMERIC),
        ("district", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("prep", prep), ("model", estimator)])


def district_baseline(train, rows):
    means = train.groupby("district_id").yield_t_ha.mean()
    overall = float(train.yield_t_ha.mean())
    return rows.district_id.map(means).fillna(overall).to_numpy(dtype=float)


def main():
    for p in (CONFIG, YIELD_FILE, WEATHER_FILE):
        if not p.exists():
            raise SystemExit(f"Missing required file: {p}")

    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    split = cfg.get("evaluation", {}).get("split", {})
    train_years = [int(x) for x in split.get("train", [])]
    val_years = [int(x) for x in split.get("validation", [])]
    test_years = [int(x) for x in split.get("test", [])]
    if not train_years or not val_years or not test_years:
        raise SystemExit("Set evaluation.split train, validation and test years in configs/config.yaml")

    yld = pd.read_csv(YIELD_FILE)
    weather = pd.read_csv(WEATHER_FILE)
    required_y = {"district_id", "season", "yield_t_ha"}
    required_w = {"district_id", "season", "step", "rain_mm", "solar_mj_m2", "tmax_c", "tmin_c", "rh_pct"}
    if not required_y.issubset(yld.columns):
        raise SystemExit(f"yield.csv missing columns: {sorted(required_y - set(yld.columns))}")
    if not required_w.issubset(weather.columns):
        raise SystemExit(f"weather_dekad.csv missing columns: {sorted(required_w - set(weather.columns))}")

    yld = yld[["district_id", "season", "yield_t_ha"]].copy()
    weather = weather.copy()
    yld["season"] = pd.to_numeric(yld.season, errors="raise").astype(int)
    weather["season"] = pd.to_numeric(weather.season, errors="raise").astype(int)
    yld["district_id"] = yld.district_id.astype(str).str.strip().str.lower()
    weather["district_id"] = weather.district_id.astype(str).str.strip().str.lower()
    if yld.duplicated(["district_id", "season"]).any():
        raise SystemExit("yield.csv has duplicate district-season records")
    if weather.duplicated(["district_id", "season", "step"]).any():
        raise SystemExit("weather_dekad.csv has duplicate district-season-step records")

    grouped = weather.groupby(["district_id", "season"], as_index=False).agg(
        rain_total_mm=("rain_mm", "sum"),
        solar_total_mj_m2=("solar_mj_m2", "sum"),
        tmax_mean_c=("tmax_c", "mean"),
        tmin_mean_c=("tmin_c", "mean"),
        rh_mean_pct=("rh_pct", "mean"),
        tmax_max_c=("tmax_c", "max"),
        tmin_min_c=("tmin_c", "min"),
        wet_dekads=("rain_mm", lambda s: int((s > 0).sum())),
        n_dekads=("step", "nunique"),
        n_weather_rows=("step", "count"),
    )
    bad_steps = grouped[(grouped.n_dekads != 18) | (grouped.n_weather_rows != 18)]
    if not bad_steps.empty:
        raise SystemExit("Expected exactly 18 dekads per district-season. Examples:\n" + bad_steps.head().to_string(index=False))
    if grouped[NUMERIC].isna().any().any():
        raise SystemExit("Weather features contain missing values; do not silently impute incomplete seasons.")

    data = yld.merge(grouped[["district_id", "season"] + NUMERIC], on=["district_id", "season"],
                     how="inner", validate="one_to_one")
    if len(data) != len(yld):
        missing = yld.merge(grouped[["district_id", "season"]], on=["district_id", "season"],
                            how="left", indicator=True)
        missing = missing[missing._merge == "left_only"]
        raise SystemExit(f"Weather/yield alignment incomplete: {len(missing)} yield rows lack weather. Examples:\n"
                         + missing.head().to_string(index=False))

    tr = data[data.season.isin(train_years)].copy()
    va = data[data.season.isin(val_years)].copy()
    te = data[data.season.isin(test_years)].copy()
    if min(len(tr), len(va), len(te)) == 0:
        raise SystemExit(f"Empty split: train={len(tr)}, validation={len(va)}, test={len(te)}. "
                         "Check evaluation.split in configs/config.yaml.")
    xtr, xva, xte = tr[NUMERIC + CATEGORICAL], va[NUMERIC + CATEGORICAL], te[NUMERIC + CATEGORICAL]
    ytr, yva, yte = tr.yield_t_ha.to_numpy(), va.yield_t_ha.to_numpy(), te.yield_t_ha.to_numpy()

    candidates = {
        "ridge_a10_weather_only": make_pipeline(Ridge(alpha=10.0)),
        "random_forest_weather_only": make_pipeline(RandomForestRegressor(
            n_estimators=250, max_depth=4, min_samples_leaf=2, random_state=42, n_jobs=-1)),
    }
    fitted, validation_scores = {}, []
    for name, model in candidates.items():
        model.fit(xtr, ytr)
        pva = model.predict(xva)
        fitted[name] = model
        validation_scores.append((rmse(yva, pva), name))
        print(f"Validation {name}: RMSE={rmse(yva, pva):.4f} t/ha")

    selected = min(validation_scores)[1]
    model = fitted[selected]
    p_train = model.predict(xtr)
    p_val = model.predict(xva)
    p_test = model.predict(xte)
    base_val = district_baseline(tr, va)
    base_test = district_baseline(tr, te)

    # Save dashboard-compatible prediction files, clearly naming the weather-only model.
    model_label = selected.replace("_", " ").title()
    train_val = pd.concat([
        tr[["district_id", "season"]].assign(model=model_label, predicted=p_train, actual=ytr, split="train"),
        va[["district_id", "season"]].assign(model=model_label, predicted=p_val, actual=yva, split="validation"),
        va[["district_id", "season"]].assign(model="District Mean Baseline", predicted=base_val, actual=yva, split="validation"),
    ], ignore_index=True)
    test_preds = pd.concat([
        te[["district_id", "season"]].assign(model=model_label, predicted=p_test, actual=yte),
        te[["district_id", "season"]].assign(model="District Mean Baseline", predicted=base_test, actual=yte),
    ], ignore_index=True)

    model_dir = ROOT / "reports" / "models" / "weather_only"
    compat_model_dir = ROOT / "reports" / "models" / "full"
    metrics_dir = ROOT / "reports" / "metrics"
    for d in (model_dir, compat_model_dir, metrics_dir):
        d.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / "selected_model.joblib")
    train_val.to_csv(compat_model_dir / "predictions_train_val.csv", index=False)
    test_preds.to_csv(metrics_dir / "test_predictions_full.csv", index=False)

    metrics = [metric_row(model_label, yva, p_val, "validation"),
               metric_row("District Mean Baseline", yva, base_val, "validation"),
               metric_row(model_label, yte, p_test, "test"),
               metric_row("District Mean Baseline", yte, base_test, "test")]
    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(metrics_dir / "weather_only_metrics.csv", index=False)
    (model_dir / "selection.json").write_text(json.dumps({
        "task": "weather-only wheat yield baseline",
        "features": NUMERIC + CATEGORICAL,
        "train_years": train_years,
        "validation_years": val_years,
        "test_years": test_years,
        "selected_model": selected,
        "selection_metric": "validation RMSE",
        "n_samples": int(len(data)),
        "n_train": int(len(tr)),
        "n_validation": int(len(va)),
        "n_test": int(len(te)),
        "satellite_status": "single Faisalabad preview only; not used in this model",
    }, indent=2), encoding="utf-8")
    print("\nJoined samples:", len(data))
    print("Weather dekad records:", len(weather))
    print("Train / validation / test:", len(tr), len(va), len(te))
    print("Selected on validation:", model_label)
    print("\nMetrics:")
    print(metrics_df.to_string(index=False))
    print("\nSaved model:", model_dir / "selected_model.joblib")
    print("Saved dashboard predictions:", compat_model_dir / "predictions_train_val.csv",
          "and", metrics_dir / "test_predictions_full.csv")
    print("IMPORTANT: weather-only baseline; satellite preview is not part of this model.")


if __name__ == "__main__":
    main()
