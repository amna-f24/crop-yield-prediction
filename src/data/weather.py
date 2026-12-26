"""Open-Meteo (ERA5) weather download and dekad aggregation.

Facts taken from the Open-Meteo Historical Weather API documentation: endpoint /v1/archive; several
locations per request as comma-separated latitude and longitude (the JSON then becomes a list);
`timezone` is required when daily variables are requested; the daily list has temperature maximum and
minimum, precipitation sum and shortwave radiation sum (MJ/m2) but no humidity, so humidity is averaged
from hourly values here. ERA5-Land has no precipitation or solar radiation, so ERA5 is used for all variables.
Not verified from the docs page I could read: the exact name and value of the model parameter (`models=era5`).
The smoke test (--smoke) checks that the API accepts it.

Missing values are never filled: a dekad with any missing day gets a missing value for that variable.

Run:
    python -m src.data.weather --smoke
    python -m src.data.weather --build
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.patches import spread_points
from src.data.yield_extract import load_config
from src.features.season_calendar import dekads

log = logging.getLogger(__name__)
DAILY_COLS = {"temperature_2m_max": "tmax_c", "temperature_2m_min": "tmin_c",
              "precipitation_sum": "rain_mm", "shortwave_radiation_sum": "solar_mj_m2"}
SUM_COLS, MEAN_COLS = ["rain_mm", "solar_mj_m2"], ["tmax_c", "tmin_c", "rh_pct"]
VAR_COLS = SUM_COLS + MEAN_COLS


class WeatherError(RuntimeError):
    pass


def season_range(harvest_year: int) -> tuple[date, date]:
    d = dekads(harvest_year)
    return d[0]["start"], d[-1]["end"]


def build_params(points: list[tuple[float, float]], start: date, end: date, cfg: dict) -> dict:
    return {
        "latitude": ",".join(f"{lat:.5f}" for lat, _ in points),
        "longitude": ",".join(f"{lon:.5f}" for _, lon in points),
        "start_date": start.isoformat(), "end_date": end.isoformat(),
        "daily": ",".join(cfg["daily"]), "hourly": ",".join(cfg["hourly"]),
        "timezone": cfg["timezone"], "models": cfg["model"],
    }


def _cache_path(raw_dir: Path, params: dict) -> Path:
    key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:20]
    return raw_dir / f"{key}.json"


def get_json(params: dict, cfg: dict, raw_dir: Path, session=None):
    """GET with caching, retries and backoff. Raw responses are kept on disk for provenance."""
    path = _cache_path(raw_dir, params)
    if path.exists():
        return json.loads(path.read_text())
    import requests
    session = session or requests.Session()
    last = None
    for attempt in range(cfg["max_retries"]):
        try:
            r = session.get(cfg["endpoint"], params=params, timeout=cfg["timeout_seconds"])
        except requests.RequestException as exc:
            last = f"network error: {exc}"
        else:
            if r.status_code == 200:
                payload = r.json()
                raw_dir.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(payload))
                time.sleep(cfg["request_sleep_seconds"])
                return payload
            if r.status_code == 400:
                try:
                    reason = r.json().get("reason", r.text)
                except ValueError:
                    reason = r.text
                raise WeatherError(f"Open-Meteo rejected the request (HTTP 400): {reason}")
            last = f"HTTP {r.status_code}: {r.text[:200]}"
        time.sleep(min(60, 2 ** attempt * max(cfg["request_sleep_seconds"], 1.0)))
    raise WeatherError(f"Open-Meteo request failed after {cfg['max_retries']} attempts: {last}")


def parse_response(payload, n_points: int, cfg: dict, start: date, end: date) -> list[pd.DataFrame]:
    """Turn the JSON (one dict, or a list for several locations) into one daily frame per point."""
    items = payload if isinstance(payload, list) else [payload]
    if len(items) != n_points:
        raise WeatherError(f"expected {n_points} locations in the response, got {len(items)}")
    days = pd.date_range(start, end, freq="D")
    frames = []
    for i, it in enumerate(items):
        if isinstance(it, dict) and it.get("error"):
            raise WeatherError(f"Open-Meteo error: {it.get('reason')}")
        for block, names in (("daily_units", cfg["daily"]), ("hourly_units", cfg["hourly"])):
            for v in names:
                got, want = it.get(block, {}).get(v), cfg["expected_units"][v]
                if got != want:
                    raise WeatherError(f"unit of {v} is {got!r}, expected {want!r}; nothing is converted silently")
        daily = it["daily"]
        if [d for d in daily["time"]] != [d.strftime("%Y-%m-%d") for d in days]:
            raise WeatherError("daily time axis does not match the requested dates")
        df = pd.DataFrame({"date": days})
        for api, col in DAILY_COLS.items():
            df[col] = pd.to_numeric(pd.Series(daily[api], dtype="float64"))
        hr = pd.DataFrame({"t": it["hourly"]["time"], "rh": pd.to_numeric(pd.Series(it["hourly"]["relative_humidity_2m"], dtype="float64"))})
        hr["date"] = pd.to_datetime(hr.t.str[:10])
        g = hr.groupby("date").rh.agg(["mean", "count"])
        g.loc[g["count"] < 24, "mean"] = np.nan          # an incomplete day is missing, not averaged
        df["rh_pct"] = df.date.map(g["mean"])
        df["grid_lat"], df["grid_lon"], df["point_index"] = it.get("latitude"), it.get("longitude"), i
        frames.append(df)
    return frames


def to_dekads(daily: pd.DataFrame, harvest_year: int) -> pd.DataFrame:
    """Aggregate daily values to the 18 dekads. Sums for rain and solar, means otherwise.
    A dekad with any missing day is missing for that variable (no interpolation)."""
    rows = []
    for d in dekads(harvest_year):
        sub = daily[(daily.date >= pd.Timestamp(d["start"])) & (daily.date <= pd.Timestamp(d["end"]))]
        n_expected = (d["end"] - d["start"]).days + 1
        row = dict(step=d["step"], start_date=d["start"], end_date=d["end"], n_days=len(sub), n_expected=n_expected)
        for c in SUM_COLS:
            row[c] = sub[c].sum() if len(sub) == n_expected and sub[c].notna().all() else np.nan
        for c in MEAN_COLS:
            row[c] = sub[c].mean() if len(sub) == n_expected and sub[c].notna().all() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def district_dekads(point_frames: list[pd.DataFrame], harvest_year: int) -> pd.DataFrame:
    """Average the point dekads (mean across points). Any missing point value makes the district value missing."""
    per_point = [to_dekads(f, harvest_year) for f in point_frames]
    out = per_point[0][["step", "start_date", "end_date", "n_days", "n_expected"]].copy()
    for c in VAR_COLS:
        stack = np.vstack([p[c].to_numpy(dtype=float) for p in per_point])
        out[c] = stack.mean(axis=0)                       # NaN propagates on purpose
    out["n_points"] = len(per_point)
    return out


def fetch_district_season(district_id: str, points: pd.DataFrame, harvest_year: int, cfg: dict,
                          raw_dir: Path, session=None) -> pd.DataFrame:
    pts = [(float(r.lat), float(r.lon)) for r in points.itertuples()]
    start, end = season_range(harvest_year)
    payload = get_json(build_params(pts, start, end, cfg), cfg, raw_dir, session)
    frames = parse_response(payload, len(pts), cfg, start, end)
    out = district_dekads(frames, harvest_year)
    out.insert(0, "season", harvest_year)
    out.insert(0, "district_id", district_id)
    return out


def smoke(cfg: dict) -> int:
    """One small request: checks that the model parameter is accepted, units match, and shows the grid cell used."""
    import requests
    lat, lon = 31.55, 74.34
    p = build_params([(lat, lon)], date(2020, 1, 1), date(2020, 1, 10), cfg)
    r = requests.get(cfg["endpoint"], params=p, timeout=cfg["timeout_seconds"])
    print("HTTP", r.status_code)
    if r.status_code != 200:
        print(r.text[:300])
        return 1
    j = r.json()
    print("requested", (lat, lon), "grid cell", (j.get("latitude"), j.get("longitude")), "elevation", j.get("elevation"))
    print("daily_units", j.get("daily_units"))
    print("hourly_units", j.get("hourly_units"))
    try:
        parse_response(j, 1, cfg, date(2020, 1, 1), date(2020, 1, 10))
    except WeatherError as exc:
        print("PARSE/UNIT CHECK FAILED:", exc)
        return 1
    print("OK: model parameter accepted, units and time axis as expected")
    return 0


def build(cfg_all: dict) -> int:
    cfg, P = cfg_all["weather"], cfg_all["paths"]
    loc = Path(P["patch_locations_csv"])
    if not loc.exists():
        log.error("%s not found. Select patches first (python -m src.data.gee_export patches).", loc)
        return 2
    patches = pd.read_csv(loc)
    raw_dir = Path(P["weather_raw_dir"])
    frames = []
    for district_id, g in patches.groupby("district_id"):
        pts = spread_points(g, cfg["points_per_district"])
        for season in cfg_all["seasons_harvest_year"]:
            log.info("%s %s (%d points)", district_id, season, len(pts))
            frames.append(fetch_district_season(district_id, pts, season, cfg, raw_dir))
    out = pd.concat(frames, ignore_index=True)
    Path(P["weather_dekad_csv"]).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(P["weather_dekad_csv"], index=False)
    missing = int(out[VAR_COLS].isna().sum().sum())
    log.info("Wrote %d rows to %s; missing values: %d. %s", len(out), P["weather_dekad_csv"], missing, cfg["attribution"])
    return 1 if missing else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/config.yaml")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--build", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(a.config)
    return smoke(cfg["weather"]) if a.smoke else build(cfg)


if __name__ == "__main__":
    sys.exit(main())
