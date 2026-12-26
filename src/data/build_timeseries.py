"""Combine weather and Sentinel-2 dekad statistics into data/processed/timeseries.csv, with a data audit.

Rules (no data is invented):
- The grid is every district x harvest year x 18 dekads. Weather must be complete for every row.
- Vegetation values stay missing where Sentinel-2 gave nothing, where the dekad lies before the district's first
  acquisition, or where fewer than `min_valid_cropland_fraction` of the cropland pixels were valid. Nothing is filled.
- `s2_status` says whether the dekad could have been observed (observable / partial / unobservable) given the
  district's first acquisition date. That date is MEASURED when data/processed/s2_first_acquisition.csv exists and
  otherwise the provisional assumption in the config; the audit records which one was used.

Run:  python -m src.data.build_timeseries
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.districts import CANONICAL
from src.data.yield_extract import load_config
from src.features.season_calendar import coverage_status, dekads

log = logging.getLogger(__name__)
TIMESERIES_COLUMNS = ["district_id", "season", "step", "start_date", "end_date", "ndvi", "evi", "ndwi", "valid_obs",
                      "valid_frac", "s2_status", "veg_missing_reason", "rain_mm", "tmax_c", "tmin_c", "solar_mj_m2",
                      "rh_pct"]
VEG = ["ndvi", "evi", "ndwi", "valid_obs"]
WEATHER = ["rain_mm", "tmax_c", "tmin_c", "solar_mj_m2", "rh_pct"]


class TimeseriesError(RuntimeError):
    pass


def first_valid_dates(cfg: dict, first_csv: Path | None) -> tuple[dict[str, date], str]:
    assumed = date.fromisoformat(cfg["sentinel2"]["assumed_global_l2a_start"])
    if cfg["sentinel2"]["use_measured_first_valid"] and first_csv is not None and Path(first_csv).exists():
        t = pd.read_csv(first_csv)
        if t.first_acquisition_date.isna().any():
            raise TimeseriesError("first acquisition missing for some districts: "
                                  f"{t[t.first_acquisition_date.isna()].district_id.tolist()}")
        return dict(zip(t.district_id, pd.to_datetime(t.first_acquisition_date).dt.date)), "measured"
    return {d: assumed for d in CANONICAL}, "assumed"


def build(weather: pd.DataFrame, s2: pd.DataFrame, first: dict[str, date], seasons: list[int],
          min_valid_fraction: float) -> pd.DataFrame:
    grid = pd.DataFrame([dict(district_id=d, season=s, step=k["step"], start_date=k["start"], end_date=k["end"])
                         for d in CANONICAL for s in seasons for k in dekads(s)])
    for name, df in (("weather", weather), ("sentinel-2", s2)):
        dup = df.duplicated(["district_id", "season", "step"])
        if dup.any():
            raise TimeseriesError(f"{name} table has duplicate district-season-step rows")
    w = weather[["district_id", "season", "step"] + WEATHER]
    ts = grid.merge(w, on=["district_id", "season", "step"], how="left")
    missing_weather = ts[WEATHER].isna().any(axis=1)
    if missing_weather.any():
        bad = ts[missing_weather][["district_id", "season", "step"]].head(10).to_dict("records")
        raise TimeseriesError(f"weather is incomplete for {int(missing_weather.sum())} rows, e.g. {bad}; "
                              "weather is never filled")
    s = s2[["district_id", "season", "step", "ndvi", "evi", "ndwi", "valid_obs", "valid_frac"]]
    ts = ts.merge(s, on=["district_id", "season", "step"], how="left")
    status = {(d, s_): coverage_status(s_, first[d]) for d in CANONICAL for s_ in seasons}
    ts["s2_status"] = [status[(d, s_)][k] for d, s_, k in zip(ts.district_id, ts.season, ts.step)]
    reason = np.full(len(ts), "", dtype=object)
    no_data = ts[["ndvi", "evi", "ndwi"]].isna().any(axis=1)
    reason[no_data] = np.where(ts.s2_status[no_data] == "unobservable", "unobservable", "no_valid_pixels")
    low = (~no_data) & (ts.valid_frac.fillna(0) < min_valid_fraction)
    reason[low] = "low_valid_fraction"
    for c in VEG:
        ts.loc[reason != "", c] = np.nan
    ts["veg_missing_reason"] = reason
    return ts[TIMESERIES_COLUMNS].sort_values(["district_id", "season", "step"]).reset_index(drop=True)


def audit(ts: pd.DataFrame, yield_df: pd.DataFrame | None, source: str) -> pd.DataFrame:
    g = ts.groupby(["district_id", "season"])
    a = g.agg(n_steps=("step", "count"), n_veg_observed=("ndvi", lambda s: int(s.notna().sum())),
              n_unobservable=("s2_status", lambda s: int((s == "unobservable").sum())),
              n_partial=("s2_status", lambda s: int((s == "partial").sum())),
              n_low_valid=("veg_missing_reason", lambda s: int((s == "low_valid_fraction").sum())),
              n_no_valid=("veg_missing_reason", lambda s: int((s == "no_valid_pixels").sum()))).reset_index()
    # vegetation values inside dekads declared unobservable would mean the first-acquisition date is wrong
    contra = ts[(ts.s2_status == "unobservable") & ts.ndvi.notna()].groupby(["district_id", "season"]).size()
    a["n_contradicting_first_acquisition"] = [int(contra.get((d, s_), 0)) for d, s_ in zip(a.district_id, a.season)]
    a["veg_observed_share"] = (a.n_veg_observed / a.n_steps).round(3)
    a["first_acquisition_source"] = source
    if yield_df is not None:
        keys = set(zip(yield_df.district_id, yield_df.season))
        a["has_yield"] = [(d, s) in keys for d, s in zip(a.district_id, a.season)]
    return a


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/config.yaml")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(a.config)
    P = cfg["paths"]
    for key in ("weather_dekad_csv", "s2_dekad_csv"):
        if not Path(P[key]).exists():
            log.error("%s not found; run the earlier steps first (see README, Phase 3 run order)", P[key])
            return 2
    first, source = first_valid_dates(cfg, Path(P["s2_first_acquisition_csv"]))
    if source == "assumed":
        log.warning("Using the PROVISIONAL first-acquisition assumption %s; run `gee_export first-acquisition`",
                    cfg["sentinel2"]["assumed_global_l2a_start"])
    ts = build(pd.read_csv(P["weather_dekad_csv"]), pd.read_csv(P["s2_dekad_csv"]), first,
               cfg["seasons_harvest_year"], cfg["sentinel2"]["min_valid_cropland_fraction"])
    yld = pd.read_csv(P["yield_csv"]) if Path(P["yield_csv"]).exists() else None
    au = audit(ts, yld, source)
    Path(P["timeseries_csv"]).parent.mkdir(parents=True, exist_ok=True)
    Path(P["data_audit_csv"]).parent.mkdir(parents=True, exist_ok=True)
    ts.to_csv(P["timeseries_csv"], index=False)
    au.to_csv(P["data_audit_csv"], index=False)
    log.info("timeseries rows: %d; vegetation observed in %.1f%% of dekads", len(ts), 100 * ts.ndvi.notna().mean())
    if yld is None:
        log.warning("%s not found: yield alignment not checked", P["yield_csv"])
    elif (~au.has_yield).any():
        log.error("district-seasons without a yield row: %d", int((~au.has_yield).sum()))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
