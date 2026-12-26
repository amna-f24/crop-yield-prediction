"""Timeseries builder tests on SYNTHETIC weather and Sentinel-2 tables (logic only; not real observations)."""
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.data.build_timeseries import (TIMESERIES_COLUMNS, TimeseriesError, audit, build, first_valid_dates, main)
from src.data.districts import CANONICAL
from src.features.season_calendar import dekads

CFG = yaml.safe_load(open("configs/config.yaml"))
SEASONS = [2019, 2020]
ASSUMED = {d: date.fromisoformat(CFG["sentinel2"]["assumed_global_l2a_start"]) for d in CANONICAL}


def tables(s2_skip_nov_2019=True, valid=0.9):
    w, s2 = [], []
    for d in CANONICAL:
        for s in SEASONS:
            for k in dekads(s):
                w.append(dict(district_id=d, season=s, step=k["step"], rain_mm=1.0, tmax_c=20.0, tmin_c=5.0,
                              solar_mj_m2=100.0, rh_pct=60.0))
                if s == 2019 and k["step"] <= 3 and s2_skip_nov_2019:
                    continue                                              # no scenes before the assumed start
                s2.append(dict(district_id=d, season=s, step=k["step"], ndvi=0.5, evi=0.4, ndwi=0.2, valid_obs=2.0, valid_frac=valid))
    return pd.DataFrame(w), pd.DataFrame(s2)


def test_grid_columns_and_the_2018_19_november_gap_stay_missing():
    w, s2 = tables()
    ts = build(w, s2, ASSUMED, SEASONS, 0.2)
    assert list(ts.columns) == TIMESERIES_COLUMNS and len(ts) == 36 * 2 * 18
    first = ts[(ts.district_id == "lahore") & (ts.season == 2019)].sort_values("step")
    assert first.s2_status.iloc[:3].eq("unobservable").all() and first.s2_status.iloc[3] == "observable"
    assert first.ndvi.iloc[:3].isna().all() and first.veg_missing_reason.iloc[:3].eq("unobservable").all()
    assert first.ndvi.iloc[3:].eq(0.5).all()                               # observed values untouched, nothing filled
    assert first.rain_mm.notna().all()                                    # weather is complete everywhere
    assert (ts[ts.season == 2020].s2_status == "observable").all()


def test_low_valid_fraction_and_no_valid_pixels_are_left_missing_with_a_reason():
    w, s2 = tables()
    s2.loc[(s2.district_id == "lahore") & (s2.season == 2020) & (s2.step == 7), "valid_frac"] = 0.1
    s2 = s2[~((s2.district_id == "lahore") & (s2.season == 2020) & (s2.step == 8))]
    ts = build(w, s2, ASSUMED, SEASONS, 0.2).set_index(["district_id", "season", "step"])
    low, none = ts.loc[("lahore", 2020, 7)], ts.loc[("lahore", 2020, 8)]
    assert low.veg_missing_reason == "low_valid_fraction" and np.isnan(low.ndvi) and low.valid_frac == 0.1
    assert none.veg_missing_reason == "no_valid_pixels" and np.isnan(none.valid_obs)
    assert ts.loc[("lahore", 2020, 9)].veg_missing_reason == ""


def test_incomplete_or_duplicated_inputs_stop_the_build():
    w, s2 = tables()
    with pytest.raises(TimeseriesError, match="weather is incomplete"):
        build(w.iloc[1:], s2, ASSUMED, SEASONS, 0.2)
    w2 = w.copy()
    w2.loc[5, "rain_mm"] = np.nan
    with pytest.raises(TimeseriesError, match="never filled"):
        build(w2, s2, ASSUMED, SEASONS, 0.2)
    with pytest.raises(TimeseriesError, match="duplicate"):
        build(pd.concat([w, w.iloc[[0]]]), s2, ASSUMED, SEASONS, 0.2)
    with pytest.raises(TimeseriesError, match="duplicate"):
        build(w, pd.concat([s2, s2.iloc[[0]]]), ASSUMED, SEASONS, 0.2)


def test_measured_first_acquisition_replaces_the_assumption(tmp_path):
    f = tmp_path / "first.csv"
    pd.DataFrame({"district_id": CANONICAL, "first_acquisition_date": ["2018-12-20"] * 36}).to_csv(f, index=False)
    first, src = first_valid_dates(CFG, f)
    assert src == "measured" and set(first.values()) == {date(2018, 12, 20)}
    first, src = first_valid_dates(CFG, tmp_path / "absent.csv")
    assert src == "assumed" and set(first.values()) == {date(2018, 12, 1)}
    w, s2 = tables(s2_skip_nov_2019=False)
    ts = build(w, s2, first_valid_dates(CFG, f)[0], SEASONS, 0.2)
    row = ts[(ts.district_id == "lahore") & (ts.season == 2019)].sort_values("step")
    assert row.s2_status.tolist()[:6] == ["unobservable"] * 4 + ["partial", "observable"]
    pd.DataFrame({"district_id": CANONICAL, "first_acquisition_date": [None] + ["2018-12-20"] * 35}).to_csv(f, index=False)
    with pytest.raises(TimeseriesError, match="missing"):
        first_valid_dates(CFG, f)


def test_audit_counts_and_flags_data_that_contradicts_the_first_acquisition_date():
    w, s2 = tables(s2_skip_nov_2019=False)                  # scenes exist in November although the assumption says none
    ts = build(w, s2, ASSUMED, SEASONS, 0.2)
    yld = pd.DataFrame({"district_id": CANONICAL, "season": 2020})
    a = audit(ts, yld, "assumed").set_index(["district_id", "season"])
    assert a.loc[("lahore", 2019), "n_unobservable"] == 3 and a.loc[("lahore", 2019), "n_contradicting_first_acquisition"] == 3
    assert a.loc[("lahore", 2020), "veg_observed_share"] == 1.0
    assert a.loc[("lahore", 2020), "has_yield"] and not a.loc[("lahore", 2019), "has_yield"]
    assert (a.first_acquisition_source == "assumed").all()


def test_command_line_exit_codes(tmp_path):
    cfg = yaml.safe_load(open("configs/config.yaml"))
    cfg["seasons_harvest_year"] = SEASONS
    cfg["paths"].update(weather_dekad_csv=str(tmp_path / "w.csv"), s2_dekad_csv=str(tmp_path / "s.csv"),
                        s2_first_acquisition_csv=str(tmp_path / "f.csv"), timeseries_csv=str(tmp_path / "ts.csv"),
                        data_audit_csv=str(tmp_path / "au.csv"), yield_csv=str(tmp_path / "y.csv"))
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    assert main(["--config", str(tmp_path / "cfg.yaml")]) == 2                    # inputs missing
    w, s2 = tables()
    w.to_csv(tmp_path / "w.csv", index=False)
    s2.to_csv(tmp_path / "s.csv", index=False)
    assert main(["--config", str(tmp_path / "cfg.yaml")]) == 0                    # no yield file: warning only
    assert len(pd.read_csv(tmp_path / "ts.csv")) == 36 * 2 * 18
    pd.DataFrame({"district_id": CANONICAL[:-1], "season": 2020}).to_csv(tmp_path / "y.csv", index=False)
    assert main(["--config", str(tmp_path / "cfg.yaml")]) == 1                    # district-seasons without yield are reported


def test_readme_documents_every_timeseries_column():
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    for c in TIMESERIES_COLUMNS:
        assert f"`{c}`" in readme, c


def test_weather_build_output_feeds_the_timeseries_builder(tmp_path, monkeypatch):
    """Format hand-off between modules: patch file -> weather table -> time series (all synthetic)."""
    import src.data.weather as W
    from src.data.patches import select_patches
    from tests.test_weather import payload
    cfg = yaml.safe_load(open("configs/config.yaml"))
    cfg["seasons_harvest_year"] = SEASONS
    cfg["weather"]["points_per_district"] = 2
    cand = pd.DataFrame([dict(window_id=f"w{i}", lon=70 + i * 0.1, lat=30 + i * 0.1, cropland_fraction=0.9) for i in range(40)])
    pd.concat([select_patches(cand, d, seed=1)[0] for d in CANONICAL]).to_csv(tmp_path / "loc.csv", index=False)
    cfg["paths"].update(patch_locations_csv=str(tmp_path / "loc.csv"), weather_dekad_csv=str(tmp_path / "w.csv"),
                        weather_raw_dir=str(tmp_path / "raw"))
    monkeypatch.setattr(W, "get_json", lambda params, c, raw_dir, session=None: payload(
        date.fromisoformat(params["start_date"]), date.fromisoformat(params["end_date"]), 2))
    assert W.build(cfg) == 0
    _, s2 = tables()
    ts = build(pd.read_csv(tmp_path / "w.csv"), s2, ASSUMED, SEASONS, 0.2)
    assert len(ts) == 36 * 2 * 18 and ts[["rain_mm", "tmax_c", "tmin_c", "solar_mj_m2", "rh_pct"]].notna().all().all()
