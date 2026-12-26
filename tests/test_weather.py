"""Weather client and dekad aggregation. Responses are SYNTHETIC but follow the documented Open-Meteo JSON shape
(daily and hourly blocks, `_units`, a list for several locations). They test the code, not real weather."""
from datetime import date

import numpy as np
import pandas as pd
import pytest
import yaml

import src.data.weather as W
from src.data.weather import (WeatherError, build_params, district_dekads, fetch_district_season, get_json,
                              parse_response, season_range, to_dekads)

CFG_ALL = yaml.safe_load(open("configs/config.yaml"))
CFG = dict(CFG_ALL["weather"], request_sleep_seconds=0)


def fake_item(start, end, k=0, bad_hours=(), units=None, shift=0):
    days = pd.date_range(start, end, freq="D")
    n = len(days)
    daily = {"time": [d.strftime("%Y-%m-%d") for d in days],
             "temperature_2m_max": [20.0 + (i % 5) + k for i in range(n)],
             "temperature_2m_min": [5.0 + (i % 3) + k for i in range(n)],
             "precipitation_sum": [1.0 + (i % 2) + shift for i in range(n)],
             "shortwave_radiation_sum": [10.0 + (i % 4) for i in range(n)]}
    times = [f"{d.strftime('%Y-%m-%d')}T{h:02d}:00" for d in days for h in range(24)]
    rh = [50.0 + (h % 24) + k for h in range(24)] * n
    keep = [i for i in range(len(times)) if i not in set(bad_hours)]
    u = dict(CFG["expected_units"], **(units or {}))
    return {"latitude": 31.5 + k, "longitude": 74.25, "elevation": 200.0, "utc_offset_seconds": 18000,
            "daily_units": {v: u[v] for v in CFG["daily"]}, "daily": daily,
            "hourly_units": {"relative_humidity_2m": u["relative_humidity_2m"]},
            "hourly": {"time": [times[i] for i in keep], "relative_humidity_2m": [rh[i] for i in keep]}}


def payload(start, end, n_points, **kw):
    items = [fake_item(start, end, k=i, **kw) for i in range(n_points)]
    return items if n_points > 1 else items[0]


class Resp:
    def __init__(self, code, body):
        self.status_code, self._b, self.text = code, body, str(body)

    def json(self):
        return self._b


class Session:
    def __init__(self, *responses):
        self.responses, self.calls = list(responses), []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, params))
        return self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(W.time, "sleep", lambda s: None)


def test_build_params_follow_the_documented_names():
    p = build_params([(31.5, 74.3), (30.1, 71.2)], date(2019, 11, 1), date(2020, 4, 30), CFG)
    assert p["latitude"] == "31.50000,30.10000" and p["longitude"] == "74.30000,71.20000"
    assert p["start_date"] == "2019-11-01" and p["end_date"] == "2020-04-30"
    assert p["daily"] == "temperature_2m_max,temperature_2m_min,precipitation_sum,shortwave_radiation_sum"
    assert p["hourly"] == "relative_humidity_2m" and p["timezone"] == "Asia/Karachi" and p["models"] == "era5"
    assert CFG["endpoint"].startswith("https://archive-api.open-meteo.com/v1/archive")


def test_season_range_covers_the_season():
    assert season_range(2020) == (date(2019, 11, 1), date(2020, 4, 30))


def test_parse_single_and_multiple_locations():
    s, e = date(2019, 11, 1), date(2019, 11, 10)
    one = parse_response(payload(s, e, 1), 1, CFG, s, e)
    assert len(one) == 1 and len(one[0]) == 10
    two = parse_response(payload(s, e, 2), 2, CFG, s, e)
    assert [f.point_index.iloc[0] for f in two] == [0, 1]
    assert one[0].tmax_c.iloc[0] == 20.0 and one[0].rain_mm.iloc[1] == 2.0 and one[0].solar_mj_m2.iloc[3] == 13.0
    assert one[0].rh_pct.iloc[0] == pytest.approx(np.mean(50.0 + np.arange(24)))          # hourly mean per day
    assert {"grid_lat", "grid_lon"} <= set(one[0].columns)                                  # the grid cell is kept


def test_incomplete_hourly_day_gives_missing_humidity_not_a_partial_mean():
    s, e = date(2019, 11, 1), date(2019, 11, 3)
    f = parse_response(payload(s, e, 1, bad_hours=[30]), 1, CFG, s, e)[0]
    assert np.isnan(f.rh_pct.iloc[1]) and f.rh_pct.iloc[[0, 2]].notna().all()


def test_unit_mismatch_error_flag_wrong_count_and_bad_dates_all_stop():
    s, e = date(2019, 11, 1), date(2019, 11, 5)
    with pytest.raises(WeatherError, match="unit of precipitation_sum"):
        parse_response(payload(s, e, 1, units={"precipitation_sum": "inch"}), 1, CFG, s, e)
    with pytest.raises(WeatherError, match="Open-Meteo error"):
        parse_response({"error": True, "reason": "bad"}, 1, CFG, s, e)
    with pytest.raises(WeatherError, match="expected 2 locations"):
        parse_response(payload(s, e, 1), 2, CFG, s, e)
    with pytest.raises(WeatherError, match="time axis"):
        parse_response(payload(s, e, 1), 1, CFG, s, date(2019, 11, 6))


def test_dekads_sum_rain_and_solar_mean_temperature_and_keep_gaps_missing():
    s, e = season_range(2020)
    daily = parse_response(payload(s, e, 1), 1, CFG, s, e)[0]
    d = to_dekads(daily, 2020)
    assert len(d) == 18 and (d.n_days == d.n_expected).all()
    first = daily.iloc[:10]
    assert d.rain_mm.iloc[0] == pytest.approx(first.rain_mm.sum()) and d.tmax_c.iloc[0] == pytest.approx(first.tmax_c.mean())
    assert d.n_expected.iloc[14] == 11 and d.n_expected.iloc[15] == d.n_expected.iloc[16] == d.n_expected.iloc[17] == 10   # Mar 21-31, then April
    assert d.loc[d.step == 9, "n_expected"].iloc[0] == 11 and d.loc[d.step == 12, "n_expected"].iloc[0] == 9   # Jan 21-31, Feb 21-29 (leap)
    gap = daily.copy()
    gap.loc[gap.date == pd.Timestamp("2019-12-05"), "rain_mm"] = np.nan
    g = to_dekads(gap, 2020)
    assert np.isnan(g.rain_mm.iloc[3]) and g.tmax_c.iloc[3] == d.tmax_c.iloc[3] and g.rain_mm.iloc[4] == d.rain_mm.iloc[4]
    short = to_dekads(daily.drop(daily.index[5]), 2020)               # a missing row, not just a NaN value
    assert np.isnan(short.rain_mm.iloc[0]) and short.n_days.iloc[0] == 9


def test_district_value_is_the_mean_over_points_and_missing_propagates():
    s, e = season_range(2020)
    f = parse_response(payload(s, e, 2), 2, CFG, s, e)
    out = district_dekads(f, 2020)
    assert (out.n_points == 2).all()
    assert out.tmax_c.iloc[0] == pytest.approx(np.mean([to_dekads(x, 2020).tmax_c.iloc[0] for x in f]))
    f[1].loc[f[1].date == pd.Timestamp("2019-11-03"), "tmax_c"] = np.nan
    assert np.isnan(district_dekads(f, 2020).tmax_c.iloc[0])


def test_get_json_caches_retries_and_reports_rejections(tmp_path):
    good = Resp(200, {"ok": 1})
    p = {"a": "1"}
    s = Session(Resp(500, "boom"), Resp(429, "slow down"), good)
    assert get_json(p, CFG, tmp_path, s) == {"ok": 1} and len(s.calls) == 3
    assert get_json(p, CFG, tmp_path, Session(Resp(500, "x"))) == {"ok": 1}        # served from the cache, no request
    with pytest.raises(WeatherError, match="HTTP 400.*bad variable"):
        get_json({"a": "2"}, CFG, tmp_path, Session(Resp(400, {"error": True, "reason": "bad variable"})))
    with pytest.raises(WeatherError, match="after 5 attempts"):
        get_json({"a": "3"}, CFG, tmp_path, Session(Resp(503, "down")))


def test_fetch_district_season_end_to_end_with_a_fake_session(tmp_path):
    s, e = season_range(2020)
    pts = pd.DataFrame({"lat": [31.5, 30.2, 31.0], "lon": [74.3, 73.1, 72.9]})
    sess = Session(Resp(200, payload(s, e, 3)))
    out = fetch_district_season("faisalabad", pts, 2020, CFG, tmp_path, sess)
    assert len(out) == 18 and out.district_id.eq("faisalabad").all() and out.season.eq(2020).all()
    assert out[W.VAR_COLS].notna().all().all() and (out.n_points == 3).all()
    assert len(sess.calls) == 1 and sess.calls[0][1]["latitude"].count(",") == 2          # one request for all points


def test_build_writes_the_table_and_fails_on_gaps(tmp_path, monkeypatch):
    cfg_all = yaml.safe_load(open("configs/config.yaml"))
    cfg_all["seasons_harvest_year"] = [2019, 2020]
    cfg_all["weather"]["points_per_district"] = 2
    from src.data.patches import select_patches
    cand = pd.DataFrame([dict(window_id=f"w{i}", lon=70 + i * 0.1, lat=30 + i * 0.1, cropland_fraction=0.9) for i in range(40)])
    loc = pd.concat([select_patches(cand, d, seed=1)[0] for d in ("lahore", "attock")])      # the real file format
    loc.to_csv(tmp_path / "loc.csv", index=False)
    cfg_all["paths"].update(patch_locations_csv=str(tmp_path / "loc.csv"), weather_dekad_csv=str(tmp_path / "w.csv"),
                            weather_raw_dir=str(tmp_path / "raw"))
    monkeypatch.setattr(W, "get_json", lambda params, cfg, raw_dir, session=None:
                        payload(date.fromisoformat(params["start_date"]), date.fromisoformat(params["end_date"]), 2))
    assert W.build(cfg_all) == 0
    t = pd.read_csv(tmp_path / "w.csv")
    assert len(t) == 2 * 2 * 18 and t[W.VAR_COLS].notna().all().all()
    monkeypatch.setattr(W, "get_json", lambda params, cfg, raw_dir, session=None:
                        payload(date.fromisoformat(params["start_date"]), date.fromisoformat(params["end_date"]), 2, bad_hours=[100]))
    assert W.build(cfg_all) == 1                                              # a missing humidity day is reported, not filled
    cfg_all["paths"]["patch_locations_csv"] = str(tmp_path / "missing.csv")
    assert W.build(cfg_all) == 2


def test_smoke_reports_acceptance_and_rejection(monkeypatch):
    import requests
    ok = Resp(200, payload(date(2020, 1, 1), date(2020, 1, 10), 1))
    monkeypatch.setattr(requests, "get", lambda *a, **k: ok)
    assert W.smoke(CFG) == 0
    monkeypatch.setattr(requests, "get", lambda *a, **k: Resp(400, {"error": True, "reason": "unknown model"}))
    assert W.smoke(CFG) == 1
