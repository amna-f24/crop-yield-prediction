"""Patch and weather-point selection (SYNTHETIC candidate windows; logic only)."""
import inspect

import numpy as np
import pandas as pd
import pytest

from src.data.patches import (district_seed, haversine_km, patch_grid, select_patches, spread_points, utm_epsg)


def cands(n_hi=100, n_mid=0, n_low=0):
    rows = []
    for i in range(n_hi + n_mid + n_low):
        frac = 0.95 if i < n_hi else (0.7 if i < n_hi + n_mid else 0.3)
        rows.append(dict(window_id=f"w{i:04d}", lon=70 + (i % 20) * 0.02, lat=30 + (i // 20) * 0.02, cropland_fraction=frac))
    return pd.DataFrame(rows)


def test_selects_16_reproducibly_and_independently_of_input_order():
    c = cands(100)
    a, status = select_patches(c, "faisalabad", seed=7)
    b, _ = select_patches(c.sample(frac=1, random_state=3), "faisalabad", seed=7)
    assert status == "ok" and len(a) == 16 and a.window_id.is_unique
    pd.testing.assert_frame_equal(a, b)
    assert (a.cropland_fraction >= 0.8).all()
    assert list(a.patch_id) == [f"faisalabad_{i:02d}" for i in range(16)]
    other, _ = select_patches(c, "lahore", seed=7)
    assert set(other.window_id) != set(a.window_id)                      # each district has its own stream
    changed, _ = select_patches(c, "faisalabad", seed=8)
    assert set(changed.window_id) != set(a.window_id)
    assert district_seed(7, "faisalabad") == district_seed(7, "faisalabad") != district_seed(7, "lahore")


def test_threshold_relaxation_and_status_flags():
    s, status = select_patches(cands(n_hi=10, n_mid=30), "d")
    assert status == "relaxed" and len(s) == 16 and (s.cropland_fraction >= 0.6).all()
    s, status = select_patches(cands(n_hi=4, n_mid=8, n_low=50), "d")        # 12 windows at >= 0.6
    assert status == "short" and len(s) == 12
    s, status = select_patches(cands(n_hi=3, n_mid=2, n_low=50), "d")        # 5 windows at >= 0.6
    assert status == "insufficient" and len(s) == 5
    s, status = select_patches(cands(0, 0, 20), "d")
    assert status == "insufficient" and s.empty
    assert (s.columns == ["district_id", "patch_id", "window_id", "lon", "lat", "cropland_fraction", "selection_status"]).all()


def test_selection_cannot_use_yields_or_imagery():
    params = set(inspect.signature(select_patches).parameters)
    assert not any(w in " ".join(params) for w in ("yield", "label", "ndvi", "image"))
    with pytest.raises(ValueError, match="columns"):
        select_patches(cands(20).assign(ndvi=1.0).drop(columns=["lon"]), "d")


def test_spread_points_is_deterministic_and_covers_the_extent():
    line = pd.DataFrame({"patch_id": [f"p{i:02d}" for i in range(16)], "lon": np.linspace(70, 72, 16), "lat": 30.0})
    a, b = spread_points(line, 5), spread_points(line.sample(frac=1, random_state=1), 5)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 5 and a.lon.min() == 70 and a.lon.max() == 72          # both extremes chosen
    assert len(spread_points(line.head(3), 5)) == 3                        # fewer than k: all kept
    assert haversine_km(70, 30, 71, 30) == pytest.approx(96.4, abs=0.5)


def test_utm_zone_and_patch_grid():
    assert utm_epsg(74.34, 31.55) == 32643 and utm_epsg(70.0, 29.0) == 32642 and utm_epsg(10, -5) == 32732
    g = patch_grid(500123.0, 3490007.0)
    assert g["translateX"] % 20 == 0 and g["translateY"] % 20 == 0
    assert g["scaleX"] == 20 and g["scaleY"] == -20 and g["width"] == g["height"] == 64
    assert g["translateX"] <= 500123 - 640 + 20 and g["translateX"] + 1280 >= 500123 + 640 - 20    # centred within a pixel
    assert g["translateY"] >= 3490007 + 640 - 20
