"""Cropland patch selection and weather-point selection (pure Python, no Earth Engine needed).

Selection uses only static candidate geometry and the cropland fraction, never yields or imagery,
so it cannot leak labels. The same locations are reused for every season.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
import pandas as pd

LOCATION_COLUMNS = ["district_id", "patch_id", "window_id", "lon", "lat", "cropland_fraction", "selection_status"]


def district_seed(base_seed: int, district_id: str) -> int:
    """Stable per-district seed (does not depend on Python's randomised string hashing)."""
    h = hashlib.sha256(f"{base_seed}:{district_id}".encode()).hexdigest()
    return int(h[:8], 16)


def select_patches(candidates: pd.DataFrame, district_id: str, target: int = 16, min_fraction: float = 0.8,
                   relaxed_fraction: float = 0.6, min_patches: int = 8, seed: int = 0) -> tuple[pd.DataFrame, str]:
    """Pick up to `target` windows. Returns (selected, status).

    status: "ok" (enough windows at min_fraction), "relaxed" (enough only at relaxed_fraction),
    "short" (fewer than target but at least min_patches, all used), "insufficient" (fewer than min_patches).
    candidates needs: window_id, lon, lat, cropland_fraction. Order of the input does not matter.
    """
    need = {"window_id", "lon", "lat", "cropland_fraction"}
    if not need <= set(candidates.columns):
        raise ValueError(f"candidates must have columns {sorted(need)}")
    c = candidates.sort_values("window_id").reset_index(drop=True)
    pool = c[c.cropland_fraction >= min_fraction]
    status = "ok"
    if len(pool) < target:
        pool = c[c.cropland_fraction >= relaxed_fraction]
        status = "relaxed"
    if len(pool) < target:
        status = "short" if len(pool) >= min_patches else "insufficient"
    rng = np.random.default_rng(district_seed(seed, district_id))
    n = min(target, len(pool))
    idx = np.sort(rng.choice(len(pool), size=n, replace=False)) if n else np.array([], dtype=int)
    sel = pool.iloc[idx].copy().reset_index(drop=True)
    sel.insert(0, "district_id", district_id)
    sel.insert(1, "patch_id", [f"{district_id}_{i:02d}" for i in range(len(sel))])
    sel["selection_status"] = status
    return sel[LOCATION_COLUMNS], status


def haversine_km(lon1, lat1, lon2, lat2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0088 * math.asin(math.sqrt(a))


def spread_points(points: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """Farthest-point sampling of k well-spread patch centres for the weather requests (deterministic)."""
    pts = points.sort_values("patch_id").reset_index(drop=True)
    if len(pts) <= k:
        return pts.copy()
    cx, cy = pts.lon.mean(), pts.lat.mean()
    first = int(np.argmin([haversine_km(cx, cy, x, y) for x, y in zip(pts.lon, pts.lat)]))
    chosen = [first]
    dist = np.array([haversine_km(pts.lon[first], pts.lat[first], x, y) for x, y in zip(pts.lon, pts.lat)])
    while len(chosen) < k:
        nxt = int(np.argmax(dist))
        chosen.append(nxt)
        d2 = np.array([haversine_km(pts.lon[nxt], pts.lat[nxt], x, y) for x, y in zip(pts.lon, pts.lat)])
        dist = np.minimum(dist, d2)
    return pts.iloc[sorted(chosen)].reset_index(drop=True)


def utm_epsg(lon: float, lat: float) -> int:
    """EPSG code of the UTM zone containing the point (northern hemisphere: 326xx, southern: 327xx)."""
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


def patch_grid(easting: float, northing: float, size_px: int = 64, pixel_m: float = 20.0):
    """Upper-left corner and affine transform of a patch centred on (easting, northing), snapped to the pixel grid."""
    half = size_px * pixel_m / 2
    x0 = math.floor((easting - half) / pixel_m) * pixel_m
    y0 = math.ceil((northing + half) / pixel_m) * pixel_m
    return dict(translateX=x0, translateY=y0, scaleX=pixel_m, scaleY=-pixel_m, shearX=0, shearY=0,
                width=size_px, height=size_px)
