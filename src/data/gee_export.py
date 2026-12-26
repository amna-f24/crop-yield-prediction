"""Earth Engine side of Phase 3: cropland patch candidates, first acquisition per district, dekad statistics
and patch arrays.

IMPORTANT: this module was written against the documented Earth Engine Python API but has NOT been run
against live Earth Engine (the build environment has no access). Run `python -m src.data.gee_export smoke
--project YOUR_PROJECT` first; it checks every assumption below on one district. Only the pure helpers
(date handling, file formats) are covered by unit tests.

Verified in the Earth Engine catalog: COPERNICUS/S2_SR_HARMONIZED (starts 2017-03-28; 2017-2018 coverage is not
global), GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED (bands cs and cs_cdf, 0 to 1, linked by system:index, threshold
0.50-0.65 generally works), ESA/WorldCover/v200 (band Map, class 40 = Cropland).

Commands (all need Earth Engine authentication; see README):
    python -m src.data.gee_export smoke --project ID
    python -m src.data.gee_export patches --project ID
    python -m src.data.gee_export first-acquisition --project ID
    python -m src.data.gee_export s2-dekads --project ID
    python -m src.data.gee_export arrays --project ID
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.patches import LOCATION_COLUMNS, patch_grid, select_patches, utm_epsg
from src.data.yield_extract import load_config
from src.features.season_calendar import dekads

log = logging.getLogger(__name__)
S2 = "COPERNICUS/S2_SR_HARMONIZED"
NODATA = -32768.0
PERIODS = {"nov_dec": ((11, -1, 1), (12, -1, 31)), "jan": ((1, 0, 1), (1, 0, 31)),
           "feb": ((2, 0, 1), (2, 0, 28)), "mar": ((3, 0, 1), (3, 0, 31))}   # feb end fixed below for leap years
INDEX_BANDS = ["ndvi", "evi", "ndwi"]


def period_dates(harvest_year: int) -> dict[str, tuple[date, date]]:
    """Calendar periods of the image composites for a harvest year (inclusive start and end)."""
    out = {}
    for name, ((m1, o1, d1), (m2, o2, d2)) in PERIODS.items():
        end = date(harvest_year + o2, m2, d2)
        if name == "feb":
            end = date(harvest_year, 3, 1) - timedelta(days=1)
        out[name] = (date(harvest_year + o1, m1, d1), end)
    return out


def exclusive_end(d: date) -> str:
    return (d + timedelta(days=1)).isoformat()


def init_ee(project: str):
    import ee
    ee.Initialize(project=project)
    return ee


def districts_fc(ee, geojson_path: str):
    import geopandas as gpd
    from shapely.geometry import mapping
    gdf = gpd.read_file(geojson_path)
    feats = [ee.Feature(ee.Geometry(mapping(g), "EPSG:4326", False), {"district_id": d})
             for d, g in zip(gdf.district_id, gdf.geometry)]
    return ee.FeatureCollection(feats), dict(zip(gdf.district_id, [ee.Geometry(mapping(g), "EPSG:4326", False) for g in gdf.geometry]))


def cropland_mask(ee, cfg):
    p = cfg["patches"]
    return ee.ImageCollection(p["cropland_collection"]).first().select("Map").eq(p["cropland_class"]).rename("crop")


def vi_collection(ee, cfg, start: date, end: date, region):
    """Cloud-masked per-image NDVI, EVI and NDWI (L2A reflectance scaled to 0-1)."""
    s = cfg["sentinel2"]
    qa, thr, scale = s["cloud_qa_band"], s["cloud_clear_threshold"], s["reflectance_scale"]
    col = linked_scenes(ee, cfg, region, start, end).filter(ee.Filter.eq("has_cs", True))

    def vi(img):
        img = img.updateMask(img.select(qa).gte(thr))
        b = img.select(["B2", "B4", "B8", "B11"]).divide(scale)
        blue, red, nir, swir = b.select("B2"), b.select("B4"), b.select("B8"), b.select("B11")
        ndvi = nir.subtract(red).divide(nir.add(red)).rename("ndvi")
        evi = (nir.subtract(red).multiply(2.5)
               .divide(nir.add(red.multiply(6)).subtract(blue.multiply(7.5)).add(1)).rename("evi"))
        ndwi = nir.subtract(swir).divide(nir.add(swir)).rename("ndwi")
        return ee.Image.cat([ndvi, evi, ndwi]).copyProperties(img, ["system:time_start"])

    # A fully masked placeholder keeps the three bands present when a period has no scenes, so median() and
    # count() never fail; masked pixels are ignored, so real data are unchanged.
    placeholder = (ee.Image.constant([0, 0, 0]).toFloat().rename(INDEX_BANDS).updateMask(ee.Image.constant(0)))
    return col.map(vi).merge(ee.ImageCollection([placeholder]))


def linked_scenes(ee, cfg, region, start: date, end: date):
    """L2A scenes with the Cloud Score+ band linked on, and a boolean property `has_cs`.
    Scenes without a Cloud Score+ match are marked has_cs=False and are never used unmasked."""
    s = cfg["sentinel2"]
    qa = s["cloud_qa_band"]
    col = (ee.ImageCollection(S2).filterBounds(region).filterDate(start.isoformat(), exclusive_end(end))
           .linkCollection(ee.ImageCollection(s["cloud_score_collection"]), [qa]))
    return col.map(lambda img: img.set("has_cs", img.bandNames().contains(qa)))


def cloud_link_gaps(ee, cfg, region, start: date, end: date) -> tuple[int, int]:
    """(number of scenes, number of scenes without a Cloud Score+ band) in a period."""
    col = linked_scenes(ee, cfg, region, start, end)
    r = ee.Dictionary({"n": col.size(), "ok": col.filter(ee.Filter.eq("has_cs", True)).size()}).getInfo()
    return r["n"], r["n"] - r["ok"]


# ---- cropland patch candidates -----------------------------------------------------------------
def candidate_windows(ee, cfg, geom, relaxed_fraction: float) -> pd.DataFrame:
    """Candidate windows inside one district with their cropland fraction (server-side filtered)."""
    p = cfg["patches"]
    proj = ee.Projection(p["candidate_grid_crs"])
    grid = geom.coveringGrid(proj, p["candidate_cell_m"])
    inside = ee.Image.constant(1).clip(geom).unmask(0).rename("inside")
    img = cropland_mask(ee, cfg).addBands(inside)
    stats = img.reduceRegions(collection=grid, reducer=ee.Reducer.mean(), scale=10, crs=proj, tileScale=4)

    def add_xy(f):
        c = f.geometry().centroid(1).coordinates()
        return f.set({"lon": c.get(0), "lat": c.get(1)})

    fc = (stats.map(add_xy).select(["lon", "lat", "crop", "inside"], None, False)
          .filter(ee.Filter.gte("crop", relaxed_fraction)).filter(ee.Filter.gte("inside", 0.99)))
    rows, offset, page = [], 0, 5000
    while True:
        chunk = fc.toList(page, offset).getInfo()
        rows += [f["properties"] for f in chunk]
        if len(chunk) < page:
            break
        offset += page
    df = pd.DataFrame(rows, columns=["lon", "lat", "crop", "inside"])
    df = df.rename(columns={"crop": "cropland_fraction"})
    df["window_id"] = df.lon.round(5).astype(str) + "_" + df.lat.round(5).astype(str)
    return df[["window_id", "lon", "lat", "cropland_fraction"]]


def run_patches(ee, cfg) -> int:
    P, p = cfg["paths"], cfg["patches"]
    _, geoms = districts_fc(ee, P["districts_geojson"])
    cdir = Path(P["patch_candidates_dir"])
    cdir.mkdir(parents=True, exist_ok=True)
    sel, report = [], []
    for did, geom in geoms.items():
        f = cdir / f"{did}.csv"
        if f.exists():
            cand = pd.read_csv(f)
        else:
            log.info("candidates for %s", did)
            cand = candidate_windows(ee, cfg, geom, p["relaxed_min_cropland_fraction"])
            cand.to_csv(f, index=False)
        s, status = select_patches(cand, did, p["target_patches_per_district"], p["min_cropland_fraction"],
                                   p["relaxed_min_cropland_fraction"], p["min_patches_per_district"], p["seed"])
        sel.append(s)
        report.append(dict(district_id=did, n_candidates_relaxed=len(cand),
                           n_candidates_strict=int((cand.cropland_fraction >= p["min_cropland_fraction"]).sum()),
                           n_selected=len(s), status=status))
    loc = pd.concat(sel, ignore_index=True)[LOCATION_COLUMNS]
    rep = pd.DataFrame(report)
    Path(P["patch_locations_csv"]).parent.mkdir(parents=True, exist_ok=True)
    Path(P["patch_report_csv"]).parent.mkdir(parents=True, exist_ok=True)
    loc.to_csv(P["patch_locations_csv"], index=False)
    rep.to_csv(P["patch_report_csv"], index=False)
    log.info("status counts: %s", rep.status.value_counts().to_dict())
    return 1 if (rep.status == "insufficient").any() else 0


# ---- first acquisition per district -----------------------------------------------------------------
def run_first_acquisition(ee, cfg) -> int:
    """First L2A scene intersecting each district from 2018-11-01. Replaces the provisional assumption."""
    P = cfg["paths"]
    _, geoms = districts_fc(ee, P["districts_geojson"])
    rows = []
    for did, geom in geoms.items():
        col = ee.ImageCollection(S2).filterBounds(geom).filterDate("2018-11-01", "2019-05-01")
        res = ee.Dictionary({
            "first_ms": col.aggregate_min("system:time_start"),
            "n_nov": col.filterDate("2018-11-01", "2018-12-01").size(),
            "n_dec_1_15": col.filterDate("2018-12-01", "2018-12-16").size(),
            "n_dec_16_31": col.filterDate("2018-12-16", "2019-01-01").size(),
            "n_total": col.size()}).getInfo()
        first = pd.to_datetime(res["first_ms"], unit="ms").date().isoformat() if res["first_ms"] else None
        rows.append(dict(district_id=did, first_acquisition_date=first, n_scenes_nov_2018=res["n_nov"],
                         n_scenes_dec_1_15=res["n_dec_1_15"], n_scenes_dec_16_31=res["n_dec_16_31"],
                         n_scenes_total=res["n_total"]))
        log.info("%s first acquisition %s", did, first)
    out = pd.DataFrame(rows)
    Path(P["s2_first_acquisition_csv"]).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(P["s2_first_acquisition_csv"], index=False)
    return 1 if out.first_acquisition_date.isna().any() else 0


# ---- dekad statistics ---------------------------------------------------------------------------------
def run_s2_dekads(ee, cfg) -> int:
    """Cropland-masked district means per dekad: ndvi, evi, ndwi, mean valid observations per pixel, valid fraction."""
    P, s = cfg["paths"], cfg["sentinel2"]
    fc, _ = districts_fc(ee, P["districts_geojson"])
    region = fc.geometry().bounds()
    crop = cropland_mask(ee, cfg)
    out_path = Path(P["s2_dekad_csv"])
    done = pd.read_csv(out_path) if out_path.exists() else pd.DataFrame()
    frames = [done] if len(done) else []
    for season in cfg["seasons_harvest_year"]:
        for d in dekads(season):
            if len(done) and ((done.season == season) & (done.step == d["step"])).any():
                continue
            col = vi_collection(ee, cfg, d["start"], d["end"], region)
            med = col.median()
            obs = col.select("ndvi").count().rename("obs")
            valid = med.select("ndvi").mask().rename("valid")
            img = med.addBands(obs).addBands(valid).updateMask(crop.selfMask())
            res = img.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=s["district_stats_scale_m"],
                                    tileScale=4).getInfo()
            rows = [dict(district_id=f["properties"]["district_id"], season=season, step=d["step"],
                         start_date=d["start"], end_date=d["end"],
                         ndvi=f["properties"].get("ndvi"), evi=f["properties"].get("evi"),
                         ndwi=f["properties"].get("ndwi"), valid_obs=f["properties"].get("obs"),
                         valid_frac=f["properties"].get("valid")) for f in res["features"]]
            frames.append(pd.DataFrame(rows))
            out_path.parent.mkdir(parents=True, exist_ok=True)
            pd.concat(frames, ignore_index=True).to_csv(out_path, index=False)     # resumable after every dekad
            log.info("season %s step %s done", season, d["step"])
    return 0


# ---- patch arrays ---------------------------------------------------------------------------------------------
def patch_image(ee, cfg, harvest_year: int, region):
    """12 bands: ndvi, evi, ndwi for each of the four periods; masked pixels become NODATA."""
    bands = []
    for name, (a, b) in period_dates(harvest_year).items():
        comp = vi_collection(ee, cfg, a, b, region).median()
        bands.append(comp.rename([f"{k}_{name}" for k in INDEX_BANDS]))
    return ee.Image.cat(bands).unmask(NODATA).toFloat()


def structured_to_array(arr) -> np.ndarray:
    """Earth Engine returns a numpy structured array with one field per band; stack it to (bands, h, w)."""
    return np.stack([arr[name] for name in arr.dtype.names]).astype("float32")


def build_npz_arrays(patches: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Stack patches (K, 12, h, w); NODATA becomes NaN; mask (K, 4, h, w) is True where a period has a valid NDVI."""
    x = np.stack(patches).astype("float32")
    mask = np.stack([x[:, i * 3] != NODATA for i in range(4)], axis=1)
    return np.where(x == NODATA, np.nan, x).astype("float32"), mask


def fetch_patch(ee, cfg, image, lon: float, lat: float) -> tuple[np.ndarray, int, dict]:
    """Download one 64x64 patch at 20 m in the local UTM zone. Returns (array 12x64x64, epsg, grid)."""
    import pyproj
    p = cfg["patches"]
    epsg = utm_epsg(lon, lat)
    e, n = pyproj.Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)
    g = patch_grid(e, n, p["patch_size_px"], p["pixel_size_m"])
    req = {"expression": image, "fileFormat": "NUMPY_NDARRAY",
           "grid": {"dimensions": {"width": g["width"], "height": g["height"]},
                    "affineTransform": {k: g[k] for k in ("scaleX", "shearX", "translateX", "shearY", "scaleY", "translateY")},
                    "crsCode": f"EPSG:{epsg}"}}
    return structured_to_array(ee.data.computePixels(req)), epsg, g


def run_arrays(ee, cfg) -> int:
    P = cfg["paths"]
    loc = pd.read_csv(P["patch_locations_csv"])
    _, geoms = districts_fc(ee, P["districts_geojson"])
    out = Path(P["patch_arrays_dir"])
    out.mkdir(parents=True, exist_ok=True)
    for season in cfg["seasons_harvest_year"]:
        for did, g in loc.groupby("district_id"):
            f = out / f"{did}_{season}.npz"
            if f.exists():
                continue
            img = patch_image(ee, cfg, season, geoms[did])
            xs, epsgs = [], []
            for r in g.itertuples():
                x, epsg, _ = fetch_patch(ee, cfg, img, r.lon, r.lat)
                xs.append(x)
                epsgs.append(epsg)
            x, mask = build_npz_arrays(xs)
            np.savez_compressed(f, x=x, mask=mask, patch_ids=g.patch_id.to_numpy().astype(str), epsg=np.array(epsgs))
            log.info("wrote %s", f)
    return 0


# ---- smoke test -------------------------------------------------------------------------------------------------
def smoke(ee, cfg) -> int:
    """Checks the assumptions of this module on one district. Prints PASS or FAIL lines."""
    P = cfg["paths"]
    fails = 0

    def check(name, ok, detail=""):
        nonlocal fails
        print(("PASS " if ok else "FAIL ") + name, detail)
        fails += 0 if ok else 1

    fc, geoms = districts_fc(ee, P["districts_geojson"])
    did = "faisalabad" if "faisalabad" in geoms else next(iter(geoms))
    geom = geoms[did]
    raw = ee.ImageCollection(S2).filterBounds(geom).filterDate("2020-01-01", "2020-01-11")
    n = raw.size().getInfo()
    check("Sentinel-2 L2A scenes found (Jan 2020)", n > 0, f"{n} scenes")
    col = vi_collection(ee, cfg, date(2020, 1, 1), date(2020, 1, 10), geom)
    check("index bands present", set(col.first().bandNames().getInfo()) == set(INDEX_BANDS), col.first().bandNames().getInfo())
    for a_, b_ in ((date(2018, 12, 1), date(2018, 12, 31)), (date(2020, 1, 1), date(2020, 1, 31))):
        total, gaps = cloud_link_gaps(ee, cfg, geom, a_, b_)
        check(f"Cloud Score+ linked to every scene {a_}..{b_}", gaps == 0, f"{total} scenes, {gaps} without a cloud score")
    check("scenes exist in December 2018 (start of season 2018-19)", cloud_link_gaps(ee, cfg, geom, date(2018, 12, 1), date(2018, 12, 31))[0] > 0)
    check("scenes in November 2018 (informational; may be 0)", True, f"{cloud_link_gaps(ee, cfg, geom, date(2018, 11, 1), date(2018, 11, 30))[0]} scenes")
    wc = cropland_mask(ee, cfg)
    frac = wc.reduceRegion(ee.Reducer.mean(), geom, 100, maxPixels=1e9, tileScale=4).getInfo()
    check("WorldCover cropland fraction in (0,1)", 0 < (frac.get("crop") or 0) < 1, frac)
    cand = candidate_windows(ee, cfg, geom, cfg["patches"]["relaxed_min_cropland_fraction"])
    check("candidate windows returned", len(cand) > 0, f"{len(cand)} windows at >= relaxed fraction")
    if len(cand):
        r = cand.iloc[0]
        img = patch_image(ee, cfg, 2020, geom)
        try:
            x, epsg, _ = fetch_patch(ee, cfg, img, r.lon, r.lat)
            check("patch download shape", x.shape == (12, 64, 64), f"{x.shape} EPSG:{epsg}")
        except Exception as exc:      # noqa: BLE001 - report any API mismatch
            check("patch download (computePixels)", False, repr(exc)[:300])
    print("RESULT:", "all checks passed" if not fails else f"{fails} check(s) failed")
    return 1 if fails else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["smoke", "patches", "first-acquisition", "s2-dekads", "arrays"])
    ap.add_argument("--project", required=True, help="Google Cloud project registered for Earth Engine")
    ap.add_argument("--config", default="configs/config.yaml")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(a.config)
    ee = init_ee(a.project)
    fn = {"smoke": smoke, "patches": run_patches, "first-acquisition": run_first_acquisition,
          "s2-dekads": run_s2_dekads, "arrays": run_arrays}[a.command]
    return fn(ee, cfg)


if __name__ == "__main__":
    sys.exit(main())
