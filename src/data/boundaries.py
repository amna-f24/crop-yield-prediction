"""District boundaries: load a polygon file, map names to the 36 project districts, dissolve merges.

The file comes from the user (HDX COD-AB Pakistan, September 2022, is the planned source). Its
exact layer and column names are not known in advance, so run --inspect first and put the layer,
name column and province column into configs/config.yaml. Names that cannot be mapped stop the run.

Run:
    python -m src.data.boundaries --inspect
    python -m src.data.boundaries --build
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd

from src.data.districts import CANONICAL, EXCLUDED
from src.data.districts import resolve_district
from src.data.yield_extract import load_config

log = logging.getLogger(__name__)
AREA_CRS = "EPSG:6933"      # global equal-area CRS, used for areas only


class BoundaryError(RuntimeError):
    pass


def find_files(path: str | Path) -> list[Path]:
    p = Path(path)
    if p.is_file():
        return [p]
    return sorted([*p.rglob("*.shp"), *p.rglob("*.geojson"), *p.rglob("*.gpkg")])


def inspect_boundaries(path: str | Path) -> None:
    """Print every candidate layer with its columns and a few values, to choose the config entries."""
    files = find_files(path)
    if not files:
        raise BoundaryError(f"No .shp, .geojson or .gpkg files under {path}")
    for f in files:
        gdf = gpd.read_file(f)
        print(f"\n== {f}  ({len(gdf)} features, CRS {gdf.crs})")
        for c in gdf.columns:
            if c == "geometry":
                continue
            vals = gdf[c].dropna().astype(str).unique()[:4].tolist()
            print(f"   {c:<20} {len(gdf[c].dropna().unique()):>5} distinct   e.g. {vals}")


def load_boundaries(path, layer=None) -> gpd.GeoDataFrame:
    files = find_files(path)
    if layer:
        files = [f for f in files if layer in (f.stem, f.name)]
    if len(files) != 1:
        raise BoundaryError(f"Expected exactly one boundary file for layer={layer!r} under {path}, found "
                            f"{[str(f) for f in files]}")
    return gpd.read_file(files[0])


def harmonise(gdf: gpd.GeoDataFrame, name_column: str, province_column: str | None = None,
              province_value: str | None = "Punjab", simplify_tol: float = 0.0) -> gpd.GeoDataFrame:
    """Return one polygon per project district (EPSG:4326), merging new districts into their parents."""
    if name_column not in gdf.columns:
        raise BoundaryError(f"name column {name_column!r} not in {list(gdf.columns)}")
    g = gdf.copy()
    if province_column:
        if province_column not in g.columns:
            raise BoundaryError(f"province column {province_column!r} not in {list(g.columns)}")
        g = g[g[province_column].astype(str).str.strip().str.lower() == str(province_value).lower()]
        if g.empty:
            raise BoundaryError(f"no features with {province_column} == {province_value!r}")
    if g.crs is None:
        raise BoundaryError("boundary file has no CRS")
    g = g.to_crs("EPSG:4326")
    ids, unknown = [], []
    for raw in g[name_column].astype(str):
        did, status = resolve_district(raw)
        if status in ("ok", "merged"):
            ids.append(did)
        elif status in ("excluded", "aggregate"):
            ids.append(None)
        else:
            ids.append(None)
            unknown.append(raw)
    if unknown:
        raise BoundaryError("district names not recognised (add aliases to src/data/districts.py or fix the "
                            f"config): {sorted(set(unknown))}")
    g = g.assign(district_id=ids)
    g = g[g.district_id.notna() & (g.district_id != EXCLUDED)]
    g["geometry"] = g.geometry.make_valid()
    out = g.dissolve(by="district_id", as_index=False)[["district_id", "geometry"]]
    out["n_source_polygons"] = g.groupby("district_id").size().reindex(out.district_id).to_numpy()
    if simplify_tol:
        out["geometry"] = out.geometry.simplify(simplify_tol, preserve_topology=True)
    out = out.set_index("district_id").loc[[d for d in CANONICAL if d in set(out.district_id)]].reset_index()
    return gpd.GeoDataFrame(out, geometry="geometry", crs="EPSG:4326")


def validate(districts: gpd.GeoDataFrame, expected: int = 36, area_bounds=(190000, 215000),
             max_overlap_km2: float = 50.0) -> pd.DataFrame:
    """Raise on missing districts, invalid geometry, implausible total area or large overlaps."""
    missing = sorted(set(CANONICAL) - set(districts.district_id))
    if missing or len(districts) != expected:
        raise BoundaryError(f"expected {expected} districts, got {len(districts)}; missing: {missing}")
    if districts.district_id.duplicated().any():
        raise BoundaryError("duplicate district ids after dissolve")
    if not districts.geometry.is_valid.all() or districts.geometry.is_empty.any():
        raise BoundaryError("invalid or empty geometry")
    eq = districts.to_crs(AREA_CRS)
    areas = eq.geometry.area / 1e6
    total = float(areas.sum())
    lo, hi = area_bounds
    if not lo <= total <= hi:
        raise BoundaryError(f"total area {total:,.0f} km2 outside the sanity bounds {area_bounds}; "
                            "check the province filter and the layer")
    sindex = eq.sindex
    for i, geom in enumerate(eq.geometry):
        for j in sindex.query(geom, predicate="intersects"):
            if j > i:
                ov = geom.intersection(eq.geometry.iloc[j]).area / 1e6
                if ov > max_overlap_km2:
                    raise BoundaryError(f"{districts.district_id.iloc[i]} and {districts.district_id.iloc[j]} "
                                        f"overlap by {ov:.1f} km2")
    return pd.DataFrame({"district_id": districts.district_id, "area_km2": areas.round(1).to_numpy(),
                         "n_source_polygons": districts.n_source_polygons.to_numpy()})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/config.yaml")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--inspect", action="store_true")
    g.add_argument("--build", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(a.config)
    b, P = cfg["boundaries"], cfg["paths"]
    if a.inspect:
        inspect_boundaries(b["path"])
        print("\nNext: set boundaries.layer, name_column and province_column in configs/config.yaml.")
        return 0
    if not b["name_column"]:
        log.error("boundaries.name_column is not set; run --inspect first")
        return 2
    gdf = load_boundaries(b["path"], b["layer"])
    districts = harmonise(gdf, b["name_column"], b["province_column"], b["province_value"], b["simplify_tolerance_deg"])
    areas = validate(districts, b["expected_districts"], tuple(b["total_area_km2_bounds"]), b["max_overlap_km2"])
    Path(P["districts_geojson"]).parent.mkdir(parents=True, exist_ok=True)
    Path(P["district_areas_csv"]).parent.mkdir(parents=True, exist_ok=True)
    districts.to_file(P["districts_geojson"], driver="GeoJSON")
    areas.to_csv(P["district_areas_csv"], index=False)
    merged = areas[areas.n_source_polygons > 1]
    log.info("Wrote %d districts (%.0f km2). Districts built from several polygons: %s", len(districts),
             areas.area_km2.sum(), dict(zip(merged.district_id, merged.n_source_polygons)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
