"""Boundary harmonisation tests on SYNTHETIC polygons (squares). They test the logic only; the real file has
not been seen. Real boundary names and columns are checked with `python -m src.data.boundaries --inspect`."""
import geopandas as gpd
import pytest
import yaml
from shapely.geometry import box

from src.data.boundaries import BoundaryError, harmonise, inspect_boundaries, main, validate
from src.data.districts import CANONICAL

S = 0.5   # degrees; synthetic squares


def make(extra=(), drop=(), crs="EPSG:4326"):
    rows = []
    for i, d in enumerate(CANONICAL):
        if d in drop:
            continue
        x, y = 70 + (i % 6) * S, 28 + (i // 6) * S
        name = {"toba_tek_singh": "T.T. Singh", "dera_ghazi_khan": "D.G. Khan", "rahim_yar_khan": "Rahim Yar Khan"}.get(d, d.replace("_", " ").title())
        rows.append((name, "Punjab", box(x, y, x + S, y + S)))
    far = 76
    for k, (name, prov) in enumerate(extra):
        rows.append((name, prov, box(far + k * S, 28, far + k * S + S, 28 + S)))
    gdf = gpd.GeoDataFrame({"ADM3_EN": [r[0] for r in rows], "ADM1_EN": [r[1] for r in rows]},
                           geometry=[r[2] for r in rows], crs="EPSG:4326")
    return gdf.to_crs(crs)


NEW = [("Murree", "Punjab"), ("Talagang", "Punjab"), ("Wazirabad", "Punjab"), ("Kot Addu", "Punjab"), ("Taunsa", "Punjab")]
OTHER = [("Islamabad", "Islamabad"), ("Karachi East", "Sindh")]


def test_harmonise_gives_36_districts_and_merges_new_ones():
    g = harmonise(make(NEW + OTHER), "ADM3_EN", "ADM1_EN", "Punjab")
    assert list(g.district_id) == CANONICAL and len(g) == 36
    n = dict(zip(g.district_id, g.n_source_polygons))
    assert n["rawalpindi"] == n["chakwal"] == n["gujranwala"] == n["muzaffargarh"] == n["dera_ghazi_khan"] == 2
    assert n["lahore"] == 1
    rwp = g[g.district_id == "rawalpindi"].geometry.iloc[0]
    assert rwp.geom_type == "MultiPolygon" and len(rwp.geoms) == 2          # parent plus the merged new district
    assert g.crs.to_string() == "EPSG:4326"


def test_province_filter_removes_other_provinces_and_islamabad():
    g = harmonise(make(NEW + OTHER), "ADM3_EN", "ADM1_EN", "Punjab")
    assert set(g.district_id) == set(CANONICAL)               # Karachi East never reaches name matching
    with pytest.raises(BoundaryError, match="no features"):
        harmonise(make(), "ADM3_EN", "ADM1_EN", "Balochistan")


def test_islamabad_is_dropped_by_name_and_unknown_names_stop_the_run():
    ok = harmonise(make([("Islamabad", "Punjab")]), "ADM3_EN")
    assert len(ok) == 36
    with pytest.raises(BoundaryError, match="Atlantis"):
        harmonise(make([("Atlantis", "Punjab")]), "ADM3_EN")
    with pytest.raises(BoundaryError, match="name column"):
        harmonise(make(), "NOPE")


def test_reprojected_input_gives_the_same_districts_and_areas():
    a = harmonise(make(NEW), "ADM3_EN")
    b = harmonise(make(NEW, crs="EPSG:32643"), "ADM3_EN")
    assert list(a.district_id) == list(b.district_id)
    ea, eb = validate(a, area_bounds=(1, 1e9)), validate(b, area_bounds=(1, 1e9))
    assert (abs(ea.area_km2 - eb.area_km2) / ea.area_km2 < 0.01).all()


def test_validation_catches_missing_districts_bad_area_and_overlaps():
    g = harmonise(make(), "ADM3_EN")
    areas = validate(g, area_bounds=(1, 1e9))
    assert len(areas) == 36 and (areas.area_km2 > 0).all()
    with pytest.raises(BoundaryError, match="missing"):
        validate(harmonise(make(drop=("lahore",)), "ADM3_EN"), area_bounds=(1, 1e9))
    with pytest.raises(BoundaryError, match="sanity bounds"):
        validate(g, area_bounds=(190000, 215000))              # the synthetic squares are far larger than Punjab
    o = g.copy()
    o.loc[o.district_id == "attock", "geometry"] = o.loc[o.district_id == "jhelum", "geometry"].iloc[0]
    with pytest.raises(BoundaryError, match="overlap"):
        validate(o, area_bounds=(1, 1e9))


def test_command_line_inspect_and_build(tmp_path, capsys):
    folder = tmp_path / "raw"
    folder.mkdir()
    make(NEW + OTHER).to_file(folder / "adm3.shp")
    inspect_boundaries(folder)
    out = capsys.readouterr().out
    assert "ADM3_EN" in out and "ADM1_EN" in out
    cfg = yaml.safe_load(open("configs/config.yaml"))
    cfg["boundaries"].update(path=str(folder), layer="adm3", name_column="ADM3_EN", province_column="ADM1_EN",
                             total_area_km2_bounds=[1, 1e9], simplify_tolerance_deg=0)
    cfg["paths"].update(districts_geojson=str(tmp_path / "d.geojson"), district_areas_csv=str(tmp_path / "a.csv"))
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    assert main(["--config", str(tmp_path / "cfg.yaml"), "--build"]) == 0
    back = gpd.read_file(tmp_path / "d.geojson")
    assert len(back) == 36 and set(back.district_id) == set(CANONICAL)
    cfg["boundaries"]["name_column"] = None
    (tmp_path / "cfg2.yaml").write_text(yaml.safe_dump(cfg))
    assert main(["--config", str(tmp_path / "cfg2.yaml"), "--build"]) == 2          # refuses to guess the column
