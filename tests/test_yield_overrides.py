"""The three documented overrides for the 2021-22 CRS report (previous season 2020-21, hectares)."""
import csv
from pathlib import Path

import pandas as pd
import pytest

from src.data.yield_extract import (ExtractionError, apply_overrides, assemble, extract_from_texts,
                                    load_config, overrides_audit)
from tests.test_yield_real_rows import pages_2122

ROOT = Path(__file__).resolve().parents[1]
FILE = "Final Rabi Estimates 2021-22.pdf"
EXPECTED = {"Attock": (23.15, 203.15), "Sargodha": (59.89, 207.60), "R.Y. Khan": (296.93, 296.63)}


def overrides() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/raw/yield_overrides.csv")


def test_override_file_has_exactly_the_three_documented_corrections():
    ov = overrides()
    assert sorted(ov.district_raw) == sorted(EXPECTED)
    assert set(ov.file) == {FILE} and FILE in {r["file"] for r in load_config(str(ROOT / "configs/config.yaml"))["yield_reports"]}
    assert set(ov.table) == {"area_kha"} and set(ov.role) == {"previous"}
    for r in ov.itertuples():
        printed, value = EXPECTED[r.district_raw]
        assert r.printed_value == pytest.approx(printed) and r.value == pytest.approx(value)
        assert len(r.reason) > 150 and "acres" in r.reason and "t/ha" in r.reason and "kg/ha" in r.reason
    with open(ROOT / "data/raw/yield_overrides.csv", newline="") as f:
        assert next(csv.reader(f)) == ["file", "table", "role", "district_raw", "printed_value", "value", "reason"]


def test_overrides_apply_only_to_the_three_rows_and_keep_the_printed_values():
    raw = extract_from_texts(pages_2122(), FILE)
    for d, (printed, _) in EXPECTED.items():          # the parser reads the printed typos as expected
        row = raw[(raw.table == "area_kha") & (raw.role == "previous") & (raw.district_raw == d)].iloc[0]
        assert row.value == pytest.approx(printed)
    fixed = apply_overrides(raw, overrides())
    changed = fixed[fixed.row_check == "override"]
    assert len(changed) == 3 and set(changed.district_raw) == set(EXPECTED)
    for r in changed.itertuples():
        printed, value = EXPECTED[r.district_raw]
        assert (r.table, r.role, r.season) == ("area_kha", "previous", 2021)
        assert r.original_value == pytest.approx(printed) and r.value == pytest.approx(value)
        assert r.override_reason.strip()
    cur = fixed[(fixed.table == "area_kha") & (fixed.role == "current") & fixed.district_raw.isin(EXPECTED)]
    assert cur.original_value.isna().all() and (cur.row_check == "ok").all()     # current season untouched
    same = fixed.drop(columns=["value", "row_check", "original_value", "override_reason"]).merge(
        raw.drop(columns=["value", "row_check", "original_value", "override_reason"]), how="outer", indicator=True)
    assert (same._merge == "both").all()                                          # nothing else changed
    audit = overrides_audit(fixed)
    assert sorted(audit.district_raw) == sorted(EXPECTED) and audit.reason.str.len().gt(0).all()
    for r in audit.itertuples():
        assert r.printed_value == pytest.approx(EXPECTED[r.district_raw][0])
        assert r.corrected_value == pytest.approx(EXPECTED[r.district_raw][1])


def test_corrected_values_pass_validation_and_flow_into_yields():
    res = assemble(apply_overrides(extract_from_texts(pages_2122(), FILE), overrides()))
    errs = res.validation[(res.validation.level == "error") & ~res.validation.detail.str.contains("missing districts")]
    assert errs.empty, errs
    y = res.yield_df[res.yield_df.season == 2021].set_index("district_id")
    assert y.loc["attock", "yield_t_ha"] == pytest.approx(359.0 / 203.15, rel=1e-6)
    assert y.loc["sargodha", "yield_t_ha"] == pytest.approx(616.63 / 207.60, rel=1e-6)
    assert y.loc["rahim_yar_khan", "yield_t_ha"] == pytest.approx(1037.05 / 296.63, rel=1e-6)
    assert y.loc[["attock", "sargodha", "rahim_yar_khan"], "n_overrides"].eq(1).all()
    assert y.loc[["jhelum", "faisalabad", "layyah"], "n_overrides"].eq(0).all()
    assert y.loc[["attock", "sargodha", "rahim_yar_khan"], "source_role"].eq("previous").all()


def test_override_guards():
    raw = extract_from_texts(pages_2122(), FILE)
    ov = overrides()
    with pytest.raises(ExtractionError, match="expected"):                     # printed value does not match the report
        apply_overrides(raw, ov.assign(printed_value=[1.0, 2.0, 3.0]))
    with pytest.raises(ExtractionError, match="matches 0 rows"):
        apply_overrides(raw, ov.assign(district_raw=["Atock", "Sargodha", "R.Y. Khan"]))
    with pytest.raises(ExtractionError, match="no reason"):
        apply_overrides(raw, ov.assign(reason=["", "x", "y"]))
