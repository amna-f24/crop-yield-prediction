"""Rows copied from the real CRS 2020-21 report. It prints each wheat table twice (pages 1-5 and
6-10, identical numbers), writes production in whole thousands, and uses '(000)' unit titles."""
import pytest

from src.data.yield_extract import ExtractionError, assemble, extract_from_texts

HEAD = """FINAL ESTIMATE OF WHEAT CROP
 PUNJAB 2020-21
Crop Reporting Service, Punjab
IRRI UN-IRRI TOTAL IRRI UN-IRRI TOTAL IRRI UN-IRRI TOTAL
"""
TAIL = """
{unit}
DIVISIONS / 2020-21 2019-20 % age ± over last year
DISTRICTS
{n}"""
TABLES = {
    "AREA IN (000) ACRES": """PUNJAB 14826 1844 16670 14293 1807 16100 3.7 2 3.5
RAWALPINDI DIV: 47 1512 1559 47 1473 1520 0.0 0.0 2.6
Attock 8 494 502 15 482 497
Rawalpindi 2 381 383 4 370 374
Islamabad 91 91 85 85
Sargodha 513 513 512 512
Chakwal 7 376 383 0 382 382""",
    "PRODUCTION IN (000) TONS": """PUNJAB 19693.7 1206.34 20900 18262.9 1138.98 19401.9 7.8 5.9 7.7
Attock 9 350 359 15 316 331
Rawalpindi 2 255 256 5 225 230
Islamabad 58 58 55 55
Sargodha 617 617 559 559
Chakwal 8 253 261 0 266 266""",
    "AREA IN (000) HECTARES": """PUNJAB 5999.76 746.23 6745.99 5784.06 731.26 6515.32 3.7 2.0 3.5
Attock 3.24 199.91 203.15 6.07 195.05 201.12
Rawalpindi 0.81 154.18 154.99 1.62 149.73 151.35
Islamabad 36.83 36.83 34.40 34.40
Sargodha 207.60 207.60 207.19 207.19
Chakwal 2.83 152.16 154.99 154.59 154.59""",
    "AVG. YIELD IN KG / HECTARE": """PUNJAB 3283 1616 3098 3157 1558 2978 4.0 3.7 4.0
Attock 2858 1750 1767 2466 1619 1644
Rawalpindi 1866 1654 1655 2897 1505 1520
Islamabad 1568 1569 1593 1593
Sargodha 2970 2970 2696 2696
Chakwal 2693 1664 1682 1718 1718""",
}


def one_copy(start):
    return [HEAD + rows + TAIL.format(unit=u, n=start + i) for i, (u, rows) in enumerate(TABLES.items())]


def test_repeated_tables_are_collapsed_and_reported():
    long_df = extract_from_texts(one_copy(1) + one_copy(6), "r2021.pdf")      # same tables printed twice
    r = assemble(long_df)
    info = r.validation[r.validation.level == "info"]
    assert len(info) == 4 and info.detail.str.contains("pages").all()          # one note per table, nothing hidden
    attock = r.yield_df[(r.yield_df.district_id == "attock") & (r.yield_df.season == 2021)].iloc[0]
    assert attock.yield_t_ha == pytest.approx(359 / 203.15, rel=1e-6) and attock.source_pages == "3;2;4"   # first copy


def test_whole_number_production_and_punjab_total_do_not_raise_false_errors():
    r = assemble(extract_from_texts(one_copy(1), "r2021.pdf"))
    errs = r.validation[(r.validation.level == "error") & ~r.validation.detail.str.contains("missing districts")]
    assert errs.empty, errs      # Rawalpindi 2 + 255 vs 256, and the PUNJAB 19693.7 + 1206.34 vs 20900 row
    cur = r.yield_df[r.yield_df.season == 2021].set_index("district_id")
    assert cur.loc["rawalpindi", "yield_t_ha"] == pytest.approx(256 / 154.99, rel=1e-6)
    assert "islamabad" not in cur.index
    warn = r.validation[(r.validation.district_raw == "Chakwal") & (r.validation.level == "warning")]
    assert not warn.empty                                                      # 5-number printed yield is reported


def test_repeated_table_with_different_numbers_is_rejected():
    changed = one_copy(6)
    changed[1] = changed[1].replace("Attock 9 350 359 15 316 331", "Attock 9 350 358 15 316 331")
    with pytest.raises(ExtractionError, match="Duplicate records"):
        assemble(extract_from_texts(one_copy(1) + changed, "r2021.pdf"))
