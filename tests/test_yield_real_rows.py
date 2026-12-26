"""Parser tests on REAL rows copied from two CRS reports (2023-24 and 2021-22 layouts).

They test parsing, harmonisation and validation logic. They do not replace running the extractor
on the full PDFs.
"""
import pandas as pd
import pytest

from src.data.districts import CANONICAL, resolve_district
from src.data.yield_extract import (ExtractionError, apply_overrides, assemble, extract_from_texts,
                                    select_totals)

# ---------- 2023-24 layout: unit title before the table, "PUNJAB", "Muree", new districts ----------
HEAD_2324 = """FINAL ESTIMATE OF WHEAT CROP
PUNJAB 2023-24
({unit})
Divisions /
Districts
2023-24 2022-23 % age ± over last year
Source: Crop Reporting Service, Agriculture Deptt, Punjab
IRRI UN-IRRI TOTAL IRRI UN-IRRI TOTAL IRRI UN-IRRI TOTAL
"""
ROWS_2324 = {
    "Area in '000 acres": """PUNJAB 15726 1717 17443 14315 1699 16014 9.86 1.06 8.92
RAWALPINDI DV: 86 1490 1576 82 1478 1560 4.9 1.0
Rawalpindi 11 402 413 11 391 402
Muree 13 13 14 14
Islamabad 49 49 82 82
Chakwal 15 251 266 14 235 249
Talagang 6 131 137 4 128 132
Faisalabad 653 653 576 576
Gujranwala 409 409 401 401
Wazirabad 187 187 182 182
Muzzafargargh 380 380 349 349
Kot Addu 246 246 230 230
Rajan Pur 505 4 509 452 6 458""",
    "Area in '000 hect": """PUNJAB 6364 695 7059 5793 688 6481 9.9 1.1 8.9
Rawalpindi 4.5 162.7 167.1 4.5 158.2 162.7
Muree 5.3 5.3 5.7 5.7
Islamabad 19.8 19.8 33.2 33.2
Chakwal 6.1 101.6 107.6 5.7 95.1 100.8
Talagang 2.4 53.0 55.4 1.6 51.8 53.4
Faisalabad 264.3 264.3 233.1 233.1
Gujranwala 165.5 165.5 162.3 162.3
Wazirabad 75.7 75.7 73.7 73.7
Muzzafargargh 153.8 153.8 141.2 141.2
Kot Addu 99.6 99.6 93.1 93.1
Rajan Pur 204.4 1.6 206.0 182.9 2.4 185.3""",
    "Production in '000 tons": """PUNJAB 22826 1417 24243 19965 1260 21225 14.3 12.4 14.2
Rawalpindi 12.6 401.2 413.8 13.2 327.4 340.6
Muree 8.1 8.1 8.5 8.5
Islamabad 48.2 48.2 64.2 64.2
Chakwal 15.2 232.8 248.0 19.2 159.3 178.5
Talagang 6.6 83.8 90.4 5.4 88.8 94.2
Faisalabad 994.7 994.7 852.9 852.9
Gujranwala 578.7 578.7 544.6 544.6
Wazirabad 242.4 242.4 235.0 235.0
Muzzafargargh 546.9 546.9 461.0 461.0
Kot Addu 343.5 343.5 269.8 269.8
Rajan Pur 787.0 3.6 790.6 644.0 5.1 649.1""",
    "Avg.Yield Kg/Hect": """PUNJAB 3587 2039 3435 3447 1833 3276 4.1 11.3 4.9
Rawalpindi 2819 2466 2476 2970 2069 2094
Muree 1547 1547 1494 1494
Islamabad 2430 2430 1934 1934
Chakwal 2504 2292 2304 3381 1675 1771
Talagang 2714 1582 1631 3317 1715 1763
Faisalabad 3764 3764 3659 3659
Gujranwala 3496 3496 3356 3356
Wazirabad 3203 3203 3191 3191
Muzzafargargh 3556 3556 3264 3264
Kot Addu 3451 3451 2899 2899
Rajan Pur 3851 2224 3838 3521 2104 3503""",
}


def pages_2324():
    return [HEAD_2324.format(unit=u) + rows + f"\nPage No. {i}" for i, (u, rows) in enumerate(ROWS_2324.items(), 1)]


# ---------- 2021-22 layout: unit title AFTER the table, "THE PUNJAB", "Jehlum", "R.Y. Khan" ----------
TAIL_2122 = """
Source: Crop Reporting Service, Punjab
({unit})
2021-22 2020-21 %age Inc / Dec over L.Y
{n}"""
HEAD_2122 = """ FINAL ESTIMATE OF WHEAT CROP
FOR THE YEAR 2021-22 IN THE PUNJAB
DIVISIONS/
DISTRICTS IRRI UN-IRRI TOTAL IRRI UN-IRRI TOTAL IRRI UN-IRRI TOTAL
"""
ROWS_2122 = {
    "AREA IN '000' ACRES": """THE PUNJAB 14537 1673 16210 14826 1844 16670 -1.9 -9.3 -2.8
NORTH PUNJAB 7914 1666 9580 8064 1812 9876 -1.9 -8.1 -3.0
Attock 14 438 452 8 494 502
Jehlum 35 156 191 30 170 200
Sargodha 482 482 513 513
Faisalabad 595 595 629 629
Layyah 675 675 660 19 679
R.Y. Khan 685 685 733 733""",
    "AREA IN '000' HECTARES": """THE PUNJAB 5882.80 677.03 6559.83 5999.76 746.2 6745.99 -1.9 -9.3 -2.8
NORTH PUNJAB 3202.63 674.20 3876.83 3263.32 733.28 3996.60 -1.9 -8.1 -3.0
Attock 5.67 177.25 182.92 3.24 199.91 23.15
Jehlum 14.16 63.13 77.29 12.14 68.79 80.93
Sargodha 195.05 195.05 207.60 59.89
Faisalabad 240.78 240.78 254.54 254.54
Layyah 273.16 273.16 267.09 7.69 274.78
R.Y. Khan 277.20 277.20 296.63 296.93""",
    "PROD: IN '000' TONNES": """THE PUNJAB 18886 1146.25 20032 19694 1206.4 20900 -4.1 -5.0 -4.2
NORTH PUNJAB 9628.69 1140.77 10769.46 10467 1194.41 11661 -8.0 -4.5 -7.6
Attock 18.81 291.53 310.34 9.25 349.75 359
Jehlum 40.59 111.63 152.22 29.02 86.84 115.86
Sargodha 545.62 545.62 616.63 616.63
Faisalabad 788.73 788.73 844.62 844.62
Layyah 817.83 817.83 770.62 6.79 777.41
R.Y. Khan 1028.05 1028.05 1037.05 1037.05""",
    "AV.YIELD IN KGS/HECT": """THE PUNJAB 3210 1693 3053 3283 1616 3098 -2.2 4.7 -1.4
NORTH PUNJAB 3007 1692 2778 3207 1629 2918 -6.3 3.9 -4.8
Attock 3320 1645 1697 2858 1750 1767
Jehlum 2865 1768 1970 2390 1262 1431
Sargodha 2797 2797 2970 2970
Faisalabad 3276 3276 3318 3318
Layyah 2994 2994 2885 883 2829
R.Y. Khan 3709 3709 3496 3496""",
}
TOC_2122 = """TABLE OF CONTENTS
Crop Name Page#
Wheat Crop 1
Gram Crop 6
Final Estimate Of Wheat Crop In The Punjab For The Year 2020-21 1"""


def pages_2122():
    out = [TOC_2122]
    for i, (u, rows) in enumerate(ROWS_2122.items(), 1):
        out.append(HEAD_2122 + rows + TAIL_2122.format(unit=u, n=i))
    return out


# ---------------------------------------------------------------------------------------------
def test_select_totals_all_row_shapes():
    assert select_totals([281, 117, 398, 279, 115, 394], True, 1.5)[:2] == (398, 394)
    assert select_totals([13, 13, 14, 14], True, 1.5)[:2] == (13, 14)
    assert select_totals([86, 1490, 1576, 82, 1478, 1560, 4.9, 1.0, 1.0], True, 1.5)[:2] == (1576, 1560)
    assert select_totals([10, 5, 15, 20, 20], True, 0.15)[:2] == (15, 20)       # 3 + 2 numbers
    assert select_totals([20, 20, 10, 5, 15], True, 0.15)[:2] == (20, 15)       # 2 + 3 numbers
    assert select_totals([1, 2, 3, 4, 5], False, 0.0) is None
    # a typo in only the previous season is flagged only for the previous season
    cur_chk, prev_chk = select_totals([5.67, 177.25, 182.92, 3.24, 199.91, 23.15], True, 0.15)[2:4]
    assert (cur_chk, prev_chk) == ("ok", "irri_plus_unirri_not_total")


def test_district_resolution():
    assert resolve_district("Muree") == ("rawalpindi", "merged")
    assert resolve_district("Talagang") == ("chakwal", "merged")
    assert resolve_district("Taunsa") == ("dera_ghazi_khan", "merged")
    assert resolve_district("Jehlum") == ("jhelum", "ok")
    assert resolve_district("R.Y. Khan") == ("rahim_yar_khan", "ok")
    assert resolve_district("Islamabad")[1] == "excluded"
    assert resolve_district("THE PUNJAB")[1] == "aggregate"
    assert resolve_district("Atlantis")[1] == "unknown"
    assert len(CANONICAL) == 36 and len(set(CANONICAL)) == 36


def test_layout_2023_24():
    long_df = extract_from_texts(pages_2324(), "r2324.pdf")
    assert set(long_df.season) == {2023, 2024}
    r = assemble(long_df)
    cur = r.yield_df[r.yield_df.season == 2024].set_index("district_id")
    assert cur.loc["chakwal", "yield_t_ha"] == pytest.approx(338.4 / 163.0, rel=1e-6)       # Chakwal + Talagang
    assert cur.loc["rawalpindi", "yield_t_ha"] == pytest.approx(421.9 / 172.4, rel=1e-6)    # + Muree
    assert cur.loc["gujranwala", "yield_t_ha"] == pytest.approx(821.1 / 241.2, rel=1e-6)    # + Wazirabad
    assert cur.loc["muzaffargarh", "yield_t_ha"] == pytest.approx(890.4 / 253.4, rel=1e-6)  # + Kot Addu
    assert cur.loc["faisalabad", "yield_t_ha"] == pytest.approx(3.7632, abs=1e-3)
    assert set(r.yield_df.source_role) == {"current", "previous"}
    district_errors = r.validation[(r.validation.level == "error") & ~r.validation.detail.str.contains("missing districts")]
    assert district_errors.empty, district_errors


def test_layout_2021_22_older_format_and_toc():
    long_df = extract_from_texts(pages_2122(), "r2122.pdf")   # TOC page ignored, units found after tables
    assert set(long_df.table) == {"area_kacres", "area_kha", "production_kt", "yield_kg_ha"}
    assert set(long_df.season) == {2021, 2022}
    r = assemble(long_df)
    errs = r.validation[r.validation.level == "error"]
    bad = set(errs.district_raw) - {""}
    assert {"Attock", "Sargodha", "R.Y. Khan"} <= bad          # printed typos in the previous season
    assert not ({"Faisalabad", "Jehlum", "Layyah"} & bad)       # clean rows pass
    assert set(errs[errs.district_raw == "Attock"].role) == {"previous"}   # current season is fine
    layyah_kg = r.validation[(r.validation.district_raw == "Layyah") & (r.validation.level == "warning")]
    assert not layyah_kg.empty                                  # 5-number printed yield is reported, not silent


def test_documented_override_clears_a_confirmed_typo():
    long_df = extract_from_texts(pages_2122(), "r2122.pdf")
    ov = pd.DataFrame([dict(file="r2122.pdf", table="area_kha", role="previous", district_raw="Attock",
                            value=203.15, reason="3.24 + 199.91 = 203.15; acres table 502k x 0.404686 = 203.15")])
    fixed = apply_overrides(long_df, ov)
    r = assemble(fixed)
    attock_err = r.validation[(r.validation.district_raw == "Attock") & (r.validation.level == "error")]
    assert attock_err.empty, attock_err
    prev = r.yield_df[(r.yield_df.season == 2021) & (r.yield_df.district_id == "attock")].iloc[0]
    assert prev.n_overrides == 1
    assert prev.yield_t_ha == pytest.approx(359.0 / 203.15, rel=1e-4)
    with pytest.raises(ExtractionError, match="no reason"):
        apply_overrides(long_df, ov.assign(reason=""))


def test_unknown_district_and_missing_table_fail_loudly():
    bad = pages_2324()
    bad[1] += "\nAtlantis 1.0 1.0 1.0 1.0"
    with pytest.raises(ExtractionError, match="Atlantis"):
        extract_from_texts(bad, "x.pdf")
    with pytest.raises(ExtractionError, match="not found"):
        extract_from_texts(pages_2324()[:2], "x.pdf")
    odd = pages_2324()
    odd[2] = odd[2].replace("(Production in '000 tons)", "(Production in bags)")
    with pytest.raises(ExtractionError, match="unit"):
        extract_from_texts(odd, "x.pdf")
