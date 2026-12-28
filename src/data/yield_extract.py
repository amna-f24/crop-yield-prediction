"""Extract district wheat area, production and yield from CRS Punjab "Final Rabi Estimates" PDFs.

Each report holds a CURRENT and a PREVIOUS season. Every record keeps its source file, source
pages and role. Per harvest year the current-season record is preferred; the previous-season
record is used only for harvest years that have no current-season report, and overlapping
seasons are cross-checked.

Layouts differ between reports (checked on 2023-24 and 2021-22): unit titles are written
differently and may follow the table, the Punjab total is "PUNJAB" or "THE PUNJAB", and blank cells
vanish from the extracted text. The parser therefore classifies tables by normalised unit text
and stops with an error when it cannot.

Run:  python -m src.data.yield_extract
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import yaml

from src.data.districts import CANONICAL, EXCLUDED, PUNJAB_TOTAL, resolve_district

log = logging.getLogger(__name__)
ACRE_TO_HA = 0.40468564224

YIELD_COLUMNS = [
    "district_id", "season", "season_label", "area_ha", "production_t", "yield_t_ha",
    "n_source_rows", "n_overrides", "source_file", "source_report_season", "source_role",
    "source_pages", "n_sources", "crosscheck_max_rel_diff",
]


class ExtractionError(RuntimeError):
    pass


# --- table recognition -------------------------------------------------------------------
TITLE_RE = re.compile(r"FINAL\s+ESTIMATE\s+OF\s+WHEAT\s+CROP|WHEAT\s*\(\s*FINAL\s+ESTIMATE", re.I)
UNIT_PATTERNS = {   # matched against text upper-cased with punctuation replaced by spaces
    "area_kacres": re.compile(r"AREA IN 000 ACRES"),
    "area_kha": re.compile(r"AREA IN 000 HECT"),
    "production_kt": re.compile(r"PROD(?:UCTION)?(?: IN)? 000 TONN?E?S"),
    "yield_maund_acre": re.compile(r"YIELD IN (?:MDS|MAUNDS?) ?/ ?ACRE"),
    "yield_kg_ha": re.compile(r"YIELD (?:IN )?KGS? ?/ ?HECT"),
}
TABLES = {"area_kacres": True, "area_kha": True, "production_kt": True, "yield_kg_ha": False}  # additive?
REQUIRED_TABLES = ("area_kha", "production_kt", "yield_kg_ha")   # area_kacres is a cross-check only
TOL = {"area_kacres": 1.5, "area_kha": 0.15, "production_kt": 0.15, "yield_kg_ha": 0.0}
NUM = r"-?\d+(?:\.\d+)?"
ROW_RE = re.compile(rf"^([A-Za-z][A-Za-z.\- ]*?)\s+({NUM}(?:\s+{NUM})*)$")
SEASON_RE = re.compile(r"(\d{4})\s*-\s*(\d{2,4})\s+(\d{4})\s*-\s*(\d{2,4})")
MIN_NUMERIC_ROWS = 5   # a page with fewer is a cover page or table of contents, not a table


def season_year(start: str, end: str) -> int:
    """Harvest year of a season label: 2023-24 -> 2024."""
    s = int(start)
    if int(end[-2:]) != (s + 1) % 100:
        raise ExtractionError(f"Bad season label {start}-{end}")
    return s + 1


def label_to_year(label: str) -> int:
    a, b = label.split("-")
    return season_year(a, b)


def season_label(year: int) -> str:
    return f"{year - 1}-{str(year)[-2:]}"


def select_totals(nums: list[float], additive: bool, tol: float, decs: list[int] | None = None):
    """Return (cur_total, prev_total, cur_check, prev_check, cur_index, prev_index) or None.

    Blank cells vanish, so a row has 4 numbers (two single-type groups), 6 (two full groups),
    9 (6 plus percent columns) or 5 (one full group and one single-type group).
    The sum check allows for the rounding of the printed numbers: 1.5 units of the coarsest
    printed decimal place in the group (so whole-number rows tolerate 1.5, 2-decimal rows 0.015).
    Each check is "ok" or names an internal inconsistency in that season's printed numbers.
    """
    def t(ix):
        return tol if not decs else 1.5 * 10 ** (-min(decs[i] for i in ix))

    def single(ix):
        a, b = ix
        return "ok" if (not additive or abs(nums[a] - nums[b]) <= t(ix)) else "single_type_total_mismatch"

    def full(ix):
        a, b, c = ix
        return "ok" if (not additive or abs(nums[a] + nums[b] - nums[c]) <= t(ix)) else "irri_plus_unirri_not_total"

    n = len(nums)
    if n == 4:
        return nums[1], nums[3], single((0, 1)), single((2, 3)), 1, 3
    if n in (6, 9):
        return nums[2], nums[5], full((0, 1, 2)), full((3, 4, 5)), 2, 5
    if n == 5 and additive:
        cur_three = abs(nums[0] + nums[1] - nums[2]) <= t((0, 1, 2))
        prev_three = abs(nums[2] + nums[3] - nums[4]) <= t((2, 3, 4))
        if cur_three and not prev_three:
            return nums[2], nums[4], "ok", single((3, 4)), 2, 4
        if prev_three and not cur_three:
            return nums[1], nums[4], single((0, 1)), "ok", 1, 4
    return None


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^A-Z0-9/]+", " ", text.upper()))


def _parse_rows(text: str):
    out = []
    for line in text.splitlines():
        m = ROW_RE.match(line.strip())
        if m and not m[1].strip().lower().startswith("page"):
            toks = re.findall(NUM, m[2])
            out.append((m[1].strip(), [float(x) for x in toks], [len(x.split(".")[1]) if "." in x else 0 for x in toks]))
    return out


def _classify(text: str, source_file: str, pno: int) -> str:
    norm = _normalise(text)
    kinds = [k for k, p in UNIT_PATTERNS.items() if p.search(norm)]
    if len(kinds) != 1:
        raise ExtractionError(f"{source_file} p{pno}: wheat table with {len(kinds)} recognised unit "
                              f"titles {kinds}; first text: {text[:150]!r}")
    return kinds[0]


def extract_from_texts(pages: list[str], source_file: str) -> pd.DataFrame:
    """Parse wheat tables from page texts: one record per table, season role and district row."""
    recs, unknown = [], []
    seen: set[str] = set()
    seasons_seen: set[tuple[int, int]] = set()
    for pno, text in enumerate(pages, 1):
        if not TITLE_RE.search(text):
            continue
        rows = _parse_rows(text)
        if sum(1 for _, n, _d in rows if len(n) >= 4) < MIN_NUMERIC_ROWS:
            continue                       # cover page or table of contents
        table = _classify(text, source_file, pno)
        if table not in TABLES:
            continue                       # maund/acre yields: redundant with kg/ha
        m = SEASON_RE.search(text)
        if not m:
            raise ExtractionError(f"{source_file} p{pno}: season header such as '2023-24 2022-23' not found")
        cur, prev = season_year(m[1], m[2]), season_year(m[3], m[4])
        seasons_seen.add((cur, prev))
        seen.add(table)
        for raw, nums, decs in rows:
            district_id, status = resolve_district(raw)
            if len(nums) < 4:
                if status in ("ok", "merged", "excluded"):   # a district row we cannot read: never drop silently
                    for role, season in (("current", cur), ("previous", prev)):
                        recs.append(dict(file=source_file, page=pno, table=table, role=role, season=season,
                                         district_raw=raw, district_id=district_id, status=status,
                                         value=np.nan, row_check="unresolved", raw_numbers=str(nums),
                                         decimals=1, repeat_pages=""))
                continue
            if status == "unknown":
                unknown.append(f"p{pno}: {raw!r}")
                continue
            if status == "aggregate" and district_id != PUNJAB_TOTAL:
                continue                   # NORTH/SOUTH PUNJAB subtotals are intentionally ignored
            res = select_totals(nums, TABLES[table], TOL[table], decs)
            if res:
                vals, checks, dec = (res[0], res[1]), (res[2], res[3]), (decs[res[4]], decs[res[5]])
            else:   # printed yields are validation-only, so an unreadable one is a warning, not an error
                vals = (np.nan, np.nan)
                bad = "unresolved" if TABLES[table] else "printed_yield_unresolved"
                checks, dec = (bad, bad), (1, 1)
            for role, season, v, chk, d in (("current", cur, vals[0], checks[0], dec[0]),
                                            ("previous", prev, vals[1], checks[1], dec[1])):
                recs.append(dict(file=source_file, page=pno, table=table, role=role, season=season,
                                 district_raw=raw, district_id=district_id, status=status, value=v,
                                 row_check=chk, raw_numbers=str(nums), decimals=d, repeat_pages=""))
    if unknown:
        raise ExtractionError(f"{source_file}: unknown district names (add to districts.py):\n  "
                              + "\n  ".join(sorted(set(unknown))))
    missing = [t for t in REQUIRED_TABLES if t not in seen]
    if missing:
        raise ExtractionError(f"{source_file}: wheat tables not found: {missing}")
    if len(seasons_seen) != 1:
        raise ExtractionError(f"{source_file}: tables disagree about seasons: {sorted(seasons_seen)}")
    df = pd.DataFrame(recs)
    df["original_value"] = np.nan
    df["override_reason"] = ""
    return df


def extract_report(pdf_path: Path) -> pd.DataFrame:
    import pdfplumber
    with pdfplumber.open(pdf_path) as pdf:
        pages = [(p.extract_text() or "") for p in pdf.pages]
    return extract_from_texts(pages, pdf_path.name)


def collapse_repeats(df: pd.DataFrame) -> pd.DataFrame:
    """Merge a table that a report prints twice on different pages with identical numbers.

    The first copy is kept and `repeat_pages` records every page. Same-page duplicates and copies
    whose numbers differ are left in place so the duplicate check rejects them.
    """
    df = df.copy()
    if "repeat_pages" not in df:
        df["repeat_pages"] = ""
    key = ["file", "table", "role", "district_raw"]
    keep = []
    for _, sub in df.groupby(key, sort=False):
        same_numbers = sub.value.nunique(dropna=False) == 1 and sub.raw_numbers.nunique() == 1
        if len(sub) > 1 and same_numbers and not sub.page.duplicated().any():
            first = sub.page.idxmin()
            df.loc[first, "repeat_pages"] = ";".join(str(int(p)) for p in sorted(sub.page))
            keep.append(first)
        else:
            keep.extend(sub.index)
    return df.loc[sorted(keep)].reset_index(drop=True)


def apply_overrides(long_df: pd.DataFrame, overrides: pd.DataFrame) -> pd.DataFrame:
    """Replace printed values that are confirmed typos. Every override needs a written reason."""
    df = long_df.copy()
    for o in overrides.itertuples():
        if not str(o.reason).strip():
            raise ExtractionError(f"Override for {o.file}/{o.table}/{o.district_raw} has no reason")
        mask = ((df.file == o.file) & (df.table == o.table) & (df.role == o.role)
                & (df.district_raw == o.district_raw))
        if mask.sum() != 1:
            raise ExtractionError(f"Override matches {int(mask.sum())} rows, expected 1: {o}")
        printed = getattr(o, "printed_value", np.nan)
        if pd.notna(printed) and not np.isclose(df.loc[mask, "value"].iloc[0], float(printed)):
            raise ExtractionError(f"Override for {o.file}/{o.table}/{o.district_raw}: the parsed printed value "
                                  f"{df.loc[mask, 'value'].iloc[0]} is not the expected {printed}; "
                                  f"the report layout or the override is wrong")
        df.loc[mask, "original_value"] = df.loc[mask, "value"]
        df.loc[mask, "value"] = float(o.value)
        df.loc[mask, "row_check"] = "override"
        df.loc[mask, "override_reason"] = o.reason
    return df


def overrides_audit(long_df: pd.DataFrame) -> pd.DataFrame:
    """One row per applied override with the printed value, the corrected value and the reason."""
    o = long_df[long_df.row_check == "override"]
    return o[["file", "page", "table", "role", "season", "district_raw", "original_value", "value",
              "override_reason"]].rename(columns={"original_value": "printed_value", "value": "corrected_value",
                                                   "override_reason": "reason"}).reset_index(drop=True)


# --- assembly ------------------------------------------------------------------------------
class AssembleResult(NamedTuple):
    yield_df: pd.DataFrame
    validation: pd.DataFrame
    crosscheck: pd.DataFrame
    coverage: pd.DataFrame


def _check_duplicates(df: pd.DataFrame) -> None:
    key = ["file", "table", "role", "district_raw"]
    dup = df[df.duplicated(key, keep=False)]
    if len(dup):
        raise ExtractionError("Duplicate records (same file, table, role, district row):\n"
                              + dup[key].drop_duplicates().to_string(index=False))
    ok = df[df.status == "ok"]
    dup = ok[ok.duplicated(["file", "table", "role", "district_id"], keep=False)]
    if len(dup):
        raise ExtractionError("Two rows resolve to the same district in one table:\n"
                              + dup[["file", "table", "district_raw", "district_id"]].drop_duplicates().to_string(index=False))
    if (df.groupby(["file", "role"]).season.nunique() > 1).any():
        raise ExtractionError("A file reports more than one season for the same role")
    claims = df.groupby(["season", "role"]).file.unique()
    clash = {k: list(v) for k, v in claims.items() if len(v) > 1}
    if clash:
        raise ExtractionError(f"More than one file claims the same season and role: {clash}")


def assemble(long_df: pd.DataFrame, required_seasons=None, expected_reports=None, expected_plan=None,
             warn_tol: float = 0.005, error_tol: float = 0.05) -> AssembleResult:
    long_df = collapse_repeats(long_df)
    if "decimals" not in long_df:
        long_df = long_df.assign(decimals=1)
    _check_duplicates(long_df)
    v: list[dict] = []

    def add(level, detail, file="", season=np.nan, role="", district=""):
        v.append(dict(level=level, file=file, season=season, role=role, district_raw=district, detail=detail))

    file_cur = long_df[long_df.role == "current"].groupby("file").season.first().to_dict()
    file_prev = long_df[long_df.role == "previous"].groupby("file").season.first().to_dict()
    if expected_reports:
        for f, (ec, ep) in expected_reports.items():
            if f not in file_cur:
                add("warning", f"expected report not parsed: {f}", file=f)
            elif (file_cur[f], file_prev[f]) != (ec, ep):
                add("error", f"report contents differ from config: expected seasons ({ec}, {ep}), "
                             f"parsed ({file_cur[f]}, {file_prev[f]})", file=f)

    for r in long_df[long_df.repeat_pages != ""].drop_duplicates(["file", "table"]).itertuples():
        add("info", f"{r.table} table printed more than once with identical numbers (pages {r.repeat_pages}); "
                    f"first copy used", file=r.file)

    # row-level checks (Punjab total rows are only compared against the district sum below)
    flagged = long_df[~long_df.row_check.isin(["ok", "override"]) & (long_df.district_id != PUNJAB_TOTAL)]
    for r in flagged.itertuples():
        level = "warning" if r.row_check == "printed_yield_unresolved" else "error"
        add(level, f"{r.table}: {r.row_check}; printed numbers {r.raw_numbers}. If this is a confirmed "
                   f"typo add a documented override.", file=r.file, season=r.season, role=r.role,
            district=r.district_raw)

    key = ["file", "role", "season", "district_raw", "district_id", "status"]
    idx = long_df.set_index(key + ["table"])
    wide = idx["value"].unstack("table").reset_index()
    pages = idx["page"].unstack("table")
    decs = idx["decimals"].unstack("table")
    for c in TABLES:
        if c not in wide:
            wide[c] = np.nan
        if c not in pages:
            pages[c] = np.nan
    pages = pages.reset_index()
    wide["dec_area"] = np.nan_to_num(decs["area_kha"].to_numpy(dtype=float), nan=1.0) if "area_kha" in decs else 1.0
    wide["dec_prod"] = np.nan_to_num(decs["production_kt"].to_numpy(dtype=float), nan=1.0) if "production_kt" in decs else 1.0
    wide["source_pages"] = (pages["area_kha"].astype("Int64").astype(str) + ";"
                            + pages["production_kt"].astype("Int64").astype(str) + ";"
                            + pages["yield_kg_ha"].astype("Int64").astype(str))
    ov = (long_df[long_df.row_check == "override"].groupby(["file", "role", "district_raw"]).size()
          .rename("n_overrides").reset_index())
    wide = wide.merge(ov, on=["file", "role", "district_raw"], how="left")
    wide["n_overrides"] = wide["n_overrides"].fillna(0).astype(int)

    is_dist = wide.district_id != PUNJAB_TOTAL

    # Some older reports spell the same district differently in separate tables (for example,
    # "Jehlum" in one table and "Jhelum" in another). `wide` is keyed by the printed spelling,
    # while the final dataset is keyed by the canonical district ID. Validate these split rows
    # together when they are ordinary aliases, otherwise they are falsely reported as missing
    # area/production even though the canonical district has both values.
    district_groups = wide[is_dist].groupby(
        ["file", "role", "season", "district_id"], sort=False, dropna=False
    )
    for (file_name, role, season, district_id), sub in district_groups:
        base = dict(file=file_name, season=season, role=role, district=district_id)
        alias_split = len(sub) > 1 and sub.status.eq("ok").all()

        if alias_split:
            area = sub.area_kha.sum(min_count=1)
            production = sub.production_kt.sum(min_count=1)
            if pd.isna(area) or pd.isna(production):
                add("error", "missing area or production value after district-name harmonisation", **base)
                continue

            printed_yields = sub.yield_kg_ha.dropna().unique()
            if len(printed_yields) == 1:
                printed_yield = float(printed_yields[0])
                calc = production / area * 1000
                dec_area = float(sub.dec_area.min())
                dec_prod = float(sub.dec_prod.min())
                rel = abs(calc - printed_yield) / printed_yield
                tol = (0.5 * 10 ** -dec_area / area + 0.5 * 10 ** -dec_prod / production
                       + 0.5 / printed_yield + 0.002)
                if rel > tol:
                    add("error", f"computed {calc:.0f} vs printed {printed_yield:.0f} kg/ha "
                                 f"({rel:.2%}, tol {tol:.2%}) after district-name harmonisation", **base)
            elif len(printed_yields) > 1:
                add("warning", "multiple printed yield values across spellings of the same district; "
                               "printed-yield cross-check skipped", **base)

            acres = sub.area_kacres.sum(min_count=1)
            if not pd.isna(acres):
                expected_area = acres * ACRE_TO_HA
                rel = abs(expected_area - area) / area
                tol = 0.5 / acres + 0.5 * 10 ** -float(sub.dec_area.min()) / area + 0.002
                if rel > tol:
                    add("error", f"area in hectares {area:.2f} disagrees with acres table "
                                 f"({acres:.0f}k acres = {expected_area:.2f}k ha) after district-name harmonisation",
                        **base)
            continue

        # Ordinary rows and genuinely merged sub-districts retain the original row-level checks.
        for r in sub.itertuples():
            row_base = dict(file=r.file, season=r.season, role=r.role, district=r.district_raw)
            if pd.isna(r.area_kha) or pd.isna(r.production_kt):
                add("error", "missing area or production value", **row_base)
                continue
            if pd.isna(r.yield_kg_ha):
                add("warning", "printed yield not available; yield not validated", **row_base)
            else:
                calc = r.production_kt / r.area_kha * 1000
                rel = abs(calc - r.yield_kg_ha) / r.yield_kg_ha
                tol = (0.5 * 10 ** -r.dec_area / r.area_kha + 0.5 * 10 ** -r.dec_prod / r.production_kt
                       + 0.5 / r.yield_kg_ha + 0.002)       # rounding of the printed inputs and output
                if rel > tol:
                    add("error", f"computed {calc:.0f} vs printed {r.yield_kg_ha:.0f} kg/ha ({rel:.2%}, tol {tol:.2%})", **row_base)
            if not pd.isna(r.area_kacres):
                exp = r.area_kacres * ACRE_TO_HA
                rel = abs(exp - r.area_kha) / r.area_kha
                tol = 0.5 / r.area_kacres + 0.5 * 10 ** -r.dec_area / r.area_kha + 0.002
                if rel > tol:
                    add("error", f"area in hectares {r.area_kha:.2f} disagrees with acres table "
                                 f"({r.area_kacres:.0f}k acres = {exp:.2f}k ha)", **row_base)
    for t in wide[~is_dist].itertuples():
        sub = wide[is_dist & (wide.file == t.file) & (wide.role == t.role)]
        for col in ("area_kha", "production_kt"):
            s, rep = sub[col].sum(), getattr(t, col)
            rel = abs(s - rep) / rep
            if rel > 0.01:
                add("warning", f"{col}: sum of districts {s:.1f} vs printed Punjab total {rep:.1f} ({rel:.2%})",
                    file=t.file, season=t.season, role=t.role, district="PUNJAB TOTAL")

    # harmonise districts
    keep = wide[is_dist & (wide.district_id != EXCLUDED)]
    g = keep.groupby(["file", "role", "season", "district_id"], as_index=False)
    grp = g.agg(area_kha=("area_kha", lambda s: s.sum(min_count=1)),
                production_kt=("production_kt", lambda s: s.sum(min_count=1)),
                n_source_rows=("district_raw", "count"), n_overrides=("n_overrides", "sum"),
                source_pages=("source_pages", lambda s: " | ".join(sorted(set(str(x) for x in s if pd.notna(x))))))
    grp["area_ha"] = grp.area_kha * 1000
    grp["production_t"] = grp.production_kt * 1000
    grp["yield_t_ha"] = grp.production_t / grp.area_ha
    grp["report_season"] = grp.file.map(file_cur)
    grp["prio"] = grp.role.map({"current": 0, "previous": 1})

    # preference: current-season report; previous-season record only if no current report exists
    best = grp.groupby("season").prio.min()
    is_sel = grp.prio == grp.season.map(best)
    sel, oth = grp[is_sel].copy(), grp[~is_sel].copy()

    cross = sel.merge(oth, on=["season", "district_id"], suffixes=("_sel", "_oth"))
    metrics = ["area_ha", "production_t", "yield_t_ha"]
    for m in metrics:
        cross[f"rel_{m}"] = (cross[f"{m}_oth"] - cross[f"{m}_sel"]).abs() / cross[f"{m}_sel"]
    cross["max_rel_diff"] = cross[[f"rel_{m}" for m in metrics]].max(axis=1)
    cross["level"] = np.where(cross.max_rel_diff > error_tol, "error",
                              np.where(cross.max_rel_diff > warn_tol, "warning", "ok"))
    for c in cross[cross.level != "ok"].itertuples():
        add(c.level, f"overlapping season differs by {c.max_rel_diff:.2%}: selected {c.file_sel} ({c.role_sel}) "
                     f"vs {c.file_oth} ({c.role_oth})", file=c.file_sel, season=c.season, district=c.district_id)
    sel = sel.merge(cross.groupby(["season", "district_id"]).max_rel_diff.max().rename("crosscheck_max_rel_diff")
                    .reset_index(), on=["season", "district_id"], how="left")
    nsrc = grp.groupby(["season", "district_id"]).file.nunique().rename("n_sources").reset_index()
    sel = sel.merge(nsrc, on=["season", "district_id"], how="left")

    cov_rows = []
    for season, s in sel.groupby("season"):
        have = set(s.district_id)
        miss = sorted(set(CANONICAL) - have)
        others = oth[oth.season == season]
        if miss:
            alt = sorted(set(others[others.district_id.isin(miss)].file))
            add("error", f"missing districts after harmonisation: {miss}"
                         + (f"; present in {alt} but not substituted" if alt else ""),
                file=s.file.iloc[0], season=season, role=s.role.iloc[0])
        extra = sorted(have - set(CANONICAL))
        if extra:
            add("error", f"unexpected districts: {extra}", season=season)
        if len(others):
            gone = sorted(have - set(others.district_id))
            if gone:
                add("warning", f"overlapping season: districts absent from the other source: {gone}",
                    file=s.file.iloc[0], season=season)
        plan_ok = ""
        if expected_plan and season in expected_plan:
            er, role = expected_plan[season]
            plan_ok = (s.report_season.iloc[0] == er) and (s.role.iloc[0] == role)
            if not plan_ok:
                add("warning", f"selection differs from plan: expected {season_label(er)} report ({role}), "
                               f"selected {season_label(s.report_season.iloc[0])} report ({s.role.iloc[0]})",
                    file=s.file.iloc[0], season=season, role=s.role.iloc[0])
        cov_rows.append(dict(season=season, season_label=season_label(season), selected_file=s.file.iloc[0],
                             report_season=season_label(s.report_season.iloc[0]), selected_role=s.role.iloc[0],
                             n_districts=len(have), n_missing=len(miss),
                             other_sources="; ".join(sorted(set(others.file + " (" + others.role + ")"))),
                             matches_plan=plan_ok))
    for s in (required_seasons or []):
        if s not in set(sel.season):
            add("error", f"no source for harvest year {s} ({season_label(s)})", season=s)

    out = sel.assign(season_label=sel.season.map(season_label), source_file=sel.file,
                     source_report_season=sel.report_season.map(season_label), source_role=sel.role)
    out = out[YIELD_COLUMNS].sort_values(["season", "district_id"]).reset_index(drop=True)
    crosscheck = cross[["season", "district_id", "file_sel", "role_sel", "file_oth", "role_oth",
                        "yield_t_ha_sel", "yield_t_ha_oth", "rel_area_ha", "rel_production_t",
                        "rel_yield_t_ha", "max_rel_diff", "level"]]
    validation = pd.DataFrame(v, columns=["level", "file", "season", "role", "district_raw", "detail"])
    return AssembleResult(out, validation, crosscheck, pd.DataFrame(cov_rows))


# --- command line --------------------------------------------------------------------------
def load_config(path: str = "configs/config.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def config_inputs(cfg: dict):
    reports = cfg["yield_reports"] + cfg.get("optional_yield_reports", [])
    expected_reports = {r["file"]: (label_to_year(r["report_season"]), label_to_year(r["report_season"]) - 1)
                        for r in reports}
    plan = {int(k): (label_to_year(v["report"]), v["role"]) for k, v in cfg["expected_plan"].items()}
    return expected_reports, plan


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build data/processed/yield.csv from CRS PDFs")
    ap.add_argument("--config", default="configs/config.yaml")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(a.config)
    P = cfg["paths"]
    expected_reports, plan = config_inputs(cfg)
    planned = {r["file"] for r in cfg["yield_reports"]}

    pdfs = sorted(Path(P["yield_pdf_dir"]).glob("*.pdf"))
    # a missing optional report is not worth a warning; a missing planned one is
    expected_reports = {f: v for f, v in expected_reports.items() if f in planned or f in {p.name for p in pdfs}}
    if not pdfs:
        log.error("No PDFs in %s. See data/raw/yield_pdfs/README.md", P["yield_pdf_dir"])
        return 2
    for p in pdfs:
        if p.name not in expected_reports:
            log.warning("%s is not listed in the config; it will still be parsed", p.name)
    frames = []
    for p in pdfs:
        log.info("Parsing %s", p.name)
        frames.append(extract_report(p))
    long_df = collapse_repeats(pd.concat(frames, ignore_index=True))
    ov_path = Path(P["yield_overrides_csv"])
    if ov_path.exists():
        ov = pd.read_csv(ov_path)
        if len(ov):
            log.info("Applying %d documented override(s)", len(ov))
            long_df = apply_overrides(long_df, ov)
    audit = overrides_audit(long_df)
    res = assemble(long_df, required_seasons=cfg["seasons_harvest_year"], expected_reports=expected_reports,
                   expected_plan=plan, warn_tol=cfg["yield_checks"]["crosscheck_warn_rel_diff"],
                   error_tol=cfg["yield_checks"]["crosscheck_error_rel_diff"])
    for path, df in ((P["yield_csv"], res.yield_df), (P["yield_validation_csv"], res.validation),
                     (P["yield_crosscheck_csv"], res.crosscheck), (P["yield_coverage_csv"], res.coverage),
                     (P.get("yield_overrides_applied_csv", "reports/metrics/yield_overrides_applied.csv"), audit)):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    n_err = int((res.validation.level == "error").sum())
    n_warn = int((res.validation.level == "warning").sum())
    log.info("Seasons: %s | rows: %d | errors: %d | warnings: %d",
             sorted(res.yield_df.season.unique().tolist()), len(res.yield_df), n_err, n_warn)
    if n_err:
        log.error("Validation errors found; see %s", P["yield_validation_csv"])
    return 1 if n_err else 0


if __name__ == "__main__":
    sys.exit(main())
