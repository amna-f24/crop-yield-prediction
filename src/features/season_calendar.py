"""Season calendar: dekad steps, prediction stages and satellite-coverage status.

A season for harvest year Y runs 1 November (Y-1) to 30 April (Y) in 18 dekads
(1-10, 11-20, 21-end of each month). Nothing here fills or invents observations: it only says
which dekads cannot have been observed given when Level-2A coverage begins.
"""
from __future__ import annotations

import calendar
from datetime import date

STAGE_STEPS = {"early": 9, "mid": 12, "late": 15, "full": 18}
IMAGE_PERIODS = {            # (start month, start-year offset, end month, end-year offset) relative to Y
    "nov_dec": ((11, -1), (12, -1)),
    "jan": ((1, 0), (1, 0)),
    "feb": ((2, 0), (2, 0)),
    "mar": ((3, 0), (3, 0)),
}


def dekads(harvest_year: int) -> list[dict]:
    out, step = [], 0
    for month, yr in [(11, harvest_year - 1), (12, harvest_year - 1), (1, harvest_year),
                      (2, harvest_year), (3, harvest_year), (4, harvest_year)]:
        last = calendar.monthrange(yr, month)[1]
        for a, b in ((1, 10), (11, 20), (21, last)):
            step += 1
            out.append(dict(step=step, start=date(yr, month, a), end=date(yr, month, b)))
    return out


def stage_cutoff(harvest_year: int, stage: str) -> date:
    return dekads(harvest_year)[STAGE_STEPS[stage] - 1]["end"]


def coverage_status(harvest_year: int, first_valid: date | None) -> dict[int, str]:
    """Per step: 'unobservable' (dekad ends before coverage), 'partial' or 'observable'.

    first_valid is the first date with usable Level-2A data (measured per district in Phase 3;
    the config holds only a conservative assumption until then). None means no restriction.
    """
    status = {}
    for d in dekads(harvest_year):
        if first_valid is None or d["start"] >= first_valid:
            status[d["step"]] = "observable"
        elif d["end"] < first_valid:
            status[d["step"]] = "unobservable"
        else:
            status[d["step"]] = "partial"
    return status


def image_period_fraction(harvest_year: int, first_valid: date | None) -> dict[str, float]:
    """Share of each image-composite period that falls on or after first_valid (an upper bound
    on observable days: clouds reduce it further)."""
    out = {}
    for name, ((m1, o1), (m2, o2)) in IMAGE_PERIODS.items():
        start = date(harvest_year + o1, m1, 1)
        end = date(harvest_year + o2, m2, calendar.monthrange(harvest_year + o2, m2)[1])
        total = (end - start).days + 1
        if first_valid is None or first_valid <= start:
            out[name] = 1.0
        elif first_valid > end:
            out[name] = 0.0
        else:
            out[name] = ((end - first_valid).days + 1) / total
    return out
