"""Season calendar, missing-observation handling and split guards."""
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.splits import LeakageError, assert_disjoint, chronological_split, loyo_folds
from src.data.yield_extract import load_config
from src.features.missing_data import observation_mask, observed_stats, scale_with_mask
from src.features.season_calendar import (STAGE_STEPS, coverage_status, dekads, image_period_fraction,
                                          stage_cutoff)

CFG = load_config(str(Path(__file__).resolve().parents[1] / "configs/config.yaml"))


def test_calendar_has_18_dekads_and_stage_cutoffs():
    for y in range(2019, 2026):
        d = dekads(y)
        assert len(d) == 18 and d[0]["start"] == date(y - 1, 11, 1) and d[-1]["end"] == date(y, 4, 30)
        assert all(a["end"] < b["start"] for a, b in zip(d, d[1:]))
    assert stage_cutoff(2019, "early") == date(2019, 1, 31)
    assert stage_cutoff(2020, "mid") == date(2020, 2, 29)       # leap year
    assert stage_cutoff(2021, "late") == date(2021, 3, 31)
    assert stage_cutoff(2021, "full") == date(2021, 4, 30)
    assert STAGE_STEPS == {k: v["steps"] for k, v in CFG["stages"].items()}


ASSUMED = date.fromisoformat(CFG["sentinel2"]["assumed_global_l2a_start"])   # provisional, not verified


def test_2018_19_early_season_is_marked_unobservable_not_filled():
    s = coverage_status(2019, ASSUMED)                          # assumed 1 Dec 2018: November unobservable
    assert [s[i] for i in (1, 2, 3)] == ["unobservable"] * 3
    assert all(s[i] == "observable" for i in range(4, 19))
    assert set(coverage_status(2020, ASSUMED).values()) == {"observable"}
    assert set(coverage_status(2019, None).values()) == {"observable"}
    frac = image_period_fraction(2019, ASSUMED)
    assert frac["nov_dec"] == pytest.approx(31 / 61) and frac["jan"] == frac["feb"] == frac["mar"] == 1.0
    assert image_period_fraction(2020, ASSUMED)["nov_dec"] == 1.0


def test_partial_dekad_logic_with_a_hypothetical_measured_date():
    later = ASSUMED + timedelta(days=12)      # stand-in for a Phase 3 measured date; exercises 'partial' only
    s = coverage_status(2019, later)
    assert [s[i] for i in (1, 2, 3, 4)] == ["unobservable"] * 4 and s[5] == "partial"
    assert all(s[i] == "observable" for i in range(6, 19))


def test_the_coverage_date_is_one_labelled_assumption_everywhere():
    stale = ["2018-12-" + "13", "13 Dec" + "ember"]
    root = Path(__file__).resolve().parents[1]
    files = [root / "README.md", root / "PROGRESS.md", root / "configs/config.yaml",
             *(root / "src").rglob("*.py"), *(root / "tests").glob("*.py")]
    for f in files:
        text = f.read_text()
        assert not any(x in text for x in stale), f"{f.name} still mentions an inconsistent coverage date"
    readme = (root / "README.md").read_text()
    assert CFG["sentinel2"]["assumed_global_l2a_start"] == "2018-12-01"
    assert "2018-12-01" in readme and "assumption" in readme.lower()
    assert "not a verified" in readme.lower() and "first valid acquisition" in readme.lower()


def test_missing_values_stay_missing_and_are_masked():
    x = np.full((4, 18, 3), np.nan)
    rng = np.random.default_rng(0)
    x[:, 5:, :] = rng.normal(0.5, 0.1, size=(4, 13, 3))          # first 5 dekads never observed
    mean, std = observed_stats(x)
    assert np.allclose(mean, np.nanmean(x.reshape(-1, 3), axis=0))     # NaNs ignored, not zero-filled
    scaled, mask = scale_with_mask(x, mean, std)
    assert (mask[:, :5] == 0).all() and (mask[:, 5:] == 1).all()
    assert (scaled[:, :5] == 0).all()                                   # no interpolation or back-fill
    assert np.allclose(scaled[:, 5:], (x[:, 5:] - mean) / std)          # observed values only rescaled
    assert int((mask == 0).sum()) == int(np.isnan(x).sum())
    later = x.copy()
    later[:, 12:, :] += 5.0                                             # change the future
    s2, _ = scale_with_mask(later, mean, std)
    assert np.array_equal(s2[:, :12], scaled[:, :12])                   # earlier steps unaffected
    assert observation_mask(np.array([1.0, np.nan])).tolist() == [1.0, 0.0]


def _frame():
    return pd.DataFrame({"district_id": ["a", "b"] * 7, "season": sorted([2019, 2020, 2021, 2022, 2023, 2024, 2025] * 2)})


def test_chronological_split_matches_config_and_guards_leakage():
    df = _frame()
    ev = CFG["evaluation"]["split"]
    sp = chronological_split(df, ev["train"], ev["validation"], ev["test"])
    assert set(df.loc[sp["train"], "season"]) == {2019, 2020, 2021, 2022, 2023}
    assert set(df.loc[sp["validation"], "season"]) == {2024} and set(df.loc[sp["test"], "season"]) == {2025}
    assert_disjoint(df, sp["train"], sp["validation"])
    assert_disjoint(df, sp["validation"], sp["test"])
    with pytest.raises(LeakageError, match="overlap"):
        chronological_split(df, [2019, 2020], [2020], [2025])
    with pytest.raises(LeakageError, match="chronological"):
        chronological_split(df, [2019, 2025], [2024], [2023])
    with pytest.raises(LeakageError, match="missing"):
        chronological_split(df, [2019], [2024], [2030])
    with pytest.raises(LeakageError, match="share"):
        assert_disjoint(df, sp["train"], sp["train"])


def test_leave_one_year_out_folds():
    folds = loyo_folds(range(2019, 2026))
    assert len(folds) == 7
    for train, held in folds:
        assert held not in train and len(train) == 6
    assert CFG["evaluation"]["leave_one_year_out"]["enabled"] is True
