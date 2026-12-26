"""Chronological split and leave-one-year-out folds, with leakage guards (harvest years)."""
from __future__ import annotations

import pandas as pd


class LeakageError(ValueError):
    pass


def chronological_split(df: pd.DataFrame, train, validation, test, year_col: str = "season"):
    """Return {'train','validation','test'} index arrays. Years must be disjoint and ordered."""
    tr, va, te = sorted(train), sorted(validation), sorted(test)
    if not (tr and va and te):
        raise LeakageError("train, validation and test must each contain at least one year")
    if set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te):
        raise LeakageError("train, validation and test years overlap")
    if not (max(tr) < min(va) and max(va) < min(te)):
        raise LeakageError("split is not chronological (train < validation < test)")
    present = set(df[year_col])
    missing = (set(tr) | set(va) | set(te)) - present
    if missing:
        raise LeakageError(f"configured years missing from the data: {sorted(missing)}")
    return {name: df.index[df[year_col].isin(years)].to_numpy()
            for name, years in (("train", tr), ("validation", va), ("test", te))}


def loyo_folds(years):
    """Leave-one-year-out folds: list of (train_years, held_out_year). Extra experiment only."""
    ys = sorted(set(years))
    return [([y for y in ys if y != held], held) for held in ys]


def assert_disjoint(df: pd.DataFrame, a_idx, b_idx, year_col: str = "season", unit_cols=("district_id", "season")):
    """Raise if two index sets share a season or a district-season."""
    a, b = df.loc[a_idx], df.loc[b_idx]
    if set(a[year_col]) & set(b[year_col]):
        raise LeakageError("splits share a season")
    if set(map(tuple, a[list(unit_cols)].values)) & set(map(tuple, b[list(unit_cols)].values)):
        raise LeakageError("splits share a district-season")
