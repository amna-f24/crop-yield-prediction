"""Phase 4: aligned, stage-limited inputs. Nothing after the stage cutoff is read."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.missing_data import observed_stats, scale_with_mask

SERIES = ["ndvi", "evi", "ndwi", "rain_mm", "tmax_c", "tmin_c", "solar_mj_m2", "rh_pct"]
IMAGE_PERIODS = {"early": 2, "mid": 3, "late": 4, "full": 4}  # Nov-Dec, Jan, Feb, Mar
KEY = ["district_id", "season"]


def load_tables(cfg):
    """Return (samples, series[N, 18, 8]) in the same order. Stops on any missing label or step."""
    y = pd.read_csv(cfg["paths"]["yield_csv"])[KEY + ["yield_t_ha"]]
    ts = pd.read_csv(cfg["paths"]["timeseries_csv"]).sort_values(KEY + ["step"])
    keys = ts[KEY].drop_duplicates()
    df = keys.merge(y, on=KEY, how="left", validate="1:1").reset_index(drop=True)
    if df.yield_t_ha.isna().any() or len(ts) != 18 * len(df):
        raise ValueError("every district-season needs a yield label and exactly 18 dekads")
    return df, ts[SERIES].to_numpy("float32").reshape(len(df), 18, len(SERIES))


def sequences(series, train_idx, steps):
    """Scaled values plus observation mask, [N, steps, 16]; scaler from training rows only."""
    s = series[:, :steps]
    mean, std = observed_stats(s[train_idx])
    x, mask = scale_with_mask(s, np.nan_to_num(mean), np.nan_to_num(std, nan=1.0))
    return np.concatenate([x, mask], axis=-1).astype("float32")


def tabular(df, series, steps, districts):
    """Monthly (3-dekad) means of observed values, observed share, and district indicators."""
    cols = []
    for start in range(0, steps, 3):
        block = series[:, start:start + 3]
        n = (~np.isnan(block)).sum(axis=1)
        cols.append(np.where(n > 0, np.nansum(block, axis=1) / np.maximum(n, 1), np.nan))
    cols.append((~np.isnan(series[:, :steps, :1])).mean(axis=1))
    cols.append((df.district_id.to_numpy()[:, None] == np.array(districts)[None, :]).astype(float))
    return np.concatenate(cols, axis=1)


def images(cfg, df, stage):
    """Patches as [N, K, 16, 64, 64]: 12 index channels + 4 mask channels; later periods are zeroed."""
    keep = IMAGE_PERIODS[stage]
    out = []
    for r in df.itertuples():
        f = Path(cfg["paths"]["patch_arrays_dir"]) / f"{r.district_id}_{r.season}.npz"
        if not f.exists():
            raise FileNotFoundError(f"{f} is missing; run gee_export arrays first")
        with np.load(f) as z:
            x, mask = z["x"].astype("float32"), z["mask"].astype("float32")
        x[:, keep * 3:] = np.nan
        mask[:, keep:] = 0
        out.append((x, mask))
    k = max(x.shape[0] for x, _ in out)
    full = np.zeros((len(out), k, 16) + out[0][0].shape[-2:], "float32")
    present = np.zeros((len(out), k), "float32")
    for i, (x, m) in enumerate(out):
        full[i, :len(x), :12] = np.clip(np.nan_to_num(x), -1.5, 1.5)
        full[i, :len(x), 12:] = m
        present[i, :len(x)] = 1
    return full, present
