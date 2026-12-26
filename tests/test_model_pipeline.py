"""Phases 4-7 on small SYNTHETIC data. These check the code, not model quality."""
import numpy as np
import pandas as pd
import pytest

from src.features.build_features import SERIES, images, sequences, tabular
from src.models import evaluate, train


def synthetic(tmp_path):
    rng = np.random.default_rng(0)
    districts, years = ["a", "b", "c"], list(range(2019, 2026))
    keys = [(d, y) for d in districts for y in years]
    pd.DataFrame([dict(district_id=d, season=y, yield_t_ha=3 + rng.random()) for d, y in keys]) \
        .to_csv(tmp_path / "yield.csv", index=False)
    pd.DataFrame([dict(district_id=d, season=y, step=s, **{c: rng.random() for c in SERIES})
                  for d, y in keys for s in range(1, 19)]).to_csv(tmp_path / "ts.csv", index=False)
    for d, y in keys:
        np.savez(tmp_path / f"{d}_{y}.npz", x=rng.random((2, 12, 16, 16)), mask=np.ones((2, 4, 16, 16), bool))
    return {"paths": {"yield_csv": tmp_path / "yield.csv", "timeseries_csv": tmp_path / "ts.csv",
                      "patch_arrays_dir": tmp_path},
            "stages": {"early": {"steps": 9}, "full": {"steps": 18}},
            "evaluation": {"split": {"train": years[:5], "validation": [2024], "test": [2025]}}}


def test_future_data_never_changes_stage_features(tmp_path):
    cfg = synthetic(tmp_path)
    df, series = train.load_tables(cfg)
    changed = series.copy()
    changed[:, 9:] = 999
    tr = np.arange(10)
    assert np.array_equal(sequences(series, tr, 9), sequences(changed, tr, 9))
    assert np.array_equal(tabular(df, series, 9, ["a", "b", "c"]), tabular(df, changed, 9, ["a", "b", "c"]))
    img, _ = images(cfg, df, "early")
    assert img[:, :, 6:12].sum() == 0 and img[:, :, 14:].sum() == 0


def test_train_then_evaluate_once(tmp_path):
    cfg = synthetic(tmp_path)
    out = tmp_path / "reports"
    info = train.run(cfg, epochs=2, out_dir=out)
    assert set(info["val_rmse"]) == {"district_mean", "ridge", "random_forest", "cnn_only", "lstm_only", "cnn_lstm"}
    seen = pd.read_csv(out / "models" / "full" / "predictions_train_val.csv")
    assert 2025 not in set(seen.season)
    assert len(evaluate.run(cfg, loyo=True, out_dir=out)) == 6
    with pytest.raises(SystemExit):
        evaluate.run(cfg, out_dir=out)
