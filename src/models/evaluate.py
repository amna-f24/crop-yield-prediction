"""Phase 7: score the test year once; leave-one-year-out is a separate experiment.

python -m src.models.evaluate [--stage full] [--loyo]
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import torch

from src.data.splits import chronological_split, loyo_folds
from src.data.yield_extract import load_config
from src.features.build_features import load_tables, tabular
from src.models.networks import YieldNet
from src.models.train import DEEP, district_means, fit_net, make_sklearn, model_inputs, predict_net, rmse

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def metrics(actual, pred, base):
    err = pred - actual
    r2 = lambda a, p: float(1 - ((a - p) ** 2).sum() / ((a - a.mean()) ** 2).sum())
    return dict(mae=float(np.abs(err).mean()), rmse=rmse(pred, actual), r2=r2(actual, pred),
                r2_deviation=r2(actual - base, pred - base))


def run(cfg, stage="full", loyo=False, drop_2019=False, out_dir="reports"):
    tag = stage + ("_no2019" if drop_2019 else "")
    models = Path(out_dir) / "models" / tag
    metrics_dir = Path(out_dir) / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    out_csv = metrics_dir / f"test_metrics_{tag}.csv"
    if out_csv.exists():
        raise SystemExit(f"{out_csv} exists: the test year was already evaluated for this setting")
    info = json.loads((models / "selection.json").read_text())
    df, series = load_tables(cfg)
    split = cfg["evaluation"]["split"]
    idx = chronological_split(df, info["train_years"], split["validation"], split["test"])
    tr, te = idx["train"], idx["test"]
    y = df.yield_t_ha.to_numpy("float32")
    base = district_means(df, tr)
    X = tabular(df, series, cfg["stages"][stage]["steps"], sorted(df.district_id.unique()))
    preds = {"district_mean": base}
    for name in info["chosen"]:
        if name in DEEP:
            ck = torch.load(models / f"{name}.pt", map_location="cpu", weights_only=True)
            net = YieldNet(*DEEP[name])
            net.load_state_dict(ck["state"])
            data = model_inputs(cfg, name, df, series, tr, stage)
            preds[name] = predict_net(net, data, np.arange(len(df)), ck["mu"], ck["sd"], "cpu")
        else:
            preds[name] = joblib.load(models / f"{name}.joblib").predict(X)
    table = pd.DataFrame([dict(model=n, selected_on_validation=n == info["selected"],
                               **metrics(y[te], p[te], base[te])) for n, p in preds.items()])
    table.to_csv(out_csv, index=False)
    print(table.to_string(index=False))
    pred = preds[info["selected"]]
    detail = df.loc[te, ["district_id", "season"]].assign(model=info["selected"], predicted=pred[te], actual=y[te])
    detail.to_csv(metrics_dir / f"test_predictions_{tag}.csv", index=False)
    detail.assign(abs_error=(detail.predicted - detail.actual).abs()).sort_values("abs_error", ascending=False) \
        .to_csv(metrics_dir / f"error_by_district_{tag}.csv", index=False)
    plt.figure(figsize=(5, 5))
    plt.scatter(y[te], pred[te])
    lim = [min(y[te].min(), pred[te].min()), max(y[te].max(), pred[te].max())]
    plt.plot(lim, lim, "k--")
    plt.xlabel("Actual (t/ha)")
    plt.ylabel("Predicted (t/ha)")
    plt.title(f"Test year, {info['selected']}, {stage}")
    plt.tight_layout()
    plt.savefig(metrics_dir / f"test_scatter_{tag}.png", dpi=150)
    plt.close()
    if loyo:
        leave_one_year_out(cfg, df, series, X, y, info, stage).to_csv(metrics_dir / f"loyo_{tag}.csv", index=False)
    return table


def leave_one_year_out(cfg, df, series, X, y, info, stage):
    rows = []
    for years, held in loyo_folds(df.season):
        tr = df.index[df.season.isin(years)].to_numpy()
        te = df.index[df.season == held].to_numpy()
        base = district_means(df, tr)
        preds = {"district_mean": base[te]}
        for name, p in info["chosen"].items():
            if name in DEEP:
                data = model_inputs(cfg, name, df, series, tr, stage)
                net, mu, sd, _, dev = fit_net(name, data, y, tr, None, p["epochs"], p["lr"])
                preds[name] = predict_net(net, data, te, mu, sd, dev)
            else:
                preds[name] = make_sklearn(name, p).fit(X[tr], y[tr]).predict(X[te])
        rows += [dict(held_out=held, model=n, **metrics(y[te], v, base[te])) for n, v in preds.items()]
    return pd.DataFrame(rows)


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("--stage", default="full", choices=["early", "mid", "late", "full"])
    a.add_argument("--loyo", action="store_true")
    a.add_argument("--drop-2019", action="store_true")
    a = a.parse_args(argv)
    run(load_config("configs/config.yaml"), a.stage, a.loyo, a.drop_2019)


if __name__ == "__main__":
    main()
