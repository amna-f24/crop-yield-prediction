"""Phases 5-6: fit every model on training years, choose settings on the validation year. Never reads test labels.

python -m src.models.train [--stage full] [--drop-2019] [--skip-cnn]
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data.splits import chronological_split
from src.data.yield_extract import load_config
from src.features.build_features import images, load_tables, sequences, tabular
from src.models.networks import YieldNet

DEEP = {"cnn_only": (True, False), "lstm_only": (False, True), "cnn_lstm": (True, True)}
SK_GRID = {
    "ridge": [dict(alpha=a) for a in (0.1, 1.0, 10.0, 100.0)],
    "random_forest": [dict(n_estimators=300, min_samples_leaf=m) for m in (1, 3, 8)],
}


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def district_means(df, train_idx):
    means = df.loc[train_idx].groupby("district_id").yield_t_ha.mean()
    out = df.district_id.map(means)
    if out.isna().any():
        raise ValueError("a district has no training year")
    return out.to_numpy()


def make_sklearn(name, params):
    est = Ridge(**params) if name == "ridge" else RandomForestRegressor(random_state=42, n_jobs=-1, **params)
    return make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler(), est)


def predict_net(net, data, idx, mu, sd, device):
    net.eval()
    with torch.no_grad():
        out = [net(**{k: torch.from_numpy(v[b]).to(device) for k, v in data.items()}).cpu().numpy()
               for b in np.array_split(idx, max(1, len(idx) // 8))]
    return np.concatenate(out) * sd + mu


def fit_net(name, data, y, train_idx, val_idx, epochs, lr, seed=42, patience=15):
    """val_idx=None trains for exactly `epochs` (used by leave-one-year-out)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mu, sd = y[train_idx].mean(), y[train_idx].std() or 1.0
    net = YieldNet(*DEEP[name]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    best, state, best_epoch, wait = np.inf, None, epochs, 0
    for epoch in range(1, epochs + 1):
        net.train()
        order = rng.permutation(train_idx)
        for b in np.array_split(order, max(1, len(order) // 8)):
            out = net(**{k: torch.from_numpy(v[b]).to(device) for k, v in data.items()})
            target = torch.tensor((y[b] - mu) / sd, dtype=torch.float32, device=device)
            opt.zero_grad()
            torch.nn.functional.mse_loss(out, target).backward()
            opt.step()
        if val_idx is not None:
            score = rmse(predict_net(net, data, val_idx, mu, sd, device), y[val_idx])
            if score < best:
                best, best_epoch, wait = score, epoch, 0
                state = {k: v.cpu().clone() for k, v in net.state_dict().items()}
            else:
                wait += 1
                if wait >= patience:
                    break
    if state:
        net.load_state_dict(state)
    return net, mu, sd, best_epoch, device


def model_inputs(cfg, name, df, series, train_idx, stage):
    steps = cfg["stages"][stage]["steps"]
    cnn, lstm = DEEP[name]
    data = {}
    if lstm:
        data["seq"] = sequences(series, train_idx, steps)
    if cnn:
        data["img"], data["present"] = images(cfg, df, stage)
    return data


def run(cfg, stage="full", drop_2019=False, skip_cnn=False, epochs=100, out_dir="reports"):
    df, series = load_tables(cfg)
    split = cfg["evaluation"]["split"]
    train_years = [s for s in split["train"] if not (drop_2019 and s == 2019)]
    idx = chronological_split(df, train_years, split["validation"], split["test"])
    tr, va = idx["train"], idx["validation"]
    y = df.yield_t_ha.to_numpy("float32")
    tag = stage + ("_no2019" if drop_2019 else "")
    out = Path(out_dir) / "models" / tag
    out.mkdir(parents=True, exist_ok=True)
    base = district_means(df, tr)
    X = tabular(df, series, cfg["stages"][stage]["steps"], sorted(df.district_id.unique()))
    preds, chosen = {"district_mean": base}, {}
    for name, grid in SK_GRID.items():
        fits = [(p, make_sklearn(name, p).fit(X[tr], y[tr])) for p in grid]
        params, model = min(fits, key=lambda f: rmse(f[1].predict(X[va]), y[va]))
        joblib.dump(model, out / f"{name}.joblib")
        preds[name], chosen[name] = model.predict(X), params
    for name, (cnn, _) in DEEP.items():
        if cnn and skip_cnn:
            continue
        data = model_inputs(cfg, name, df, series, tr, stage)
        fits = [(lr, fit_net(name, data, y, tr, va, epochs, lr)) for lr in (1e-3, 3e-4)]
        lr, (net, mu, sd, ep, device) = min(
            fits, key=lambda f: rmse(predict_net(f[1][0], data, va, f[1][1], f[1][2], f[1][4]), y[va]))
        torch.save({"state": net.state_dict(), "mu": float(mu), "sd": float(sd)}, out / f"{name}.pt")
        preds[name] = predict_net(net, data, np.arange(len(df)), mu, sd, device)
        chosen[name] = dict(lr=lr, epochs=ep)
    scores = {n: rmse(p[va], y[va]) for n, p in preds.items()}
    # Only non-test rows are written here, so test predictions cannot be inspected before evaluation.
    seen = np.concatenate([tr, va])
    table = pd.concat([df.loc[seen, ["district_id", "season"]].assign(model=n, predicted=p[seen], actual=y[seen])
                       for n, p in preds.items()])
    table.to_csv(out / "predictions_train_val.csv", index=False)
    info = dict(stage=stage, train_years=train_years, chosen=chosen, val_rmse=scores,
                selected=min(scores, key=scores.get))
    (out / "selection.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))
    return info



def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("--stage", default="full", choices=["early", "mid", "late", "full"])
    a.add_argument("--drop-2019", action="store_true")
    a.add_argument("--skip-cnn", action="store_true")
    a = a.parse_args(argv)
    run(load_config("configs/config.yaml"), a.stage, a.drop_2019, a.skip_cnn)


if __name__ == "__main__":
    main()
