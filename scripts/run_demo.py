"""Run the whole model pipeline on SYNTHETIC data, inside demo/ only. The numbers mean nothing about real yields.

python scripts/run_demo.py ; streamlit run app/streamlit_app.py -- --demo
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.districts import CANONICAL  # noqa: E402
from src.data.yield_extract import load_config  # noqa: E402
from src.features.build_features import SERIES  # noqa: E402
from src.models import evaluate, train  # noqa: E402

demo = Path("demo")
shutil.rmtree(demo, ignore_errors=True)
(demo / "patches").mkdir(parents=True)
rng = np.random.default_rng(42)
keys = [(d, y) for d in CANONICAL for y in range(2019, 2026)]
pd.DataFrame([dict(district_id=d, season=y, yield_t_ha=round(float(rng.normal(3, 0.3)), 3)) for d, y in keys]) \
    .to_csv(demo / "yield.csv", index=False)
pd.DataFrame([dict(district_id=d, season=y, step=s, **{c: rng.random() for c in SERIES})
              for d, y in keys for s in range(1, 19)]).to_csv(demo / "timeseries.csv", index=False)
for d, y in keys:
    np.savez_compressed(demo / "patches" / f"{d}_{y}.npz", x=rng.random((2, 12, 16, 16)),
                        mask=np.ones((2, 4, 16, 16), bool))
cfg = load_config("configs/config.yaml")
cfg["paths"].update(yield_csv=demo / "yield.csv", timeseries_csv=demo / "timeseries.csv",
                    patch_arrays_dir=demo / "patches")
print("SYNTHETIC DEMO DATA - not real results")
train.run(cfg, epochs=5, out_dir=demo / "reports")
evaluate.run(cfg, out_dir=demo / "reports")
