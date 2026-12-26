"""Earth Engine module: only the pure helpers can be tested here. The Earth Engine calls themselves are checked by
`python -m src.data.gee_export smoke`, which must be run by the user."""
from datetime import date

import numpy as np

import src.data.gee_export as G


def test_module_imports_without_earthengine_installed():
    src = open(G.__file__).read()
    assert "\nimport ee" not in src and "\nfrom ee" not in src        # imported lazily inside functions only


def test_period_dates_cover_nov_to_mar_including_leap_february():
    p = G.period_dates(2020)
    assert p["nov_dec"] == (date(2019, 11, 1), date(2019, 12, 31))
    assert p["jan"] == (date(2020, 1, 1), date(2020, 1, 31))
    assert p["feb"] == (date(2020, 2, 1), date(2020, 2, 29)) and G.period_dates(2019)["feb"][1] == date(2019, 2, 28)
    assert p["mar"] == (date(2020, 3, 1), date(2020, 3, 31))
    assert G.exclusive_end(date(2020, 2, 29)) == "2020-03-01"


def test_structured_array_and_nodata_handling():
    names = [f"{k}_{p}" for p in ("nov_dec", "jan", "feb", "mar") for k in G.INDEX_BANDS]
    arr = np.zeros((4, 4), dtype=[(n, "f4") for n in names])
    for i, n in enumerate(names):
        arr[n] = i * 0.01
    arr["ndvi_jan"][0, 0] = G.NODATA                                   # one masked pixel in the January composite
    x = G.structured_to_array(arr)
    assert x.shape == (12, 4, 4) and x.dtype == np.float32
    X, mask = G.build_npz_arrays([x, x])
    assert X.shape == (2, 12, 4, 4) and mask.shape == (2, 4, 4, 4)
    assert np.isnan(X[0, 3, 0, 0]) and not mask[0, 1, 0, 0] and mask[0, 0].all() and mask[0, 2].all()
    assert np.isfinite(X[:, [0, 1, 2]]).all()                          # nothing else was altered


def test_index_band_names_match_the_documented_schema():
    assert G.INDEX_BANDS == ["ndvi", "evi", "ndwi"] and G.NODATA < -1000


def test_every_python_m_command_in_the_readme_exists():
    import importlib
    import re
    from pathlib import Path
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    cmds = set(re.findall(r"python -m (src\.[\w.]+)(?: (\S+))?", readme))
    assert len(cmds) >= 8
    for mod, arg in cmds:
        m = importlib.import_module(mod)
        assert hasattr(m, "main"), mod
    sub = {a for mod, a in cmds if mod == "src.data.gee_export" and a and not a.startswith("-")}
    assert sub == {"smoke", "patches", "first-acquisition", "s2-dekads", "arrays"}
