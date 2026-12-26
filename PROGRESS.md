# Progress log

## Phase 1: Foundation (done, approved)
Scope, framework (PyTorch), folder plan, data format, README, requirements.txt.

## Phase 2: Yield data (corrections applied, awaiting approval)
Changes after review:
1. Seven harvest years: current season preferred, previous season fills years without a current report,
   overlaps cross-checked, source file, role and pages kept for every row. Previously only current seasons were exported.
2. Schema: `source_pages` documented and implemented; `source_role` and `source_report_season` added; a test checks README against the code.
3. Sentinel-2 limits documented; calendar and mask helpers never invent data; the December 2018 start is flagged as an assumption.
4. Evaluation protocol written into README and config; split and leakage guards in `src/data/splits.py`.
5. Report layouts verified by reading the 2023-24 and 2021-22 reports; the parser was made to handle both and printed typos are flagged.
Tests: 24 passing at that point (real rows from two reports, synthetic fixtures for selection logic).
Not done: extraction on the full PDFs (sandbox cannot reach the CRS site); 2019-20, 2024-25 layouts unverified.

### Fix after the first real run (2020-21 report)
The extractor stopped with a duplicate-record error because the 2020-21 report prints each wheat table twice
(identical numbers). Identical repeats on different pages are now merged and logged as `info`; differing copies
still fail. The same report prints production in whole thousands, which exposed a fixed sum tolerance; the
tolerance now follows the printed rounding, and Punjab total rows no longer raise errors. 3 new tests use real rows.

### Final Phase 2 corrections
- `data/raw/yield_overrides.csv` now holds the three documented 2021-22 hectare corrections (Attock, Sargodha,
  R.Y. Khan), each with the expected printed value and a reason; applied overrides are written to
  `reports/metrics/yield_overrides_applied.csv`.
- One provisional Sentinel-2 coverage date (2018-12-01), labelled as an unverified assumption in config, README and
  tests; a test fails if another date appears. Phase 3 measures the real first acquisition per district.
- Status unchanged: the full PDFs have not been processed, so seven years of real yield data are not yet validated.

### v5 audit (Phase 2 final candidate)
- Static check clean (pyflakes); 32 tests pass, including a round trip through real PDF files generated from the report rows.
- Fixed: `.gitignore` excluded all of `data/raw/`, which would have hidden the overrides file; missing optional reports no longer
  raise warnings; a decimals fallback so a missing value cannot silently disable a tolerance check.
- README now lists what is left and what must be checked in each later phase.
- Still not done: the full PDFs have not been processed; seven years of real yield data are not validated.

## Phase 3: boundaries, weather, Sentinel-2 (code written; awaiting a run with real data)
Verified in documentation first: Open-Meteo archive API (parameters, daily list, units, ERA5 versus ERA5-Land variables), Cloud Score+
and WorldCover dataset IDs, bands and thresholds, and the HDX boundary file name and vintage.
Written: `boundaries.py`, `patches.py`, `weather.py`, `gee_export.py` (with `smoke`), `build_timeseries.py`; config sections;
README Phase 3 section with run order, design decisions and limitations; 35 new tests (67 in total, all passing).
Self-review fixes before delivery: empty dekads and scenes without a Cloud Score+ band can no longer crash the Earth Engine
code; the smoke test no longer counts a placeholder as a scene; the README test count and run-order commands are checked by tests.
Not done: any real run. No boundary file, Earth Engine export, weather download or time series exists; `gee_export.py` has never run
against live Earth Engine; the Open-Meteo `models=era5` value and the real boundary columns are unconfirmed.
Phase 2 yield data are also still unprocessed (needs the PDFs). No model work has started.

## Phases 4-8 (code written; not run on real data)
Stage-limited features, baselines, CNN / LSTM / CNN-LSTM, one-time test evaluation, leave-one-year-out, Streamlit app.
Tested on synthetic data only. Still open: real data (Phases 2-3 run order), real results, wheat-share analysis, report, slides.
