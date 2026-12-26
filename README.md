# Crop Yield Prediction Using Multimodal Deep Learning

**Version: Phases 4-8 code (v1).** `pytest -q` should report 69 passed. Phase 2 was approved.

Wheat yield (t/ha) for 36 districts of Punjab, Pakistan, from Sentinel-2 imagery (CNN) and
dekadal weather and vegetation series (LSTM). ANN/DL course project, NUTECH Islamabad.
Team: Eshal Azhar (F24607111), Amna Abubakar (F24607063), Pakeeza Tayyab (F24607083).

**Status:** code for Phases 1-8 is written and tested on synthetic data. **No real data has been processed and no
real model has been trained**, so there are no results to report yet.

## Scope
Crop: wheat (Rabi). Units: 36 harmonised districts. Harvest years 2019 to 2025 (2019 = season 2018-19),
so at most 7 x 36 = 252 samples. Framework: PyTorch.

## Verification log (what was actually read)
| Item | Status |
|---|---|
| CRS Final Rabi Estimates 2023-24 | Opened; all wheat tables read (current 2023-24, previous 2022-23) |
| CRS Final Rabi Estimates 2021-22 | Opened; all wheat tables read (current 2021-22, previous 2020-21); older layout and printed typos found (below) |
| CRS Final Rabi Estimates 2020-21 (optional report) | Opened; wheat tables read (current 2020-21, previous 2019-20). Each wheat table is printed twice with identical numbers (pages 1-5 and 6-10); production is in whole thousands |
| 2019-20, 2018-19, 2022-23, 2024-25 Rabi reports | Listed on the CRS "Crop Estimates" index; PDF URLs not found, not opened, layouts unverified |
| Sentinel-2 L2A in Earth Engine | Catalog confirms the collection starts 2017-03-28 and warns that 2017-2018 L2 coverage is not global. A December 2018 start of global coverage is **not** stated in the catalog; the 2018-12-01 date in the config is an unverified assumption, replaced in Phase 3 by measured first acquisitions |

Reports are published every year, so seasons can also be taken from annual reports (see selection rules).
Risk for the test year: if the 2024-25 Rabi PDF cannot be obtained, 2025 has no yield label. Fallbacks to
check, in order: the CRS file "Historical Data Wheat (Districtwise) 2022-25" (area table seen, other tables
not) and the federal "Crops Area & Production (District Wise) 2024-25" (secondary source; needs its own parser).

### Layout differences found
| | 2023-24 report | 2021-22 report |
|---|---|---|
| Unit title | before the table, e.g. `(Area in '000 hect)` | after the table, e.g. `(AREA IN '000' HECTARES)` |
| Punjab total | `PUNJAB` | `THE PUNJAB` |
| Spellings | Muree, Muzzafargargh | Jehlum, R.Y. Khan |
| New districts | Murree, Talagang, Wazirabad, Kot Addu, Islamabad | none (Islamabad only) |
The 2020-21 report uses `AREA IN (000) ACRES`-style titles and repeats every wheat table.
Blank cells vanish in extracted text, so a district with one land type has 4 numbers per row, not 6.
Printed typos found in the 2021-22 report (previous season 2020-21, area in hectares) are corrected only through
`data/raw/yield_overrides.csv`, each with a written reason and the expected printed value (the run fails if the report
prints something else). Applied overrides are listed in `reports/metrics/yield_overrides_applied.csv`.
| District | Printed | Corrected | Support |
|---|---|---|---|
| Attock | 23.15 | 203.15 | 3.24 + 199.91; acres table 502; production 359 gives 1767 kg/ha |
| Sargodha | 59.89 | 207.60 | acres table 513; production 616.63 gives 2970 kg/ha |
| R.Y. Khan | 296.93 | 296.63 | acres table 733; production 1037.05 gives 3496 kg/ha |
The 2020-21 report prints the corrected figures as its own current-season values. No other correction exists.
Taunsa appears as a new district in 2024-25 documents and is merged into D.G. Khan.

## District harmonisation
Murree into Rawalpindi, Talagang into Chakwal, Wazirabad into Gujranwala, Kot Addu into Muzaffargarh,
Taunsa into D.G. Khan; Islamabad excluded. Merged yield = total production / total area.

## Yield extraction and source selection
Run: `python -m src.data.download_yield`, then `python -m src.data.yield_extract`, then `pytest -q`.

Each report holds a current and a previous season. For every harvest year:
1. If any report has it as its **current** season, that report is the source (all districts from the same source).
2. Otherwise the **previous**-season column of a later report fills the year.
3. A season with no source is an error. A district missing from the chosen source is an error and is not filled from another report.
4. Seasons present in two reports are cross-checked (area, production, yield). Relative differences above 0.5% are warnings, above 5% errors.
5. Two files claiming the same season and role, duplicate rows, and two spellings of one district all stop the run.
6. A table printed twice on different pages with identical numbers (as in the 2020-21 report) is merged and reported at level `info`; the first copy is used. Copies that differ, or duplicates on the same page, still stop the run.
7. Sum checks (irrigated + unirrigated = total) allow for the printed rounding: 1.5 units of the coarsest decimal place in each group, so whole-number rows tolerate 1.5 and two-decimal rows 0.015. Punjab total rows are compared with the district sum only (warning).

Intended coverage with the four planned reports (checked against `expected_plan` in the config):
2019 from 2019-20 (previous); 2020 from 2019-20 (current); 2021 from 2021-22 (previous); 2022 from 2021-22
(current); 2023 from 2023-24 (previous); 2024 from 2023-24 (current), cross-checked with 2024-25 (previous);
2025 from 2024-25 (current). If extra annual reports are present, the current-season preference changes
the selection and the run reports each difference from the plan.

Outputs: `data/processed/yield.csv`, `reports/metrics/yield_validation.csv`, `yield_crosscheck.csv`, `yield_coverage.csv`.
Checks per district row: yield recomputed from production and area against the printed Kg/Hect, hectares against the
acres table, internal sums, and the Punjab total.

## Data format
Join keys: `district_id` (lowercase slug) and `season` (harvest year).

`data/processed/yield.csv`, one row per district and harvest year:
`district_id`, `season`, `season_label`, `area_ha`, `production_t`, `yield_t_ha`, `n_source_rows`,
`n_overrides`, `source_file`, `source_report_season`, `source_role`, `source_pages`, `n_sources`,
`crosscheck_max_rel_diff`.
`source_role` is `current` or `previous`. `source_pages` is `area page;production page;yield page` (PDF pages,
joined with ` | ` if merged districts differ). `n_sources` counts reports containing that season.
`crosscheck_max_rel_diff` is empty when only one report has the season.

`data/processed/timeseries.csv` (18 rows per district-season, built by `src.data.build_timeseries`):
`district_id`, `season`, `step`, `start_date`, `end_date`, `ndvi`, `evi`, `ndwi`, `valid_obs`, `valid_frac`,
`s2_status`, `veg_missing_reason`, `rain_mm`, `tmax_c`, `tmin_c`, `solar_mj_m2`, `rh_pct`.
Steps are dekads from 1 November to 30 April. `ndvi`, `evi`, `ndwi` are cropland-masked district means of the dekad median
of cloud-masked per-image indices; `valid_obs` is the mean number of valid observations per cropland pixel and `valid_frac`
the share of cropland pixels with a valid value. `s2_status` is `observable`, `partial` or `unobservable` (from the district's
first acquisition date). `veg_missing_reason` is empty, `unobservable`, `no_valid_pixels` or `low_valid_fraction`; in those
cases the vegetation columns are left empty and **never filled**. `rain_mm` and `solar_mj_m2` are dekad sums, the rest are
dekad means, all averaged over up to 5 points per district. Weather must be complete or the build stops.

`data/processed/patches/{district_id}_{season}.npz` (later phase): `x` float32 (K, 12, 64, 64) with K <= 16 patches,
channels NDVI, EVI, NDWI for Nov-Dec, Jan, Feb, Mar; `mask` valid-pixel mask (K, 4, 64, 64); NDWI = (B8 - B11) / (B8 + B11).

## Sentinel-2 limitations and missing observations
- Earth Engine's L2A collection starts 2017-03-28, but 2017-2018 coverage is not global (both stated in the catalog).
  The first season, 2018-19, starts on 1 November 2018 and so has incomplete early-season imagery.
- **The coverage start used here is an assumption, not a verified date.** The catalog does not say when global L2A
  coverage begins. `configs/config.yaml` holds a provisional placeholder, 2018-12-01 (`assumed_global_l2a_start`), used
  everywhere in code, tests and this document. **Phase 3 will measure the first valid acquisition per district** and
  replace it; nothing downstream should treat 2018-12-01 as fact.
- Dekads that end before coverage are `unobservable`; a dekad containing the first acquisition is `partial`
  (`src/features/season_calendar.py`). Under the assumed 2018-12-01, 2018-19 steps 1-3 (November) are unobservable
  and the Nov-Dec image composite covers at most 31 of its 61 days (about 51%); clouds reduce this further.
- Weather (ERA5) exists for the whole season; only the vegetation channels are missing.
- Missing values stay missing. Models get the values plus an observation mask; missing entries are 0 after scaling and
  the mask is 0 (`src/features/missing_data.py`). There is no interpolation, back-fill from later dates, or extrapolation
  before the first acquisition. Scaler statistics use observed training entries only.
- Early-stage 2019 samples therefore carry less information. Sensitivity check: repeat the main split without 2019.

## Cropland patches and the lack of wheat labels
- Source: ESA WorldCover class 40 (Cropland), one static map applied to all seasons, so land-use change is ignored.
- Candidates: 64 x 64 pixel windows (20 m, about 1.28 km) inside the district polygon with at least 80% cropland.
  If fewer than 16 qualify the threshold relaxes to 60%; with fewer than 8 the district is reported, not silently accepted.
- Selection: a seeded random sample of 16 windows per district. Locations are fixed and reused for every season.
  Selection uses only the static mask and district geometry, never yields or imagery, so it cannot leak labels.
  Locations are saved in `data/processed/patch_locations.csv`.
- Consequence of no wheat map: "cropland" also contains sugarcane, fodder, oilseeds, orchards and fallow. Patch and
  district-average features mix wheat with other crops, so the signal is diluted, most in districts with low wheat share.
  The label is wheat yield, so all patches of a district share one weak label.
- Not done by default: a phenology-based wheat filter. It would use same-season imagery and could leak across stage cutoffs.
  Wheat share (from CRS area) is used only to stratify error analysis, not as a model input.

## Evaluation protocol
- Chronological split by harvest year: train 2019-2023, validation 2024, test 2025. The test year is evaluated once,
  after model selection on 2024.
- Additional experiment: leave-one-year-out cross-validation. It predicts earlier years from later ones, so it is
  reported separately and never used to pick the final model.
- Models: district mean (baseline), Ridge, Random Forest, CNN only, LSTM only, CNN-LSTM.
- Metrics: MAE, RMSE, R2, plus R2 on deviations from each district's training mean (a high plain R2 can come from
  knowing the district alone). Early-season stages: early (to 31 Jan), mid (to end Feb), late (to 31 Mar), with the
  full season as a reference.
- Leakage rules (enforced in `src/data/splits.py` and listed in the config): scalers, imputers, feature selection and
  hyperparameters use training years only; the district-mean baseline uses training-year means only; stage features use data
  up to the stage cutoff only; patch locations are chosen without labels; all patches of a district-season stay in one split.
- Caveat: yields trend over time and weather is shared across districts within a year, so a single test year gives a noisy estimate.

## Phase 3: boundaries, weather, Sentinel-2
Objective: turn the 36 districts into the three aligned inputs of the model (cropland patches, dekadal vegetation series,
dekadal weather) without inventing data. Each step writes a file and a report you can inspect.

### Run order (on a machine with internet and an Earth Engine project)
| Step | Command | Writes |
|---|---|---|
| 0 | `python -m src.data.yield_extract` (Phase 2) | `data/processed/yield.csv` |
| 1 | download `pak_adm_wfp_20220909_SHP.zip` from HDX (dataset cod-ab-pak), unzip into `data/raw/boundaries/` | |
| 2 | `python -m src.data.boundaries --inspect`, then fill `boundaries.layer`, `name_column`, `province_column` in the config | |
| 3 | `python -m src.data.boundaries --build` | `data/processed/districts.geojson`, `reports/metrics/district_areas.csv` |
| 4 | `python -m src.data.gee_export smoke --project ID` (stop here if any line says FAIL) | |
| 5 | `python -m src.data.gee_export patches --project ID` | `data/processed/patch_locations.csv`, `reports/metrics/patch_selection_report.csv` |
| 6 | `python -m src.data.gee_export first-acquisition --project ID` | `data/processed/s2_first_acquisition.csv` |
| 7 | `python -m src.data.gee_export s2-dekads --project ID` (resumable) | `data/processed/s2_dekad_stats.csv` |
| 8 | `python -m src.data.weather --smoke`, then `--build` | `data/processed/weather_dekad.csv` |
| 9 | `python -m src.data.build_timeseries` | `data/processed/timeseries.csv`, `reports/metrics/data_audit.csv` |
| 10 | `python -m src.data.gee_export arrays --project ID` (long job; run on Colab or overnight) | `data/processed/patches/*.npz` |
Send back: the output of steps 2, 4 and 8 (smoke), `patch_selection_report.csv`, `s2_first_acquisition.csv`, and `data_audit.csv`.

### What was verified in documentation before writing the code
| Fact | Source |
|---|---|
| Open-Meteo archive endpoint, comma-separated locations, `timezone` required with daily variables, daily list (temperature max and min, precipitation sum, shortwave radiation sum in MJ/m2), hourly relative humidity, no daily humidity | Open-Meteo Historical Weather API page |
| ERA5-Land has no precipitation or solar radiation; ERA5 (0.25 degrees) has all variables | same page, so `weather.model` is `era5` for every variable |
| Cloud Score+ `GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED`: bands `cs`, `cs_cdf`, 0 to 1, linked to Sentinel-2 by `system:index`; thresholds 0.50 to 0.65 generally work; backfill of the archive was still in progress | Earth Engine catalog |
| `ESA/WorldCover/v200` (2021) and `v100` (2020): band `Map`, class 40 = Cropland, CC-BY-4.0, global accuracy about 76% | Earth Engine catalog and ESA |
| HDX COD-AB Pakistan: `pak_adm_wfp_20220909_SHP.zip`, WFP SDI / OCHA, September 2022, licence CC BY-IGO | HDX dataset page |

### Design decisions and why
- **Boundaries** are harmonised with the same alias table as the yields, so new districts merge into their parents. The September 2022
  file may or may not contain Murree, Talagang, Wazirabad, Kot Addu or Taunsa; either way the dissolve gives 36 districts or the run stops.
  Unknown names, a wrong total area (loose bounds 190,000 to 215,000 km2), overlaps and missing districts all stop the run.
- **Patches**: candidate 1.28 km windows are computed on a UTM 43N grid and kept only when at least 99% inside the district; the cropland
  fraction comes from WorldCover v200. Selection (16 per district, seeded, 80% then 60% thresholds) is pure Python and uses no labels or imagery.
  Large districts (Bahawalpur has about 15,000 candidate windows) may need smaller chunks if the candidate step times out. Pixel arrays are later downloaded in each patch's own UTM zone at exactly 64 x 64 x 20 m.
- **Vegetation**: per-image NDVI, EVI and NDWI after the Cloud Score+ mask (provisional threshold 0.60 on `cs_cdf`), dekad median,
  then a cropland-masked mean over the district at 100 m scale. Formulas: NDVI = (B8 - B4)/(B8 + B4); EVI = 2.5 (B8 - B4)/(B8 + 6 B4 - 7.5 B2 + 1);
  NDWI = (B8 - B11)/(B8 + B11); reflectance divided by 10,000.
- **Weather**: up to 5 well-spread patch centres per district (farthest-point sampling), one request per district and season, raw JSON cached,
  humidity averaged from 24 hourly values per day (an incomplete day is missing), units checked on every response, nothing converted silently.
- **First acquisition**: `first-acquisition` records the first L2A scene touching each district from 1 November 2018. This is an upper bound on
  coverage, not proof of valid pixels; `valid_frac` and `valid_obs` in the dekad table show real usable coverage. When the measured file exists the
  provisional 2018-12-01 assumption is no longer used, and the audit counts any vegetation value that contradicts the date.

### Phase 3 limitations to keep in mind
- The 100 m district statistics trade accuracy for cost; the 20 m patches are the high-resolution path.
- Cloud Score+ backfill status was "in progress" in the catalog. Scenes without a Cloud Score+ band are **excluded**, never used unmasked; the smoke test reports how many such scenes exist, and `valid_frac` shows the effect (check 2018-19).
- A dekad or period with no scenes at all stays empty (a masked placeholder keeps the code from failing; it adds no data).
- ERA5 at 25 km is coarser than the district scale; neighbouring points often share one grid cell.
- ERA5 is a reanalysis, not station data. Weather and imagery are public datasets: keep the attributions (Open-Meteo / Copernicus Climate Change
  Service, ESA WorldCover, Cloud Score+ CC-BY-4.0, Contains modified Copernicus Sentinel data) in the report.
- Free-tier limits of Open-Meteo and the Earth Engine quota were not verified here; the code sleeps between requests and resumes after a stop.

## Setup
Python 3.11 or 3.12. Windows (PowerShell):
```
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
Colab: set a GPU runtime, then `!pip install -r requirements.txt`; keep data on Google Drive.

Earth Engine: create a Google Cloud project, enable the Earth Engine API, register it for noncommercial use
(https://developers.google.com/earth-engine/guides/access), then
```python
import ee
ee.Authenticate()
ee.Initialize(project="YOUR_PROJECT_ID")
```
Do not commit credentials.

## Layout
```
configs/config.yaml
src/data/{districts,yield_extract,download_yield,splits}.py                       Phase 2
src/data/{boundaries,patches,weather,gee_export,build_timeseries}.py              Phase 3
src/features/{season_calendar,missing_data}.py
tests/                      (69 tests, including a real-PDF round trip)
data/raw/yield_pdfs/        put the CRS PDFs here (not committed); data/raw/yield_overrides.csv is committed
data/raw/boundaries/        put the unzipped boundary file here (not committed)
reports/metrics/            validation, cross-check, coverage, patch, area and data-audit reports
```

## What is done and what is not
Done and tested on fixtures (rows copied from the 2023-24, 2021-22 and 2020-21 CRS reports, generated PDFs, synthetic
polygons, synthetic Open-Meteo-shaped responses and synthetic tables): yield parsing, selection, overrides, district
harmonisation, season calendar, missing-data helpers, split guards, boundary harmonisation, patch and weather-point
selection, weather parsing and dekad aggregation, time-series assembly and audit, and the file formats between them.

**Not done, and not claimed:**
- The full CRS PDFs have not been run through the extractor; seven years of real yield data are not validated. The 2019-20
  and 2024-25 reports have not been opened.
- The real boundary file has not been seen, so its layer and column names are unknown (`--inspect` finds them).
- `gee_export.py` has **never been run against live Earth Engine**. Its calls follow the documented API but any of them
  may need a fix; `gee_export smoke` exists to find out on one district before any long job.
- The Open-Meteo `models` parameter value (`era5`) was not visible in the documentation page I could read; `weather --smoke` checks it.
- No real weather, imagery, patches or time series exist. No model has been trained.

## What is left to do (checklist for the next phases)
### Close Phase 2 (needs a machine that can reach the CRS site)
- [ ] Download the four planned PDFs (2019-20, 2021-22, 2023-24, 2024-25) with the exact file names in the config; add optional annual reports if available.
- [ ] Run `python -m src.data.yield_extract`; check 252 rows, no errors, every year from the intended source, 2024 cross-checked against 2024-25.
- [ ] Open the 2019-20 and 2024-25 layouts; fix the parser from real output; new typos only through documented overrides.
- [ ] If the 2024-25 Rabi report cannot be obtained, decide the 2025 fallback before any modelling (the test year depends on it).

### Close Phase 3 (needs internet and an Earth Engine project)
- [ ] Run the table above in order; fix whatever `--inspect`, `smoke` and the two `--smoke` runs reveal (column names, Earth Engine API details, the Open-Meteo `models` value).
- [ ] Check `district_areas.csv` against known district sizes, and that merged districts (Murree, Talagang, Wazirabad, Kot Addu, Taunsa) are inside their parents.
- [ ] Check `patch_selection_report.csv`: any district with status `short` or `insufficient`; decide what to do (lower thresholds are a methodological change).
- [ ] Check `s2_first_acquisition.csv` and `data_audit.csv`: `n_contradicting_first_acquisition` must be 0; look at `veg_observed_share` per season, especially 2018-19.
- [ ] Tune the cloud threshold and `min_valid_cropland_fraction` only by looking at the audit, never at yields or model scores.
- [ ] Compare one district-season of the dekad statistics with the patch arrays as a consistency check; run the `arrays` export.
- [ ] Confirm `timeseries.csv` has 4,536 rows (36 x 7 x 18), weather complete, and every district-season has a yield row.

### Phase 4: preprocessing and features
- [ ] Stage-limited features (early, mid, late), tabular features for Ridge and Random Forest; scalers and any feature selection fit on training years only.
- [ ] Unit tests proving no leakage: future dekads never change earlier stage features.

### Phase 5: baselines
- [ ] District-mean baseline (training years only), Ridge, Random Forest; MAE, RMSE, R2 and R2 on deviations from the district mean.

### Phase 6: deep models
- [ ] CNN only, LSTM only, CNN-LSTM; fixed seeds; hyperparameter search on validation (2024) only; Colab GPU run; saved weights and scalers; compare with and without 2019.
- [ ] Check overfitting honestly: about 180 training samples, 16 patches sharing one label.

### Phase 7: evaluation
- [ ] Evaluate 2025 once; leave-one-year-out as a separate experiment; early-season experiment; error analysis by district and wheat share; figures.
- [ ] State clearly if the deep model does not beat the baselines. Report real numbers only.

### Phase 8: app and documentation
- [ ] Streamlit and Folium app limited to supported districts, seasons and stages; no fake predictions; a clear message for unsupported regions.
- [ ] Final README, report, diagrams and presentation; data source citations.

### Open risks to keep checking
- Very small sample (at most 252) and one test year.
- The cropland mask is not wheat-specific, so features are diluted by other crops.
- Official estimates carry their own error; later revisions may differ from the "Final" figures used here.
- Yields trend over time, which a district-mean baseline does not capture.
- Unverified until run: the 2019-20 and 2024-25 report layouts, the 2025 label source, all Earth Engine calls, the Open-Meteo `models` value, the boundary file layout.

## Phases 4-8: how to run (after timeseries.csv, yield.csv and patches exist)
1. `python -m src.models.train` (add `--skip-cnn` if patches are not exported; repeat with `--stage early|mid|late`, `--drop-2019`)
2. `python -m src.models.evaluate --loyo` (once per setting; it refuses to overwrite test results)
3. `streamlit run app/streamlit_app.py`

The code for checklist Phases 4-8 is in `src/features/build_features.py`, `src/models/` and `app/`; running it is still open.
Choices to state in the report: tabular models get district indicators, deep models do not; deep hyperparameter search is
only two learning rates with early stopping on 2024; images have no April period, so late and full use the same patches.
Not written: error analysis by wheat share, diagrams, final report and slides.

## Quick start (demo, no data or accounts needed)
```
pip install -r requirements.txt
pytest -q
python scripts/run_demo.py
streamlit run app/streamlit_app.py -- --demo
```
The demo uses synthetic data in `demo/`. Its numbers are not results. See `CHANGELOG.md` for the history of changes.
