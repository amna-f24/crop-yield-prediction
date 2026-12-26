# Yield PDFs (not committed)

Put CRS "Final Rabi Estimates" PDFs here, named exactly as in `configs/config.yaml`.
Index of reports: https://agripunjab.gov.pk/crs-services (the site has had certificate problems; the older
mirror agripunjab.punjab.gov.pk also hosts the files).

| File | Seasons it holds | Status |
|---|---|---|
| Final Rabi Estimates 2019-20.pdf | 2018-19, 2019-20 | planned; URL not found, layout unverified |
| Final Rabi Estimates 2021-22.pdf | 2020-21, 2021-22 | planned; opened and read |
| Final Rabi Estimates 2023-24.pdf | 2022-23, 2023-24 | planned; opened and read |
| Final Rabi Estimates 2024-25.pdf | 2023-24, 2024-25 | planned; URL not found, layout unverified |
| Final Rabi Estimates 2020-21.pdf | 2019-20, 2020-21 | optional; opened and read (wheat tables printed twice) |
| 2018-19, 2022-23 reports | adjacent pairs | optional; used with current-season preference |

Steps: `python -m src.data.download_yield`, `python -m src.data.yield_extract`, `pytest -q`.
If a report fails to parse, send the error: the parser stops rather than guessing. Typos are fixed only in
`data/raw/yield_overrides.csv` (columns file, table, role, district_raw, value, reason).
