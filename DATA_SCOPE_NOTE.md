# Current data scope (limited run)

The currently available and parsed Punjab wheat yield sources cover harvest years **2020-2024**:

- 2020: Final Rabi Estimates 2020-21 (current season)
- 2021-2022: Final Rabi Estimates 2021-22 (previous/current seasons)
- 2023-2024: Final Rabi Estimates 2023-24 (previous/current seasons)

The 2018-19 and 2024-25 reports are not currently available in the project data folder, so harvest years 2019 and 2025 are excluded from this run rather than filled with invented values. This is a scope adjustment, not proof that those years do not exist.

Expected yield table size: **180 rows** (36 harmonised districts x 5 harvest years), provided every district is present in each selected report.

Chronological modelling split in `configs/config.yaml`:
- Train: 2020-2022
- Validation: 2023
- Test: 2024

This is a small, limited-year experiment. Report the year coverage and the limitation clearly; do not describe it as a complete 2019-2025 dataset. The 2024-25 report is also unavailable for a cross-check of 2024.

When the missing reports are obtained and their layouts are validated, restore the intended years and update the split before training final models.
