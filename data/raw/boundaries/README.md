# Boundary file (not committed)

Planned source: HDX "Pakistan - Subnational Administrative Boundaries" (dataset id cod-ab-pak), file
`pak_adm_wfp_20220909_SHP.zip` (WFP SDI / OCHA, September 2022, licence CC BY-IGO). Download it from
https://data.humdata.org/dataset/cod-ab-pak, unzip it into this folder, then run

    python -m src.data.boundaries --inspect

Pick the layer that holds the DISTRICT polygons (not provinces, divisions or tehsils) and put its layer name,
the district-name column and the province-name column into `configs/config.yaml` under `boundaries:`. I have not
seen the file, so its layer and column names are unknown. The September 2022 vintage may not contain the newest
districts; the harmonisation merges them into their parents when present and stops with a clear message if a name
is not recognised.
