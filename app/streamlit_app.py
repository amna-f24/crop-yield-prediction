"""Phase 8: shows only predictions that the training and evaluation runs actually wrote.

streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

st.set_page_config(page_title="Punjab wheat yield")
st.title("Punjab wheat yield estimates")
DEMO = "--demo" in sys.argv
ROOT = Path("demo") if DEMO else Path(".")
if DEMO:
    st.error("DEMO MODE: synthetic data. These numbers are NOT real yields or model results.")
stage = st.selectbox("Stage", ["early", "mid", "late", "full"], index=3)
files = [ROOT / f"reports/models/{stage}/predictions_train_val.csv",
         ROOT / f"reports/metrics/test_predictions_{stage}.csv"]
found = [pd.read_csv(f) for f in files if f.exists()]
if not found:
    st.warning("No results for this stage yet. Run src.models.train first.")
    st.stop()
data = pd.concat(found)
district = st.selectbox("District", sorted(data.district_id.unique()))
rows = data[data.district_id == district]
season = st.selectbox("Harvest year", sorted(rows.season.unique(), reverse=True))
rows = rows[rows.season == season]
st.caption("Training and validation years are in-sample or used for model selection; only the test year is unseen.")
st.table(rows.set_index("model")[["predicted", "actual"]])
geo = Path("data/processed/districts.geojson")
if geo.exists() and not DEMO:
    fmap = folium.Map(location=[30.9, 72.3], zoom_start=6)
    folium.GeoJson(geo.read_text(), style_function=lambda f: {
        "fillOpacity": 0.6 if f["properties"].get("district_id") == district else 0.05}).add_to(fmap)
    st_folium(fmap, height=450, returned_objects=[])
