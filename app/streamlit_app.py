"""Crop Yield Explorer — Streamlit dashboard for the real weather-only baseline.
Run: python -m streamlit run app/streamlit_app.py
"""
from pathlib import Path
import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Punjab Crop Yield | Insight", page_icon="🌾", layout="wide", initial_sidebar_state="expanded")
ROOT = Path(__file__).resolve().parents[1]
TRAIN_VAL = ROOT / "reports/models/full/predictions_train_val.csv"
TEST = ROOT / "reports/metrics/test_predictions_full.csv"
METRICS = ROOT / "reports/metrics/weather_only_metrics.csv"
LSTM_TEST = ROOT / "reports/models/weather_lstm/test_predictions.csv"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {background:linear-gradient(135deg,#f4f8f3 0%,#f7f8fb 55%,#eef4f0 100%);}
.block-container {padding-top:4rem; padding-bottom:2.5rem; max-width:1400px;}
[data-testid="stSidebar"] {background:#142c25;}
[data-testid="stSidebar"] * {color:#f2f7f2 !important;}
.hero {background:linear-gradient(115deg,#173b2e,#28634a 65%,#6b9c63);padding:28px 32px;border-radius:22px;color:white;margin-bottom:22px;box-shadow:0 12px 32px rgba(23,59,46,.16);}
.hero h1 {font-family:Manrope,sans-serif;font-size:2.15rem;line-height:1.15;margin:0 0 8px;color:white;}
.hero p {font-size:1rem;margin:0;color:#e4f1e7;}
.eyebrow {font-size:.72rem;letter-spacing:.16em;text-transform:uppercase;font-weight:700;color:#c5e3ca;margin-bottom:10px;}
.kpi {background:white;border:1px solid #e4ebe5;border-radius:17px;padding:18px 20px;box-shadow:0 5px 18px rgba(28,55,39,.045);min-height:112px;}
.kpi-label {font-size:.78rem;color:#66766b;font-weight:600;text-transform:uppercase;letter-spacing:.07em;}
.kpi-value {font-family:Manrope,sans-serif;font-size:1.8rem;font-weight:800;color:#1b3b2d;margin-top:7px;}
.kpi-note {font-size:.75rem;color:#7c8a80;margin-top:2px;}
.panel {background:white;border:1px solid #e4ebe5;border-radius:18px;padding:20px 22px;box-shadow:0 5px 18px rgba(28,55,39,.04);}
.section-title {font-family:Manrope,sans-serif;font-size:1.15rem;font-weight:800;color:#1d3c2e;margin:0 0 5px;}
.section-sub {font-size:.82rem;color:#758278;margin-bottom:14px;}
div[data-testid="stMetric"] {background:white;border:1px solid #e4ebe5;padding:14px 16px;border-radius:15px;}
.stSelectbox label {font-weight:700;color:#244334;}
div.stButton>button {background:#28634a;color:white;border:0;border-radius:10px;font-weight:700;}
footer {visibility:hidden;}
/* Streamlit dropdown text visibility fix */
div[data-testid="stSelectbox"] * {
    color: #173b2e !important;
    -webkit-text-fill-color: #173b2e !important;
}

div[data-testid="stSelectbox"] [role="combobox"] {
    background-color: white !important;
    color: #173b2e !important;
}

div[role="listbox"] {
    background-color: white !important;
}

div[role="option"] {
    color: #173b2e !important;
    background-color: white !important;
}

div[role="option"]:hover {
    background-color: #e5f2e9 !important;
}
[data-testid="stSidebar"] [data-testid="stSelectbox"] label, [data-testid="stSidebar"] [data-testid="stSelectbox"] label * {color:#f2f7f2 !important; -webkit-text-fill-color:#f2f7f2 !important;}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    parts = []

    # Existing Ridge and district-mean predictions
    for path in (TRAIN_VAL, TEST):
        if path.exists():
            d = pd.read_csv(path)
            if not d.empty:
                parts.append(d)

    # Add saved PyTorch LSTM predictions
    if LSTM_TEST.exists():
        lstm = pd.read_csv(LSTM_TEST)
        lstm.columns = [c.strip().lower() for c in lstm.columns]

        required_lstm = {
            "district_id",
            "season",
            "actual_yield_t_ha",
            "predicted_yield_t_ha"
        }

        if not required_lstm.issubset(lstm.columns):
            missing = sorted(required_lstm - set(lstm.columns))
            raise ValueError(f"LSTM prediction file is missing columns: {missing}")

        lstm = lstm.rename(columns={
            "actual_yield_t_ha": "actual",
            "predicted_yield_t_ha": "predicted"
        })

        lstm["model"] = "Weather-Based LSTM"
        lstm["split"] = "test"

        parts.append(
            lstm[["district_id", "season", "model", "predicted", "actual", "split"]]
        )

    if not parts:
        return pd.DataFrame()

    data = pd.concat(parts, ignore_index=True)
    data.columns = [c.strip().lower() for c in data.columns]

    required = {"district_id", "season", "model", "predicted", "actual"}
    if not required.issubset(data.columns):
        raise ValueError(
            f"Prediction files missing columns: {sorted(required-set(data.columns))}"
        )

    data["season"] = pd.to_numeric(data["season"], errors="coerce").astype("Int64")

    for c in ("predicted", "actual"):
        data[c] = pd.to_numeric(data[c], errors="coerce")

    data = data.dropna(subset=["district_id", "season", "predicted", "actual"])

    if "split" not in data:
        data["split"] = "test"

    data["split"] = data["split"].fillna("test").astype(str)

    return data.drop_duplicates(
        subset=["district_id", "season", "model", "split"],
        keep="last"
    )

try: data=load_data()
except Exception as e:
    st.error(f"Could not read prediction outputs: {e}"); st.stop()

st.markdown("""<div class="hero"><div class="eyebrow">AGRI ANALYTICS · PUNJAB, PAKISTAN</div><h1>Wheat Yield Intelligence</h1><p>Explore historical wheat yields with weather-based machine learning and deep learning predictions.</p></div>""",unsafe_allow_html=True)
if data.empty:
    st.warning("Prediction files were not found. Run: python -m src.models.train_weather_baseline")
    st.code("python -m src.models.train_weather_baseline\npython -m streamlit run app/streamlit_app.py",language="powershell")
    st.stop()

with st.sidebar:
    st.markdown("## 🌾 Yield Explorer")
    st.caption("Punjab · Wheat · Historical seasons")
    st.markdown("---")
    districts=sorted(data.district_id.astype(str).unique())
    district=st.selectbox("Select district",districts,index=districts.index('attock') if 'attock' in districts else 0)
    d=data[data.district_id.astype(str)==district]
    years=sorted(d.season.dropna().astype(int).unique(),reverse=True)
    year=st.selectbox("Harvest year",years,index=0)
    year_rows=d[d.season.astype(int)==int(year)]
    split_options=['All']+sorted(year_rows.split.unique().tolist())
    split=st.selectbox("Evaluation split",split_options,index=0)
    if split!='All': year_rows=year_rows[year_rows.split==split]
    st.markdown("---")
    st.markdown("**Model scope**")
    st.caption("Weather-based Ridge baseline and PyTorch LSTM. LSTM test predictions are available for 2024.")

ridge=year_rows[year_rows.model.str.contains('Ridge',case=False,na=False)]
base=year_rows[year_rows.model.str.contains('Baseline',case=False,na=False)]
chosen=(ridge.iloc[0] if not ridge.empty else year_rows.iloc[0])
actual=float(chosen.actual); pred=float(chosen.predicted); err=abs(pred-actual)

c1,c2,c3,c4=st.columns(4)
with c1: st.markdown(f'<div class="kpi"><div class="kpi-label">District</div><div class="kpi-value" style="font-size:1.45rem">{district.replace("_"," ").title()}</div><div class="kpi-note">Selected location</div></div>',unsafe_allow_html=True)
with c2: st.markdown(f'<div class="kpi"><div class="kpi-label">Harvest year</div><div class="kpi-value">{int(year)}</div><div class="kpi-note">Historical season</div></div>',unsafe_allow_html=True)
with c3: st.markdown(f'<div class="kpi"><div class="kpi-label">Ridge estimate</div><div class="kpi-value">{pred:.2f}</div><div class="kpi-note">Tonnes per hectare</div></div>',unsafe_allow_html=True)
with c4: st.markdown(f'<div class="kpi"><div class="kpi-label">Absolute difference</div><div class="kpi-value">{err:.2f}</div><div class="kpi-note">Estimate vs recorded yield · t/ha</div></div>',unsafe_allow_html=True)

st.write("")
left,right=st.columns([1.15,1])
with left:
    st.markdown('<div class="panel"><div class="section-title">Prediction vs recorded yield</div><div class="section-sub">Selected district and season · tonnes per hectare</div>',unsafe_allow_html=True)
    chart_rows=year_rows[['model','predicted','actual']].melt(id_vars='model',var_name='measure',value_name='yield_t_ha')
    chart=chart_rows.pivot(index='model',columns='measure',values='yield_t_ha')
    st.bar_chart(chart, color=['#2c7654','#e5a34b'], height=280, stack=False)
    st.markdown('</div>',unsafe_allow_html=True)
with right:
    st.markdown('<div class="panel"><div class="section-title">Model output</div><div class="section-sub">Ridge, district-mean baseline and Weather-Based LSTM predictions</div>',unsafe_allow_html=True)
    show=year_rows[['model','predicted','actual']].copy()
    show['predicted']=show.predicted.map(lambda x:f'{x:.3f}')
    show['actual']=show.actual.map(lambda x:f'{x:.3f}')
    st.dataframe(show,use_container_width=True,hide_index=True)
    if not year_rows.model.str.contains("Weather-Based LSTM", case=False, na=False).any():
        st.caption("Weather-Based LSTM test predictions are available for harvest year 2024 only.")
    if not base.empty:
        b=base.iloc[0]
        st.info(f"District-mean baseline: {float(b.predicted):.2f} t/ha. Ridge was selected using validation RMSE. LSTM predictions are shown for the 2024 held-out test season.")
    st.markdown('</div>',unsafe_allow_html=True)

st.write("")
all_year=d.sort_values('season')
st.markdown('<div class="panel"><div class="section-title">District history</div><div class="section-sub">Available predictions and actual observations across years</div>',unsafe_allow_html=True)
if not all_year.empty:
    history_rows = all_year[
        all_year.model.str.contains(r'Ridge|Weather-Based LSTM', case=False, na=False)
    ]

    if not history_rows.empty:
        actual_history = (
            history_rows.drop_duplicates("season")
            .set_index("season")["actual"]
            .rename("Recorded yield")
        )

        prediction_history = history_rows.pivot_table(
            index="season",
            columns="model",
            values="predicted",
            aggfunc="first"
        )

        hist = pd.concat([actual_history, prediction_history], axis=1).sort_index()
        long = hist.rename_axis("season").reset_index().melt("season", var_name="series", value_name="yield_t_ha").dropna()
        st.altair_chart(
            alt.Chart(long).mark_line(point=True).encode(
                x=alt.X("season:O", title="Harvest year", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("yield_t_ha:Q", title="Yield (t/ha)", scale=alt.Scale(zero=False)),
                color=alt.Color("series:N", title=None, legend=alt.Legend(orient="bottom")),
            ).properties(height=270),
            use_container_width=True,
        )
    else:
        st.caption("No model history available for this district.")
st.markdown('</div>',unsafe_allow_html=True)

with st.expander("About this project and how to read the dashboard"):
    st.markdown("""
    - **Target:** historical wheat yield, measured in tonnes per hectare (t/ha).
    - **Inputs:** district identity and aggregated historical weather features (rainfall, solar radiation, maximum/minimum temperature, humidity and wet dekads).
    - **Models:** Ridge Regression, a district-mean baseline, and a PyTorch Weather-Based LSTM are included. LSTM test predictions are available for 2024 only.
    - **Evaluation:** years were separated into training, validation and held-out testing. Validation was used for model selection; test results are reported separately.
    - **Important limitation:** these models use weather-based inputs. Satellite imagery is not used in the trained Ridge or LSTM models. The LSTM result shown is from the held-out 2024 test season.
    """)
st.caption("Research prototype · Historical estimates, not an official agricultural forecast.")
