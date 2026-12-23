from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "car_MSRP.csv"
MODEL_PATH = ROOT / "msrp_ann.keras"
PREPROCESSOR_PATH = ROOT / "preprocessor.joblib"
TARGET = "MSRP (Manufacturer's suggested retail Price)"

st.set_page_config(
    page_title="MSRP Studio | Vehicle Price Estimator",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1440px;}
  [data-testid="stMetric"] {background:#ffffff; border:1px solid #e4e9f0; padding:16px 18px; border-radius:14px;}
  .hero {padding: 1.35rem 1.6rem; border:1px solid #e4e9f0; border-radius:18px;
         background:linear-gradient(115deg,#f5f9ff 0%,#ffffff 62%,#f2fbf8 100%); margin-bottom:1.2rem;}
  .hero h1 {margin:0 0 .35rem 0; letter-spacing:-.03em;}
  .hero p {margin:0; color:#536273; font-size:1.05rem;}
  .estimate {font-size:2.7rem; font-weight:750; letter-spacing:-.04em; color:#133d65;}
  .muted {color:#64748b; font-size:.9rem;}
  div[data-testid="stForm"] {border:1px solid #e4e9f0; border-radius:16px; padding:1rem 1.1rem; background:#fff;}
</style>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner="Loading vehicle data…")
def load_data() -> pd.DataFrame:
    frame = pd.read_csv(DATA_PATH).drop_duplicates().reset_index(drop=True)
    frame[TARGET] = pd.to_numeric(frame[TARGET], errors="coerce")
    return frame.loc[frame[TARGET].notna() & (frame[TARGET] > 0)].copy()

@st.cache_resource(show_spinner="Loading the estimator…")
def load_assets():
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    return model, preprocessor

df = load_data()
model, preprocessor = load_assets()

st.markdown("""
<div class="hero">
  <h1>Vehicle MSRP Studio</h1>
  <p>Explore the vehicle dataset and estimate a starting MSRP from a vehicle’s specifications.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### Navigation")
    page = st.radio("Choose a view", ["Price estimator", "Market overview", "Model details"], label_visibility="collapsed")
    st.divider()
    st.caption("Model trained on historical vehicle listings. Estimates are informational and may not reflect current prices, trim options, condition, or regional differences.")

if page == "Price estimator":
    st.subheader("Estimate a vehicle’s MSRP")
    st.write("Choose the closest available specifications. The estimator uses manufacturer, powertrain, body style, fuel economy, and year.")

    categorical_options = {
        col: sorted(df[col].dropna().astype(str).unique().tolist())
        for col in ["Make", "Engine Fuel Type", "Transmission Type", "Driven_Wheels", "Market Category", "Vehicle Size", "Vehicle Style"]
    }
    popular_make = df["Make"].value_counts().index.tolist()
    common_market = df["Market Category"].dropna().value_counts().index.tolist()
    def default_index(options, preferred):
        return options.index(preferred) if preferred in options else 0

    with st.form("estimate_form"):
        st.markdown("#### Vehicle profile")
        c1, c2, c3 = st.columns(3)
        with c1:
            make = st.selectbox("Manufacturer", categorical_options["Make"], index=default_index(categorical_options["Make"], "Honda"))
            year = st.slider("Model year", min_value=1990, max_value=2017, value=2016)
            hp = st.number_input("Engine horsepower", min_value=55, max_value=1001, value=190, step=5)
            cylinders = st.selectbox("Engine cylinders", [0, 3, 4, 5, 6, 8, 10, 12, 16], index=3)
        with c2:
            fuel = st.selectbox("Fuel type", categorical_options["Engine Fuel Type"], index=default_index(categorical_options["Engine Fuel Type"], "regular unleaded"))
            transmission = st.selectbox("Transmission", categorical_options["Transmission Type"], index=default_index(categorical_options["Transmission Type"], "AUTOMATIC"))
            wheels = st.selectbox("Driven wheels", categorical_options["Driven_Wheels"], index=default_index(categorical_options["Driven_Wheels"], "front wheel drive"))
            doors = st.selectbox("Number of doors", [2, 3, 4], index=2)
        with c3:
            market_opts = ["Not specified"] + common_market
            market = st.selectbox("Market category", market_opts, index=0, help="Choose a category or leave it unspecified.")
            size = st.selectbox("Vehicle size", categorical_options["Vehicle Size"], index=default_index(categorical_options["Vehicle Size"], "Midsize"))
            style = st.selectbox("Vehicle style", categorical_options["Vehicle Style"], index=default_index(categorical_options["Vehicle Style"], "Sedan"))
            popularity = st.slider("Popularity score", 0, 5657, 1000, step=25)
        c4, c5 = st.columns(2)
        with c4:
            highway_mpg = st.slider("Highway fuel economy (MPG)", 12, 354, 30)
        with c5:
            city_mpg = st.slider("City fuel economy (MPG)", 7, 137, 22)
        submitted = st.form_submit_button("Estimate MSRP", type="primary", use_container_width=True)

    if submitted:
        record = pd.DataFrame([{
            "Make": make,
            "Year": year,
            "Engine Fuel Type": fuel,
            "Engine HP": hp,
            "Engine Cylinders": cylinders,
            "Transmission Type": transmission,
            "Driven_Wheels": wheels,
            "Number of Doors": doors,
            "Market Category": None if market == "Not specified" else market,
            "Vehicle Size": size,
            "Vehicle Style": style,
            "highway MPG": highway_mpg,
            "city mpg": city_mpg,
            "Popularity": popularity,
        }])
        transformed = preprocessor.transform(record).astype("float32")
        log_prediction = float(model.predict(transformed, verbose=0).reshape(-1)[0])
        prediction = max(0.0, float(np.expm1(log_prediction)))
        st.success("Estimate ready")
        result, context = st.columns([1.4, 1])
        with result:
            st.markdown(f'<div class="estimate">${prediction:,.0f}</div>', unsafe_allow_html=True)
            st.markdown("**Estimated MSRP** · USD")
            st.caption("The model predicts a single reference price; it does not produce a calibrated confidence interval.")
        with context:
            st.metric("Test-set MAE reference", "$7,925", help="The main model’s average absolute error on its held-out test set. Individual errors can be much larger.")
            st.caption("This historical test error is context, not a guarantee or price range.")

elif page == "Market overview":
    st.subheader("Market overview")
    st.write("A quick look at the cleaned historical dataset used to train the estimator.")
    median = df[TARGET].median()
    p75 = df[TARGET].quantile(.75)
    a, b, c, d = st.columns(4)
    a.metric("Unique records", f"{len(df):,}")
    b.metric("Manufacturers", f"{df['Make'].nunique():,}")
    c.metric("Median MSRP", f"${median:,.0f}")
    d.metric("75th percentile", f"${p75:,.0f}")

    left, right = st.columns([1.2, 1])
    with left:
        chart_data = df[[TARGET]].copy()
        chart_data["MSRP (USD)"] = chart_data[TARGET]
        fig = px.histogram(chart_data, x="MSRP (USD)", nbins=55, color_discrete_sequence=["#2878a5"],
                           title="Vehicle price distribution")
        fig.update_layout(template="plotly_white", height=390, margin=dict(l=12,r=12,t=54,b=12),
                          xaxis_title="MSRP (USD)", yaxis_title="Vehicle records", bargap=.04)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        make_prices = (df.groupby("Make", as_index=False)[TARGET].median()
                         .rename(columns={TARGET: "Median MSRP"})
                         .sort_values("Median MSRP", ascending=False).head(12).sort_values("Median MSRP"))
        fig = px.bar(make_prices, x="Median MSRP", y="Make", orientation="h", color="Median MSRP",
                     color_continuous_scale=["#a8d5e6", "#174d75"], title="Highest median MSRP by make")
        fig.update_layout(template="plotly_white", height=390, margin=dict(l=12,r=12,t=54,b=12),
                          coloraxis_showscale=False, xaxis_title="Median MSRP (USD)")
        st.plotly_chart(fig, use_container_width=True)

    year_data = df.groupby("Year", as_index=False)[TARGET].median().rename(columns={TARGET: "Median MSRP"})
    fig = px.line(year_data, x="Year", y="Median MSRP", markers=True, title="Median MSRP by model year")
    fig.update_traces(line_color="#2878a5", marker_color="#174d75")
    fig.update_layout(template="plotly_white", height=320, margin=dict(l=12,r=12,t=54,b=12), yaxis_title="Median MSRP (USD)")
    st.plotly_chart(fig, use_container_width=True)

elif page == "Model details":
    st.subheader("Model details")
    st.write("The estimator is a feed-forward neural network trained to predict log-transformed MSRP. Its output is converted back to dollars for display.")
    a, b, c = st.columns(3)
    a.metric("Test MAE", "$7,925")
    b.metric("Test RMSE", "$19,344")
    c.metric("Test R²", "0.923")
    st.markdown("#### Evaluation context")
    st.write("Evaluation used a seeded 80/20 train/test split after exact duplicate removal. Numerical features were median-imputed and standardized; categorical features were mode-imputed and one-hot encoded. The preprocessing was fitted on training data only.")
    st.markdown("#### Important limitations")
    st.write("The data are historical and prices are strongly right-skewed. Although the test R² is high, the larger RMSE shows that some predictions miss by a substantial amount, especially at the upper end. The model excludes the vehicle nameplate (`Model`) to reduce memorization of its many distinct labels. Condition, trim-level options, location, and current market supply are not represented.")
    with st.expander("What does the MAE reference mean?"):
        st.write("The test MAE is the average absolute prediction error across the held-out examples. It is not a guarantee that a new estimate will fall within that amount of the final transaction price.")

st.divider()
st.caption("Vehicle MSRP Studio · Educational estimate based on a historical dataset. Verify prices against current listings and manufacturer information.")
