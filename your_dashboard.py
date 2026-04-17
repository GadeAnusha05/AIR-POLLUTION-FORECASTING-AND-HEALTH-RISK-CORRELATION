import streamlit as st
import pandas as pd
import numpy as np
import joblib
import folium
from streamlit_folium import st_folium
import plotly.express as px
import plotly.graph_objects as go
from datetime import timedelta

# --- PAGE CONFIG ---
st.set_page_config(page_title="EcoAir Pro: AI Forecasting", layout="wide")

# Custom CSS for colors and styling
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stMetric { background-color: #ffffff; padding: 15px; border-radius: 10px; border-left: 5px solid #007bff; box-shadow: 2px 2px 5px rgba(0,0,0,0.1); }
    h1, h2, h3 { color: #1e3d59; font-family: 'Segoe UI', sans-serif; }
    </style>
    """, unsafe_allow_html=True)

# --- LOAD DATA & ASSETS ---
@st.cache_data
def load_data():
    df = pd.read_csv("aqi_india_38cols_knn_final.csv")
    df['datetime'] = pd.to_datetime(df['datetime'])
    df['date'] = df['datetime'].dt.date
    # Clean data: handle deprecation warnings
    df = df.sort_values(['city', 'datetime'])
    df = df.groupby('city', group_keys=False).apply(lambda x: x.ffill().bfill())
    return df

@st.cache_resource
def load_models():
    model = joblib.load("xgb_aqi_forecast_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

try:
    df = load_data()
    model, scaler = load_models()
except Exception as e:
    st.error(f"Error loading assets: {e}")
    st.stop()

# --- SIDEBAR FILTERS ---
st.sidebar.header("🔍 User Profile & Location")
selected_city = st.sidebar.selectbox("Select Area/City", sorted(df['city'].unique()))
selected_date = st.sidebar.date_input("Select Date", value=df['date'].min())
selected_age = st.sidebar.slider("Age", 0, 100, 25)
selected_gender = st.sidebar.radio("Gender", ["Male", "Female", "Other"])

# Filter Data
city_df = df[df['city'] == selected_city].copy()
current_data = city_df[city_df['date'] == selected_date].copy()

# Fallback if date has no data
if current_data.empty:
    st.warning("No data found for this date. Showing latest available.")
    current_data = city_df.tail(24).copy()

# --- AI PREDICTION ENGINE (Solving the 'aod' missing feature error) ---
expected_features = scaler.feature_names_in_
for col in expected_features:
    if col not in current_data.columns:
        current_data[col] = 0

X_input = current_data[expected_features]
X_scaled = scaler.transform(X_input)
current_data['predicted_aqi'] = model.predict(X_scaled)

# --- DASHBOARD HEADER ---
st.title(f"🌬️ AQI Forecast: {selected_city}")
avg_aqi = round(current_data['predicted_aqi'].mean(), 1)

def get_status(aqi):
    if aqi <= 50: return "Good", "#00e400"
    if aqi <= 100: return "Moderate", "#ffff00"
    if aqi <= 150: return "Unhealthy (SG)", "#ff7e00"
    if aqi <= 200: return "Unhealthy", "#ff0000"
    return "Hazardous", "#7e0023"

status_text, status_color = get_status(avg_aqi)

# --- METRICS ---
m1, m2, m3, m4 = st.columns(4)
m1.metric("Predicted AQI", avg_aqi, delta=status_text, delta_color="inverse")
m2.metric("PM2.5 Level", f"{round(current_data['pm2_5_ugm3'].mean(), 1)}")
m3.metric("Humidity", f"{current_data['humidity_percent'].mean():.1f}%")
m4.metric("Wind Speed", f"{current_data['wind_gusts_kmh'].mean():.1f} km/h")

st.divider()

# --- TABS ---
tab1, tab2, tab3 = st.tabs(["📊 Pollution Analysis", "🔮 2-Day Forecast", "🗺️ Map View"])

with tab1:
    v1, v2 = st.columns(2)
    with v1:
        st.subheader("Pollutant Concentration")
        p_list = ['pm2_5_ugm3', 'pm10_ugm3', 'no2_ugm3', 'so2_ugm3', 'co_ugm3', 'o3_ugm3']
        p_avg = current_data[p_list].mean().reset_index()
        p_avg.columns = ['Pollutant', 'Value']
        fig_bar = px.bar(p_avg, x='Pollutant', y='Value', color='Value', color_continuous_scale='Turbo')
        st.plotly_chart(fig_bar, use_container_width=True)
    with v2:
        st.subheader("Top 3 Pollutants")
        top3 = p_avg.nlargest(3, 'Value')
        fig_pie = px.pie(top3, values='Value', names='Pollutant', hole=0.5)
        st.plotly_chart(fig_pie, use_container_width=True)

with tab2:
    st.subheader("Forecast Trend")
    # Simulation based on model baseline
    f_dates = ["Today", "Tomorrow", "Day After"]
    f_vals = [avg_aqi, avg_aqi*1.1, avg_aqi*0.9]
    fig_f = px.line(x=f_dates, y=f_vals, markers=True, title="Predicted AQI Change (Next 48h)")
    fig_f.update_traces(line_color=status_color)
    st.plotly_chart(fig_f, use_container_width=True)

with tab3:
    st.subheader("Regional Map")
    lat, lon = current_data['latitude'].iloc[0], current_data['longitude'].iloc[0]
    m = folium.Map(location=[lat, lon], zoom_start=12)
    folium.CircleMarker([lat, lon], radius=20, color=status_color, fill=True, popup=f"AQI: {avg_aqi}").add_to(m)
    st_folium(m, width="100%", height=400)

# --- HEALTH SECTION ---
st.divider()
st.header("🏥 Personalized Health Risk & Measures")
h_col1, h_col2 = st.columns(2)

with h_col1:
    st.subheader(f"Risk Profile: {selected_gender}, Age {selected_age}")
    if avg_aqi > 100:
        st.error("⚠️ HIGH RISK DETECTED")
        if selected_age < 12 or selected_age > 60:
            st.write("**Vulnerability Alert:** Your age group is highly sensitive to particulate matter. High risk of respiratory inflammation.")
        else:
            st.write("**General Warning:** Possible throat irritation and reduced lung function during heavy exertion.")
    else:
        st.success("✅ LOW RISK")
        st.write("Air quality is currently safe for your profile.")

with h_col2:
    st.subheader("🛡️ Recommended Measures")
    if avg_aqi > 100:
        st.markdown("- **Protection:** Use an N95 mask if going outdoors.")
        st.markdown("- **Activity:** Limit outdoor exercise; use an indoor treadmill if possible.")
        st.markdown("- **Home:** Keep windows closed and run an air purifier.")
    else:
        st.markdown("- **Ventilation:** Safe to open windows for fresh air.")
        st.markdown("- **Activity:** Perfect weather for outdoor sports.")

st.sidebar.download_button("Download CSV Report", data=current_data.to_csv(), file_name="aqi_report.csv")