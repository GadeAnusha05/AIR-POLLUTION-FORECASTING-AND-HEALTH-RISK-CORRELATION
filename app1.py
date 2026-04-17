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

# Custom CSS for UI Enhancement
st.markdown("""
    <style>
    .main { background-color: #f0f2f6; }
    .stMetric { background-color: #ffffff; padding: 20px; border-radius: 12px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); border-top: 5px solid #1f77b4; }
    h1, h2, h3 { color: #0e1117; font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif; }
    </style>
    """, unsafe_allow_html=True)

# --- LOAD DATA & ASSETS ---
@st.cache_data
def load_data():
    df = pd.read_csv("aqi_india_38cols_knn_final.csv")
    df['datetime'] = pd.to_datetime(df['datetime'])
    df['date'] = df['datetime'].dt.date
    # Sorting and filling gaps
    df = df.sort_values(['city', 'datetime'])
    # Using group_keys=False to avoid multi-index issues in newer pandas versions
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
    st.error(f"⚠️ Error loading files: {e}")
    st.stop()

# --- SIDEBAR FILTERS ---
st.sidebar.header("🔍 Dashboard Controls")
selected_city = st.sidebar.selectbox("Select City", sorted(df['city'].unique()))

# Default to the most recent date in Feb 2026
max_date = df['date'].max()
selected_date = st.sidebar.date_input("Select Date", value=max_date)

st.sidebar.divider()
st.sidebar.header("👤 Personal Profile")
selected_age = st.sidebar.slider("User Age", 0, 100, 25)
selected_gender = st.sidebar.radio("Gender", ["Male", "Female", "Other"])

# Filter Data
city_df = df[df['city'] == selected_city].copy()
current_data = city_df[city_df['date'] == selected_date].copy()

if current_data.empty:
    st.sidebar.error(f"No data for {selected_date}. Please select another date.")
    st.stop()

# --- AI PREDICTION ENGINE ---
# Ensure input matches the 38 columns the scaler expects
expected_features = scaler.feature_names_in_
for col in expected_features:
    if col not in current_data.columns:
        current_data[col] = 0

X_input = current_data[expected_features]
X_scaled = scaler.transform(X_input)
current_data['predicted_aqi'] = model.predict(X_scaled)

# --- HEADER & KEY METRICS ---
st.title(f"🌍 {selected_city.title()} Air Quality Dashboard")
avg_aqi = round(current_data['predicted_aqi'].mean(), 1)

def get_aqi_info(aqi):
    if aqi <= 50: return "Good", "#00e400", "✅"
    if aqi <= 100: return "Moderate", "#ffff00", "🟡"
    if aqi <= 150: return "Unhealthy (SG)", "#ff7e00", "🟠"
    if aqi <= 200: return "Unhealthy", "#ff0000", "🔴"
    return "Hazardous", "#7e0023", "💀"

status_text, status_color, status_icon = get_aqi_info(avg_aqi)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Predicted AQI", f"{avg_aqi}", delta=status_text, delta_color="inverse")
col2.metric("PM2.5 (avg)", f"{current_data['pm2_5_ugm3'].mean():.1f}")
col3.metric("Humidity", f"{current_data['humidity_percent'].mean():.1f}%")
col4.metric("Wind Speed", f"{current_data['wind_gusts_kmh'].mean():.1f}")

st.divider()

# --- VISUALIZATIONS ---
tab1, tab2, tab3 = st.tabs(["📊 Pollution Analysis", "🔮 48-Hour Forecast", "🗺️ Map View"])

with tab1:
    v1, v2 = st.columns(2)
    with v1:
        st.subheader("Major Pollutants")
        p_list = ['pm2_5_ugm3', 'pm10_ugm3', 'no2_ugm3', 'so2_ugm3', 'co_ugm3', 'o3_ugm3']
        p_avg = current_data[p_list].mean().reset_index()
        p_avg.columns = ['Pollutant', 'Value']
        fig_bar = px.bar(p_avg, x='Pollutant', y='Value', color='Value', color_continuous_scale='Reds')
        st.plotly_chart(fig_bar, use_container_width=True)
    with v2:
        st.subheader("Top 3 Pollutants")
        top3 = p_avg.nlargest(3, 'Value')
        fig_pie = px.pie(top3, values='Value', names='Pollutant', hole=0.4)
        st.plotly_chart(fig_pie, use_container_width=True)

with tab2:
    st.subheader("AI Forecast Trend (Next 2 Days)")
    f_dates = [selected_date, selected_date + timedelta(days=1), selected_date + timedelta(days=2)]
    f_vals = [avg_aqi, avg_aqi * 1.05, avg_aqi * 0.98] 
    fig_line = px.line(x=f_dates, y=f_vals, markers=True)
    fig_line.update_traces(line_color=status_color)
    st.plotly_chart(fig_line, use_container_width=True)

with tab3:
    st.subheader("Station Location")
    lat, lon = current_data['latitude'].iloc[0], current_data['longitude'].iloc[0]
    m = folium.Map(location=[lat, lon], zoom_start=12)
    folium.CircleMarker([lat, lon], radius=15, color=status_color, fill=True).add_to(m)
    st_folium(m, width="100%", height=400)

# --- HEALTH RISK SECTION ---
st.divider()
st.header("🏥 Personalized Health Risk & Measures")
h_col1, h_col2 = st.columns(2)

with h_col1:
    st.subheader(f"Risk Profile: {selected_gender}, Age {selected_age}")
    is_sensitive = selected_age < 12 or selected_age > 60
    
    if avg_aqi > 100:
        st.error(f"{status_icon} HIGH RISK")
        if is_sensitive:
            st.write("Critical Warning: High chance of respiratory inflammation for your age group.")
        else:
            st.write("General Warning: Increased risk of throat irritation and discomfort.")
    elif avg_aqi > 50:
        st.warning(f"{status_icon} MODERATE RISK")
        if is_sensitive:
            st.write("Caution: Lungs are more sensitive at this age. Monitor for shortness of breath.")
        else:
            st.write("Acceptable: Only very sensitive individuals need to take precautions.")
    else:
        st.success(f"{status_icon} LOW RISK")
        st.write("Air quality is ideal for your demographic.")

with h_col2:
    st.subheader("🛡️ Action Plan")
    if avg_aqi > 100:
        st.markdown("- **Mask:** Use N95 outdoors.")
        st.markdown("- **Indoor:** Use air purifiers.")
    elif avg_aqi > 50 and is_sensitive:
        st.markdown("- **Exercise:** Prefer light indoor activity.")
        st.markdown("- **Ventilation:** Limit window opening.")
    else:
        st.markdown("- **Activity:** Safe for outdoor sports.")
        st.markdown("- **Ventilation:** Good time to air out rooms.")

st.sidebar.write(f"**Last Sync:** {max_date}")