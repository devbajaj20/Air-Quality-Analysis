import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import os
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from prophet import Prophet
import plotly.graph_objs as go
import requests

# ---- GLOBAL PAGE CONFIG & THEME ----
st.set_page_config(
    page_title="AQI Intelligence Dashboard",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Global CSS to create a modern dark UI with card-style sections
st.markdown(
    """
    <style>
    html, body, [class*="css"]  {
        font-size: 18px !important;
        color: #e9f1fb !important;
        background: radial-gradient(circle at top, #20293c 0, #050814 45%, #020308 100%) !important;
    }
    .reportview-container, .main, body {
        background: transparent !important;
    }
    /* General text + headings */
    h1, h2, h3, h4, h5 {
        font-weight: 700 !important;
        letter-spacing: 0.03em !important;
    }
    /* Card container for sections */
    .glass-card {
        background: rgba(13, 25, 48, 0.82);
        border-radius: 18px;
        padding: 18px 22px;
        border: 1px solid rgba(120, 164, 255, 0.25);
        box-shadow: 0 18px 60px rgba(0, 0, 0, 0.6);
        backdrop-filter: blur(18px);
    }
    .glass-card-soft {
        background: rgba(10, 18, 35, 0.85);
        border-radius: 14px;
        padding: 14px 16px;
        border: 1px solid rgba(120, 164, 255, 0.18);
    }
    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.25rem;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 0.55rem 1rem;
        border-radius: 999px;
        background-color: rgba(13, 25, 48, 0.9);
        color: #e9f1fb;
        border: 1px solid rgba(120, 164, 255, 0.5);
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #3e7bfa, #42c9ff);
        color: #050814 !important;
    }
    /* Inputs */
    .stMultiSelect [aria-checked="true"],
    .stSelectbox [aria-selected="true"] {
        background-color: #2471A3 !important;
        color: white !important;
    }
    .stDateInput, .stTextInput, .stSlider, .stRadio {
        font-size: 0.9rem !important;
    }
    /* Dataframe styling */
    .dataframe th, .dataframe td {
        font-size: 16px !important;
        color: #e9f1fb !important;
    }
    .stDataFrame {
        background-color: #060913 !important;
        border-radius: 12px !important;
    }
    /* KPI metric-like cards */
    .kpi-card {
        border-radius: 18px;
        padding: 14px 18px;
        background: radial-gradient(circle at top left, #3e7bfa33 0, #050814 40%, #050814 100%);
        border: 1px solid rgba(120, 164, 255, 0.45);
    }
    .kpi-title {
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        opacity: 0.8;
    }
    .kpi-value {
        font-size: 1.6rem;
        font-weight: 700;
    }
    .kpi-sub {
        font-size: 0.85rem;
        opacity: 0.75;
    }
    /* Primary buttons */
    .stButton>button {
        border-radius: 999px;
        padding: 0.5rem 1.4rem;
        font-weight: 600;
        background: linear-gradient(135deg, #3e7bfa, #42c9ff);
        border: none;
        color: #050814;
    }
    .stButton>button:hover {
        filter: brightness(1.08);
        box-shadow: 0 0 24px rgba(66, 201, 255, 0.55);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_data
def load_data():
    # Prefer structured location under ./data/, fallback to repo root.
    data_path = Path(__file__).parent / "data" / "citywiseAQIindex.csv"
    if not data_path.exists():
        data_path = Path(__file__).parent / "citywiseAQIindex.csv"

    df = pd.read_csv(data_path)
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    df.dropna(subset=['Date'], inplace=True)
    pollutants = ['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3']
    for col in pollutants:
        df[col] = df[col].replace(0, np.nan)
        df[col] = df[col].fillna(df[col].mean())
    return df


def get_weatherbit_api_key(user_override: str | None = None) -> str | None:
    if user_override and user_override.strip():
        return user_override.strip()
    try:
        secret_key = st.secrets.get("WEATHERBIT_API_KEY")
        if secret_key:
            return str(secret_key).strip()
    except Exception:
        pass
    env_key = os.getenv("WEATHERBIT_API_KEY")
    return env_key.strip() if env_key else None

df = load_data()
cities = df['City'].unique()
pollutants = ['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3']
feature_cols = [c for c in pollutants if c != 'PM2.5']

# ---- HERO HEADER ----
col_logo, col_title = st.columns([1, 6])
with col_logo:
    st.markdown("### 🌫️")
with col_title:
    st.markdown(
        "### AQI Intelligence Studio  \n"
        "**City-level air quality insights, forecasts & live conditions**"
    )
    st.caption(
        "Interactively explore multi-pollutant trends, compare cities, "
        "and track real‑time AQI & weather powered by Weatherbit."
    )

# Toggle: Dashboard vs Live AQI (moved visually to sidebar but kept main for visibility)
with st.sidebar:
    st.markdown("#### View Mode")
    view_option = st.radio(
        "Select mode",
        ["Dashboard Analytics", "Live AQI Viewer"],
        index=0,
        key="view_mode",
    )

st.markdown("---")

if view_option == "Dashboard Analytics":
    # ---- SIDEBAR FILTERS ----
    with st.sidebar:
        st.markdown("#### Analytics Filters")
        selected_cities = st.multiselect(
            "Cities",
            options=list(cities),
            default=list(cities)[:3],
            key="cities",
        )
        selected_pollutants = st.multiselect(
            "Pollutants",
            options=pollutants,
            default=["PM2.5"],
            key="pollutants",
        )
        date_range = st.date_input(
            "Date Range",
            [df['Date'].min(), df['Date'].max()],
            key="dates",
        )
        st.caption("Use the controls above to refine your analysis.")

    with st.container():
        st.markdown(
            '<div class="glass-card">'
            "<h4>Air Quality Multi‑Pollutant Prediction & Intercity Analysis</h4>"
            "<p style='opacity:0.85;font-size:0.9rem;'>"
            "Deep-dive into pollutant dynamics across Indian cities. "
            "Use the tabs below for trends, city comparisons and short‑term forecasts."
            "</p>"
            "</div>",
            unsafe_allow_html=True,
        )
        st.write("")

    filtered_df = df[
        (df['City'].isin(selected_cities)) &
        (df['Date'] >= pd.to_datetime(date_range[0])) &
        (df['Date'] <= pd.to_datetime(date_range[1]))
    ]
    if filtered_df.empty:
        st.warning("No data available for this filter selection.")
        st.stop()

    tab1, tab2, tab_forecast = st.tabs(
        ["City-wise Trends", "Pollutant Bar Chart", "Forecasting"]
    )

    with tab1:
        if not selected_pollutants:
            st.warning("Please select at least one pollutant.")
        else:
            pollutant_line = st.selectbox(
                "Select pollutant for city-wise trends:", options=selected_pollutants, key="trend_pol")
            st.markdown(
                '<div class="glass-card-soft">'
                f"<b>Trend of {pollutant_line}</b> for each selected city across time."
                "</div>",
                unsafe_allow_html=True,
            )
            fig = px.line(
                filtered_df,
                x="Date",
                y=pollutant_line,
                color="City",
                template="plotly_dark",
                markers=True,
                color_discrete_sequence=px.colors.qualitative.Bold,
            )
            fig.update_layout(
                title="",
                paper_bgcolor="#050814",
                plot_bgcolor="#050814",
                font=dict(size=18, color="#e9f1fb"),
                legend=dict(font=dict(size=16)),
                title_font_size=24,
                xaxis_title_font=dict(size=18),
                yaxis_title_font=dict(size=18),
            )
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        if not selected_pollutants:
            st.warning("Please select at least one pollutant.")
        else:
            st.markdown(
                '<div class="glass-card-soft">'
                "<b>Average pollutant profile</b> across the filtered date range."
                "</div>",
                unsafe_allow_html=True,
            )
            avg_df = (
                filtered_df.groupby("City")[selected_pollutants].mean().reset_index()
            )
            if avg_df.empty:
                st.warning("Not enough data for this city-pollutant selection.")
            else:
                fig = px.bar(
                    avg_df,
                    x="City",
                    y=selected_pollutants,
                    barmode="group",
                    template="plotly_dark",
                    color_discrete_sequence=px.colors.sequential.Blues,
                )
                fig.update_layout(
                    paper_bgcolor="#050814",
                    plot_bgcolor="#050814",
                    font_size=18,
                )
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(
                    avg_df.style.background_gradient(
                        cmap="cividis", subset=selected_pollutants
                    ).set_properties(
                        **{
                            "font-size": "15px",
                            "color": "#f9f9f9",
                            "background-color": "#0b1020",
                        }
                    )
                )

    with tab_forecast:
        st.header("Short-term Forecast")
        city = st.selectbox("Select City", cities, key="forecast_city")
        pollutant = st.selectbox("Select Pollutant", pollutants, key="forecast_pollutant")
        days = st.slider("Forecast Days Ahead", 1, 14, 7)
        city_data = df[df['City'] == city]
        if len(city_data) < 30:
            st.warning("Not enough data for forecasting. Please select a city with more data.")
        else:
            df_prophet = city_data[['Date', pollutant]].rename(columns={'Date':'ds', pollutant:'y'}).dropna()
            model = Prophet(daily_seasonality=True, yearly_seasonality=True)
            model.fit(df_prophet)
            future = model.make_future_dataframe(periods=days)
            forecast = model.predict(future)
            last_history_days = 30
            last_date = df_prophet['ds'].max()
            mask_history = df_prophet['ds'] > (last_date - pd.Timedelta(days=last_history_days))
            mask_future = forecast['ds'] > last_date
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=df_prophet.loc[mask_history, 'ds'],
                    y=df_prophet.loc[mask_history, 'y'],
                    name='Historical',
                    line=dict(color='deepskyblue', width=3),
                    mode='lines+markers',
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=forecast.loc[mask_future, 'ds'],
                    y=forecast.loc[mask_future, 'yhat'],
                    name='Forecast',
                    line=dict(color='orange', width=3),
                    mode='lines+markers',
                )
            )
            fig.update_layout(
                title=f'{pollutant} forecast for {city} (next {days} days)',
                template='plotly_dark',
                xaxis_title='Date',
                yaxis_title=pollutant,
                font=dict(size=18),
            )
            st.plotly_chart(fig, use_container_width=True)
            st.markdown(f"#### Next {days} days forecast table")
            display = forecast.loc[
                mask_future, ['ds', 'yhat', 'yhat_lower', 'yhat_upper']
            ].copy()
            display.columns = [
                'Date',
                'Predicted Value',
                'Lowest Estimated Value',
                'Highest Estimated Value',
            ]
            st.dataframe(display.reset_index(drop=True))


else:
    st.header("🌏 Live AQI, Weather & Forecast Dashboard")
    st.caption(
        "Search any city to retrieve current AQI, detailed weather, and short‑term forecasts."
    )

    with st.sidebar:
        st.markdown("#### Live AQI Settings")
        city_input = st.text_input(
            "City name", "Delhi", help="Example: Delhi, Mumbai, Bengaluru"
        )
        api_key_override = st.text_input(
            "Weatherbit API key (optional)",
            value="",
            type="password",
            help="Recommended: store this in .streamlit/secrets.toml or as an environment variable.",
        )
        api_key = get_weatherbit_api_key(api_key_override)
        if api_key:
            st.caption("API key loaded.")
        else:
            st.warning(
                "No API key found. Add `WEATHERBIT_API_KEY` to `.streamlit/secrets.toml` "
                "or set an environment variable `WEATHERBIT_API_KEY`."
            )
        fetch_clicked = st.button("Fetch Live Data")

    if fetch_clicked:
        if not api_key:
            st.error("Missing Weatherbit API key.")
            st.stop()

        tabs = st.tabs(["Current", "7-Day Forecast", "Hourly", "Historical AQI"])

        # --- Current Weather & AQI ---
        with tabs[0]:
            try:
                # Current AQI
                # If your key is India-specific, adding country=IN improves matching.
                aqi_url = (
                    f"https://api.weatherbit.io/v2.0/current/airquality"
                    f"?city={city_input}&country=IN&key={api_key}"
                )
                aqi_resp = requests.get(aqi_url)
                # Surface HTTP or API-level errors to help debug key / quota issues.
                if aqi_resp.status_code != 200:
                    st.error(
                        f"Weatherbit AQI HTTP {aqi_resp.status_code}: "
                        f"{aqi_resp.text}"
                    )
                    st.stop()

                aqidata = aqi_resp.json()
                # Many Weatherbit errors come back as {'error': '...'}
                if isinstance(aqidata, dict) and aqidata.get("error"):
                    st.error(f"Weatherbit AQI error: {aqidata.get('error')}")
                    st.json(aqidata)
                    st.stop()

                if aqidata.get("data") and len(aqidata["data"]) > 0:
                    aqi_row = aqidata["data"][0]
                    col1, col2 = st.columns([1.4, 1.6])
                    with col1:
                        st.markdown(
                            '<div class="kpi-card">'
                            '<div class="kpi-title">Current AQI</div>'
                            f"<div class='kpi-value'>{aqi_row.get('aqi')}</div>"
                            "<div class='kpi-sub'>"
                            "Lower is better • based on Weatherbit live feed"
                            "</div>"
                            "</div>",
                            unsafe_allow_html=True,
                        )
                        st.markdown(
                            "##### Key Pollutants (μg/m³)\n"
                            f"- **PM2.5**: {aqi_row.get('PM2.5', 'N/A')}  \n"
                            f"- **PM10**: {aqi_row.get('PM10', 'N/A')}  \n"
                            f"- **NO2**: {aqi_row.get('NO2', 'N/A')}  \n"
                            f"- **O3**: {aqi_row.get('O3', 'N/A')}  \n"
                            f"- **CO**: {aqi_row.get('CO', 'N/A')}  \n"
                            f"- **SO2**: {aqi_row.get('so2', 'N/A')}"
                        )
                    with col2:
                        st.markdown("##### Full AQI payload")
                        st.dataframe(pd.DataFrame(aqi_row, index=["Value"]).T)
                else:
                    st.error("No AQI data available for this city from Weatherbit.")
                    st.caption(
                        "Tip: Check if your API key has Air Quality access and that the "
                        "city name is valid for the Weatherbit API."
                    )

                # Current Weather
                weather_url = (
                    f"https://api.weatherbit.io/v2.0/current"
                    f"?city={city_input}&country=IN&key={api_key}"
                )
                weather = requests.get(weather_url).json()
                if weather.get("data") and len(weather["data"]) > 0:
                    w = weather["data"][0]
                    c1, c2, c3, c4 = st.columns(4)
                    with c1:
                        st.metric("Temperature", f"{w['temp']} °C")
                    with c2:
                        st.metric("Humidity", f"{w['rh']}%")
                    with c3:
                        st.metric("Pressure", f"{w['pres']} hPa")
                    with c4:
                        st.metric("Wind", f"{w['wind_spd']} m/s")
                    st.markdown(
                        f"**Weather:** {w['weather']['description']}  \n"
                        f"**Wind direction:** {w['wind_cdir_full']}"
                    )
                    st.image(
                        f"https://www.weatherbit.io/static/img/icons/{w['weather']['icon']}.png"
                    )
                else:
                    st.error("No current weather data available.")

            except Exception as e:
                st.error(f"Error fetching current AQI/Weather: {e}")

        # --- 7-Day Daily Forecast ---
        with tabs[1]:
            try:
                url = (
                    f"https://api.weatherbit.io/v2.0/forecast/daily"
                    f"?city={city_input}&country=IN&days=7&key={api_key}"
                )
                r = requests.get(url).json()
                if r.get("data") and len(r["data"]) > 0:
                    df = pd.DataFrame(r["data"])
                    df["Weather"] = df["weather"].apply(lambda w: w["description"])
                    df["Icon"] = df["weather"].apply(
                        lambda w: f"https://www.weatherbit.io/static/img/icons/{w['icon']}.png"
                    )

                    show_cols = {
                        "datetime": "Date",
                        "temp": "Temp (°C)",
                        "min_temp": "Min (°C)",
                        "max_temp": "Max (°C)",
                        "Weather": "Weather",
                        "Icon": "Icon",
                    }
                    df_view = df[list(show_cols.keys())]
                    df_view.columns = list(show_cols.values())

                    def render_icon(url):
                        return (
                            f'<img src="{url}" width="38" '
                            'style="margin:auto;display:block"/>'
                        )

                    st.markdown("### 7-Day Weather Forecast")
                    st.write(
                        df_view.to_html(
                            escape=False, formatters={"Icon": render_icon}
                        ),
                        unsafe_allow_html=True,
                    )

                    # Temperature trends chart
                    fig = go.Figure(
                        [
                            go.Scatter(
                                x=df["datetime"],
                                y=df["temp"],
                                name="Mean Temp (°C)",
                                line=dict(width=4, color="deepskyblue"),
                            ),
                            go.Scatter(
                                x=df["datetime"],
                                y=df["max_temp"],
                                name="Max Temp (°C)",
                                line=dict(dash="dash", color="#f70"),
                            ),
                            go.Scatter(
                                x=df["datetime"],
                                y=df["min_temp"],
                                name="Min Temp (°C)",
                                line=dict(dash="dot", color="#118d06"),
                            ),
                        ]
                    )
                    fig.update_layout(
                        title="Temperature Trends Next 7 Days",
                        template="plotly_dark",
                        yaxis_title="Temperature (°C)",
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.warning("No 7-day forecast found.")
            except Exception as e:
                st.error(f"7-day forecast error: {e}")

        # --- 72-Hour Hourly Forecast ---
        with tabs[2]:
            try:
                url = (
                    f"https://api.weatherbit.io/v2.0/forecast/hourly"
                    f"?city={city_input}&country=IN&hours=72&key={api_key}"
                )
                r = requests.get(url).json()
                if r.get("data") and len(r["data"]) > 0:
                    df = pd.DataFrame(r["data"])
                    # Extract weather description and icon for display
                    df["Weather"] = df["weather"].apply(lambda w: w["description"])
                    df["Icon"] = df["weather"].apply(
                        lambda w: f"https://www.weatherbit.io/static/img/icons/{w['icon']}.png"
                    )

                    # Choose essential columns only
                    df_view = df[
                        ["timestamp_local", "temp", "Weather", "Icon", "pop"]
                    ].rename(
                        columns={
                            "timestamp_local": "Time",
                            "temp": "Temp (°C)",
                            "pop": "Rain %",
                        }
                    )

                    # Render icon column as inline images in a HTML table
                    def render_icon(url):
                        return f'<img src="{url}" width="28"/>'

                    st.markdown("### 72-Hour Forecast (Hourly)")
                    st.write(
                        df_view.to_html(
                            escape=False, formatters={"Icon": render_icon}
                        ),
                        unsafe_allow_html=True,
                    )

                    # Temperature & rain probability chart
                    fig = go.Figure(
                        [
                            go.Scatter(
                                x=df["timestamp_local"],
                                y=df["temp"],
                                name="Temp (°C)",
                            ),
                            go.Bar(
                                x=df["timestamp_local"],
                                y=df["pop"],
                                name="Precip (%)",
                                marker_color="dodgerblue",
                                opacity=0.4,
                                yaxis="y2",
                            ),
                        ]
                    )
                    fig.update_layout(
                        title="3-Day Hourly Temp & Rain Probability",
                        template="plotly_dark",
                        yaxis=dict(title="Temperature (°C)"),
                        yaxis2=dict(
                            title="Precipitation (%)", overlaying="y", side="right"
                        ),
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.warning("No hourly forecast found.")
            except Exception as e:
                st.error(f"Hourly forecast error: {e}")
