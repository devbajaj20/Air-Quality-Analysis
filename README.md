# AQI Intelligence Studio (Streamlit)

An interactive **Air Quality Index (AQI) analytics + forecasting dashboard** built with **Streamlit + Plotly**.
Explore multi‑pollutant trends across cities, compare averages, and view **short‑term forecasts**. The app also includes a **Live AQI & Weather viewer** powered by the **Weatherbit API**.

## Highlights

- **Modern UI**: dark “glass” dashboard layout with tabs and KPI cards
- **City-wise analytics**: filter by cities, pollutants, and date range
- **Comparisons**: grouped bar charts + styled summary tables
- **Forecasting**: Prophet-based short-term forecasts for selected pollutant & city
- **Live viewer**: current AQI + weather, 7‑day forecast, and 72‑hour hourly forecast (Weatherbit)

## Project structure

```
.
├─ AQI_Streamlit_Dashboard.py       # Main Streamlit app
├─ data/
│  └─ citywiseAQIindex.csv          # Dataset used by the dashboard
├─ scripts/                         # Optional analysis scripts
│  ├─ aqi_analysis.py
│  ├─ aqi_ml_model.py
│  └─ heatmap.py
└─ .streamlit/
   ├─ config.toml                   # Streamlit theme config
   └─ secrets.toml.example          # Example secrets file (DO NOT commit secrets.toml)
```

## Setup

### 1) Create and activate a virtual environment (recommended)

Windows (PowerShell):

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

## Run the dashboard

```bash
streamlit run AQI_Streamlit_Dashboard.py
```

## Weatherbit API key (for Live AQI Viewer)

The Live AQI Viewer needs a Weatherbit API key. **Do not hard-code keys in the source code.**

### Option A (recommended): Streamlit secrets

1. Copy the example:
   - `.streamlit/secrets.toml.example` → `.streamlit/secrets.toml`
2. Put your key in `.streamlit/secrets.toml`:

```toml
WEATHERBIT_API_KEY = "YOUR_KEY_HERE"
```

### Option B: Environment variable

Set:

```bash
set WEATHERBIT_API_KEY=YOUR_KEY_HERE
```

## Notes

- If Live AQI returns no data for every city, it’s usually due to **API key access/plan/quota** on Weatherbit.
- Dataset path is expected at `data/citywiseAQIindex.csv`.

## Tech stack

- Streamlit, Plotly
- Pandas, NumPy
- scikit‑learn
- Prophet
- Weatherbit API (Live AQI/Weather)

