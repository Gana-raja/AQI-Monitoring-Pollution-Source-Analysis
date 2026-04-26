# ================================================================
#   AQI Smart City Dashboard — Complete Rebuild
#
#   NEW IN THIS VERSION:
#   ✅ data.gov.in API (real Indian government AQI data)
#   ✅ Fetches ALL cities available in the API automatically
#   ✅ Completely redesigned dark-green modern UI
#   ✅ MongoDB integration (with step-by-step setup guide in app)
#   ✅ XGBoost ML model (lag + interaction features)
#   ✅ All 10 pages rebuilt with new design
#
#   HOW TO RUN:
#   pip install streamlit streamlit-folium folium xgboost
#          scikit-learn pandas numpy matplotlib seaborn
#          pymongo requests prophet
#   streamlit run app.py
# ================================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings, requests, datetime, json, time
warnings.filterwarnings('ignore')

from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import IsolationForest
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor
import folium
from folium.plugins import HeatMap
from streamlit_folium import st_folium

try:
    from pymongo import MongoClient
    MONGO_AVAILABLE = True
except ImportError:
    MONGO_AVAILABLE = False

# ================================================================
#  CONFIGURATION
# ================================================================
DATA_GOV_API_KEY = "579b464db66ec23bdd000001bab3ad13532b4de041f6aa4918eb1f2a"
DATA_GOV_RESOURCE = "3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69"
DATA_GOV_BASE = f"https://api.data.gov.in/resource/{DATA_GOV_RESOURCE}"

MONGO_URI = "mongodb://localhost:27017/"
DB_NAME   = "aqi_dashboard"
COLL_LIVE = "live_aqi_logs"
COLL_HIST = "historical_aqi"

CITY_COORDS = {
    'Delhi': (28.6139, 77.2090), 'Mumbai': (19.0760, 72.8777),
    'Chennai': (13.0827, 80.2707), 'Hyderabad': (17.3850, 78.4867),
    'Bengaluru': (12.9716, 77.5946), 'Kolkata': (22.5726, 88.3639),
    'Lucknow': (26.8467, 80.9462), 'Patna': (25.5941, 85.1376),
    'Ahmedabad': (23.0225, 72.5714), 'Jaipur': (26.9124, 75.7873),
    'Chandigarh': (30.7333, 76.7794), 'Amritsar': (31.6340, 74.8723),
    'Bhopal': (23.2599, 77.4126), 'Visakhapatnam': (17.6868, 83.2185),
    'Coimbatore': (11.0168, 76.9558), 'Kochi': (9.9312, 76.2673),
    'Guwahati': (26.1445, 91.7362), 'Jodhpur': (26.2389, 73.0243),
    'Nagpur': (21.1458, 79.0882), 'Pune': (18.5204, 73.8567),
    'Surat': (21.1702, 72.8311), 'Indore': (22.7196, 75.8577),
    'Bhubaneswar': (20.2961, 85.8245), 'Raipur': (21.2514, 81.6296),
    'Gurugram': (28.4595, 77.0266), 'Noida': (28.5355, 77.3910),
    'Agra': (27.1767, 78.0081), 'Varanasi': (25.3176, 82.9739),
    'Kanpur': (26.4499, 80.3319), 'Meerut': (28.9845, 77.7064),
    'Faridabad': (28.4089, 77.3178), 'Ghaziabad': (28.6692, 77.4538),
    'Thiruvananthapuram': (8.5241, 76.9366), 'Kozhikode': (11.2588, 75.7804),
    'Mysuru': (12.2958, 76.6394), 'Mangaluru': (12.9141, 74.8560),
    'Hubli': (15.3647, 75.1240), 'Shillong': (25.5788, 91.8933),
    'Ernakulam': (9.9816, 76.2999), 'Talcher': (20.9500, 85.2333),
}

# ================================================================
#  PAGE CONFIG
# ================================================================
st.set_page_config(
    page_title="AQI Smart City Monitor",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ================================================================
#  AQI SMART CITY — CLEAN LIGHT THEME WITH SENSOR MOTIF
# ================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

*, *::before, *::after { box-sizing: border-box; }
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── Base: crisp white with a subtle sky-blue tint ── */
.stApp {
    background: #f0f6ff;
    color: #1a2332;
}
.main .block-container { padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1300px; }

/* ── Sidebar: clean navy-blue ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d2240 0%, #153357 100%) !important;
    border-right: none;
    box-shadow: 3px 0 16px rgba(13,34,64,0.18);
}
section[data-testid="stSidebar"] * { color: #c8daf0 !important; }
section[data-testid="stSidebar"] .stRadio label {
    font-size: 0.87rem !important;
    padding: 6px 12px !important;
    border-radius: 8px;
    color: #90b4d8 !important;
    transition: background 0.15s;
}
section[data-testid="stSidebar"] .stRadio label:hover {
    background: rgba(255,255,255,0.07) !important;
    color: #ffffff !important;
}
section[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.08) !important; }

/* ══════════════════════════════════════════════════════
   PAGE BANNER  — sky-blue gradient with embedded sensor SVG icons
   ══════════════════════════════════════════════════════ */
.page-banner {
    position: relative;
    overflow: hidden;
    background: linear-gradient(120deg, #0d47a1 0%, #1565c0 45%, #0288d1 100%);
    border-radius: 20px;
    padding: 28px 36px;
    margin-bottom: 24px;
    box-shadow: 0 8px 32px rgba(13,71,161,0.28);
    display: flex;
    align-items: center;
    gap: 20px;
}

/* Sensor node decoration — top-right */
.page-banner::before {
    content: '';
    position: absolute;
    right: -30px;
    top: -30px;
    width: 220px;
    height: 220px;
    background:
        radial-gradient(circle 6px at 50% 50%, rgba(255,255,255,0.35) 100%, transparent 0),
        radial-gradient(circle 3px at 25% 30%, rgba(255,255,255,0.25) 100%, transparent 0),
        radial-gradient(circle 3px at 75% 70%, rgba(255,255,255,0.25) 100%, transparent 0),
        radial-gradient(circle 3px at 20% 75%, rgba(255,255,255,0.2) 100%, transparent 0),
        radial-gradient(circle 3px at 80% 20%, rgba(255,255,255,0.2) 100%, transparent 0);
    border: 1.5px dashed rgba(255,255,255,0.18);
    border-radius: 50%;
    pointer-events: none;
}

/* Signal ripple — bottom-left */
.page-banner::after {
    content: '';
    position: absolute;
    left: -60px;
    bottom: -60px;
    width: 260px;
    height: 260px;
    background: transparent;
    border: 1.5px solid rgba(255,255,255,0.10);
    border-radius: 50%;
    box-shadow:
        0 0 0 30px rgba(255,255,255,0.04),
        0 0 0 60px rgba(255,255,255,0.025),
        0 0 0 90px rgba(255,255,255,0.015);
    pointer-events: none;
}

.page-banner h1 {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 1.9rem !important;
    font-weight: 800 !important;
    color: #ffffff !important;
    margin: 0 !important;
    letter-spacing: -0.4px;
    text-shadow: 0 2px 12px rgba(0,0,0,0.18);
}
.page-banner p {
    color: #90caf9 !important;
    margin: 6px 0 0 !important;
    font-size: 0.9rem !important;
    font-weight: 400;
}
.page-banner .banner-icon {
    font-size: 2.6rem;
    filter: drop-shadow(0 2px 6px rgba(0,0,0,0.2));
    flex-shrink: 0;
    position: relative;
    z-index: 1;
}
.page-banner .banner-text { position: relative; z-index: 1; }

/* ── Section headers — clearly styled ── */
.sec-head {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 0.75rem;
    font-weight: 700;
    color: #0d47a1;
    text-transform: uppercase;
    letter-spacing: 1.6px;
    border-bottom: 2px solid #bbdefb;
    padding-bottom: 6px;
    margin: 28px 0 16px;
}

/* ── KPI metric cards ── */
div[data-testid="metric-container"] {
    background: #ffffff !important;
    border: 1px solid #dce8f8 !important;
    border-radius: 14px !important;
    padding: 18px 16px !important;
    box-shadow: 0 1px 4px rgba(13,71,161,0.07), 0 4px 16px rgba(13,71,161,0.05) !important;
    transition: box-shadow 0.18s, transform 0.18s;
}
div[data-testid="metric-container"]:hover {
    box-shadow: 0 6px 24px rgba(13,71,161,0.14) !important;
    transform: translateY(-2px);
}
div[data-testid="metric-container"] label {
    color: #5c7a9e !important;
    font-size: 0.74rem !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.7px;
}
div[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #0d2240 !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 1.65rem !important;
    font-weight: 700 !important;
}
div[data-testid="metric-container"] [data-testid="stMetricDelta"] { font-size: 0.78rem !important; }

/* ── Big AQI card ── */
.aqi-card {
    border-radius: 20px;
    padding: 32px 20px;
    text-align: center;
    margin: 16px 0;
    border: 2px solid;
    box-shadow: 0 8px 28px rgba(0,0,0,0.09);
}
.aqi-card .aqi-num {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 6rem;
    font-weight: 800;
    line-height: 1;
    letter-spacing: -3px;
}
.aqi-card .aqi-city { font-size: 0.84rem; opacity: 0.6; margin-bottom: 8px; }
.aqi-card .aqi-cat { font-family: 'Plus Jakarta Sans', sans-serif; font-size: 1.4rem; font-weight: 700; margin-top: 8px; }

/* ── Forecast tile ── */
.fc-tile {
    background: #ffffff;
    border: 1px solid #dce8f8;
    border-radius: 14px;
    padding: 14px 8px;
    text-align: center;
    box-shadow: 0 1px 5px rgba(13,71,161,0.07);
    border-top: 4px solid;
    transition: transform 0.15s;
}
.fc-tile:hover { transform: translateY(-2px); }
.fc-tile .fc-day { font-size: 0.63rem; color: #5c7a9e; text-transform: uppercase; font-weight: 700; letter-spacing: 0.6px; }
.fc-tile .fc-val { font-family: 'Plus Jakarta Sans', sans-serif; font-size: 1.7rem; font-weight: 700; margin: 5px 0 3px; }
.fc-tile .fc-cat { font-size: 0.60rem; font-weight: 700; text-transform: uppercase; }

/* ── Live station/poll tile ── */
.poll-tile {
    background: #ffffff;
    border: 1px solid #dce8f8;
    border-radius: 14px;
    padding: 16px 10px;
    text-align: center;
    box-shadow: 0 1px 5px rgba(13,71,161,0.07);
}
.poll-tile .pval  { font-family: 'Plus Jakarta Sans', sans-serif; font-size: 1.7rem; font-weight: 700; }
.poll-tile .pname { font-size: 0.72rem; color: #5c7a9e; margin-top: 4px; font-weight: 500; }
.poll-tile .pstat { font-size: 0.60rem; font-weight: 700; margin-top: 3px; text-transform: uppercase; letter-spacing: 0.4px; }

.station-card {
    background: #ffffff;
    border: 1px solid #dce8f8;
    border-radius: 12px;
    padding: 14px 18px;
    margin-bottom: 8px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    box-shadow: 0 1px 4px rgba(13,71,161,0.06);
}

/* ── Info / warn / db / err boxes ── */
.info-box {
    background: #e3f2fd;
    border-left: 4px solid #1565c0;
    border-radius: 10px;
    padding: 14px 18px;
    font-size: 0.86rem;
    color: #0d2f6e;
    margin: 12px 0;
    line-height: 1.65;
}
.warn-box {
    background: #fff8e1;
    border-left: 4px solid #f9a825;
    border-radius: 10px;
    padding: 14px 18px;
    font-size: 0.86rem;
    color: #7b5800;
    margin: 12px 0;
    line-height: 1.65;
}
.db-box {
    background: #e8f5e9;
    border-left: 4px solid #2e7d32;
    border-radius: 10px;
    padding: 14px 18px;
    font-size: 0.86rem;
    color: #1b5e20;
    margin: 12px 0;
    line-height: 1.65;
}
.err-box {
    background: #fce4ec;
    border-left: 4px solid #c62828;
    border-radius: 10px;
    padding: 14px 18px;
    font-size: 0.86rem;
    color: #7f0000;
    margin: 12px 0;
    line-height: 1.65;
}
.step-box {
    background: #ffffff;
    border: 1px solid #dce8f8;
    border-radius: 12px;
    padding: 16px 20px;
    margin: 8px 0;
    font-size: 0.87rem;
    color: #1a2332;
    box-shadow: 0 1px 4px rgba(13,71,161,0.05);
}
.step-box code {
    background: #e8f0fe;
    border: 1px solid #c5d5f5;
    border-radius: 4px;
    padding: 2px 6px;
    font-size: 0.82rem;
    color: #1a237e;
}

/* ── City AQI card (live page) ── */
.city-aqi-card {
    background: #ffffff;
    border: 1px solid #dce8f8;
    border-radius: 14px;
    padding: 14px 10px;
    text-align: center;
    box-shadow: 0 1px 5px rgba(13,71,161,0.07);
    border-top: 4px solid;
    transition: transform 0.15s, box-shadow 0.15s;
}
.city-aqi-card:hover { transform: translateY(-2px); box-shadow: 0 6px 20px rgba(13,71,161,0.12); }
.city-aqi-card .city-name { font-size: 0.68rem; color: #5c7a9e; font-weight: 700; text-transform: uppercase; letter-spacing: 0.4px; }
.city-aqi-card .city-val  { font-family: 'Plus Jakarta Sans', sans-serif; font-size: 1.9rem; font-weight: 800; margin: 4px 0 2px; }
.city-aqi-card .city-cat  { font-size: 0.62rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.4px; }

/* ── Dataframe / tabs ── */
.stDataFrame { background: #ffffff !important; border-radius: 10px !important; }
iframe[data-testid="stIframe"] { border: 1px solid #dce8f8; border-radius: 10px; }
div[data-testid="stTabs"] button { color: #5c7a9e !important; }
div[data-testid="stTabs"] button[aria-selected="true"] {
    color: #0d47a1 !important;
    border-bottom: 2px solid #0d47a1 !important;
    font-weight: 600 !important;
}

/* ── Buttons ── */
.stButton button {
    background: linear-gradient(135deg, #1565c0, #0288d1) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    box-shadow: 0 2px 10px rgba(13,71,161,0.3) !important;
    transition: all 0.2s !important;
}
.stButton button:hover {
    background: linear-gradient(135deg, #0d47a1, #0277bd) !important;
    box-shadow: 0 4px 18px rgba(13,71,161,0.45) !important;
    transform: translateY(-1px);
}
.stFormSubmitButton button {
    background: linear-gradient(135deg, #1565c0, #0288d1) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 12px !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 1rem !important;
    font-weight: 700 !important;
    width: 100% !important;
    padding: 13px !important;
    box-shadow: 0 4px 18px rgba(13,71,161,0.35) !important;
}
.stDownloadButton button {
    background: #ffffff !important;
    color: #0d47a1 !important;
    border: 2px solid #0d47a1 !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}

/* ── Inputs ── */
.stSelectbox > div > div,
.stNumberInput > div > div > input,
.stTextInput > div > div > input {
    background: #ffffff !important;
    border: 1.5px solid #c5d5f0 !important;
    color: #1a2332 !important;
    border-radius: 10px !important;
}
.stSelectbox > div > div:focus-within,
.stTextInput > div > div > input:focus {
    border-color: #1565c0 !important;
    box-shadow: 0 0 0 3px rgba(21,101,192,0.15) !important;
}
.stSlider [data-baseweb="slider"] div { background: #1565c0 !important; }
.stRadio > div { gap: 2px !important; }
.streamlit-expanderHeader {
    background: #ffffff !important;
    border: 1px solid #dce8f8 !important;
    border-radius: 10px !important;
    color: #1a2332 !important;
    font-weight: 500;
}

/* ── AQI Scale legend strip ── */
.aqi-scale-strip {
    display: flex;
    border-radius: 10px;
    overflow: hidden;
    margin: 12px 0;
    box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    height: 28px;
}
.aqi-scale-strip div {
    flex: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.6rem;
    font-weight: 700;
    color: white;
    text-shadow: 0 1px 3px rgba(0,0,0,0.3);
    letter-spacing: 0.3px;
    text-transform: uppercase;
}

#MainMenu { visibility: hidden; }
footer    { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ================================================================
#  HELPERS
# ================================================================
def aqi_category(val):
    val = float(val)
    if val <= 50:   return 'Good',         '#16a34a', '#f0fdf4'
    if val <= 100:  return 'Satisfactory', '#65a30d', '#f7fee7'
    if val <= 200:  return 'Moderate',     '#d97706', '#fffbeb'
    if val <= 300:  return 'Poor',         '#ea580c', '#fff7ed'
    if val <= 400:  return 'Very Poor',    '#dc2626', '#fef2f2'
    return                 'Severe',       '#7c3aed', '#f5f3ff'

def aqi_color(val):
    return aqi_category(val)[1]

def sec(title):
    st.markdown(f'<div class="sec-head">{title}</div>', unsafe_allow_html=True)

def banner(title, sub="", icon="🌬️"):
    st.markdown(f"""
    <div class="page-banner">
        <div class="banner-icon">{icon}</div>
        <div class="banner-text">
            <h1>{title}</h1>
            {'<p>' + sub + '</p>' if sub else ''}
        </div>
    </div>""", unsafe_allow_html=True)

def chart_style(fig, axes=None):
    fig.patch.set_facecolor('#ffffff')
    axs = axes or [fig.gca()]
    for ax in axs:
        ax.set_facecolor('#f8faf8')
        ax.tick_params(colors='#57534e', labelsize=9)
        ax.xaxis.label.set_color('#57534e')
        ax.yaxis.label.set_color('#57534e')
        ax.title.set_color('#1c1917')
        for sp in ax.spines.values():
            sp.set_edgecolor('#e7e5e4')
        ax.grid(True, color='#e7e5e4', alpha=0.9, linewidth=0.6)
        ax.spines[['top','right']].set_visible(False)


# ================================================================
#  INDIA CPCB AQI CALCULATOR
# ================================================================
def india_aqi_from_conc(pm25=None, pm10=None, no2=None,
                         so2=None, co=None, o3=None, nh3=None):
    def linear(c, lo, hi, alo, ahi):
        return ((ahi - alo) / (hi - lo)) * (c - lo) + alo
    def sub_index(c, bps):
        if c is None or c < 0: return None
        for lo, hi, alo, ahi in bps:
            if lo <= c <= hi:
                return round(linear(c, lo, hi, alo, ahi))
        return 500
    bp_pm25 = [(0,30,0,50),(30,60,51,100),(60,90,101,200),(90,120,201,300),(120,250,301,400),(250,500,401,500)]
    bp_pm10 = [(0,50,0,50),(50,100,51,100),(100,250,101,200),(250,350,201,300),(350,430,301,400),(430,600,401,500)]
    bp_no2  = [(0,40,0,50),(40,80,51,100),(80,180,101,200),(180,280,201,300),(280,400,301,400),(400,800,401,500)]
    bp_so2  = [(0,40,0,50),(40,80,51,100),(80,380,101,200),(380,800,201,300),(800,1600,301,400),(1600,2100,401,500)]
    # CO breakpoints are in mg/m³. The data.gov.in API always sends CO in µg/m³,
    # so always divide by 1000 when this function is called from live data.
    # NOTE: When called from AQI Predictor (manual input), user enters mg/m³ directly.
    # The /1000 conversion is handled in compute_aqi_from_live_df before calling here.
    bp_co   = [(0,1,0,50),(1,2,51,100),(2,10,101,200),(10,17,201,300),(17,34,301,400),(34,50,401,500)]
    bp_o3   = [(0,50,0,50),(50,100,51,100),(100,168,101,200),(168,208,201,300),(208,748,301,400),(748,1000,401,500)]
    bp_nh3  = [(0,200,0,50),(200,400,51,100),(400,800,101,200),(800,1200,201,300),(1200,1800,301,400),(1800,2400,401,500)]
    subs = []
    if pm25 is not None: subs.append(sub_index(pm25, bp_pm25))
    if pm10 is not None: subs.append(sub_index(pm10, bp_pm10))
    if no2  is not None: subs.append(sub_index(no2,  bp_no2))
    if so2  is not None: subs.append(sub_index(so2,  bp_so2))
    if co   is not None: subs.append(sub_index(co,   bp_co))
    if o3   is not None: subs.append(sub_index(o3,   bp_o3))
    if nh3  is not None: subs.append(sub_index(nh3,  bp_nh3))
    subs = [s for s in subs if s is not None]
    return round(max(subs)) if subs else None


# ================================================================
#  DATA.GOV.IN API — fetch ALL available stations
# ================================================================
@st.cache_data(ttl=1800, show_spinner=False)
def fetch_govdata_all(page_limit=500, max_pages=10):
    """
    Fetch ALL available live AQI records from data.gov.in API using pagination.
    Uses offset/limit to get 2000+ records across multiple requests.
    """
    all_records = []
    for page in range(max_pages):
        offset = page * page_limit
        url = (
            f"{DATA_GOV_BASE}"
            f"?api-key={DATA_GOV_API_KEY}"
            f"&format=json"
            f"&limit={page_limit}"
            f"&offset={offset}"
        )
        try:
            resp = requests.get(url, timeout=20)
            data = resp.json()
            records = data.get('records', [])
            if not records:
                break  # No more records
            all_records.extend(records)
            # Stop early if we got fewer records than requested (last page)
            if len(records) < page_limit:
                break
        except Exception as e:
            if all_records:
                break  # Return what we have so far
            return pd.DataFrame(), str(e)

    if not all_records:
        return pd.DataFrame(), "No records returned from API"

    df = pd.DataFrame(all_records)
    df.columns = [c.strip().lower() for c in df.columns]
    # Remove duplicates that may appear across pages
    df = df.drop_duplicates()
    return df, "ok"

@st.cache_data(ttl=1800, show_spinner=False)
def fetch_govdata_city(city_name, limit=500):
    """Fetch live AQI for a specific city from data.gov.in."""
    url = (
        f"{DATA_GOV_BASE}"
        f"?api-key={DATA_GOV_API_KEY}"
        f"&format=json"
        f"&limit={limit}"
        f"&filters[city]={city_name}"
    )
    try:
        resp = requests.get(url, timeout=15)
        data = resp.json()
        records = data.get('records', [])
        if not records:
            return pd.DataFrame(), "No data for this city"
        df = pd.DataFrame(records)
        df.columns = [c.strip().lower() for c in df.columns]
        return df, "ok"
    except Exception as e:
        return pd.DataFrame(), str(e)


def parse_live_df(raw_df):
    """
    Parse the raw API dataframe into a clean structure.
    Handles column name variations across data.gov.in responses.
    """
    if raw_df.empty:
        return pd.DataFrame()
    df = raw_df.copy()
    # Common column aliases
    rename = {}
    for c in df.columns:
        cl = c.lower()
        if 'state' in cl:     rename[c] = 'state'
        elif 'city' in cl:    rename[c] = 'city'
        elif 'station' in cl: rename[c] = 'station'
        elif 'pollutant_id' in cl or 'pollutant_name' in cl: rename[c] = 'pollutant_id'
        elif 'min' in cl:     rename[c] = 'min'
        elif 'max' in cl:     rename[c] = 'max'
        elif 'avg' in cl:     rename[c] = 'avg'
        elif 'prominant' in cl or 'prominent' in cl: rename[c] = 'prominent_pollutant'
        elif 'last_update' in cl or 'update' in cl: rename[c] = 'last_update'
    df = df.rename(columns=rename)
    for col in ['avg','min','max']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    return df


def compute_aqi_from_live_df(parsed_df):
    """
    Convert the long-format API data (one row per pollutant per station)
    into a proper AQI value using India CPCB breakpoint formula.

    The data.gov.in API returns rows like:
        station | pollutant_id | avg (concentration)
    We pivot each station's pollutants, run india_aqi_from_conc(),
    and return a DataFrame with one row per station + computed AQI.
    """
    if parsed_df.empty or 'pollutant_id' not in parsed_df.columns:
        return pd.DataFrame()

    df = parsed_df.copy()

    # Normalise pollutant names to match our function's expected kwargs
    poll_map = {
        'PM2.5': 'pm25', 'PM10': 'pm10', 'NO2': 'no2',
        'SO2': 'so2', 'CO': 'co', 'OZONE': 'o3', 'O3': 'o3',
        'NH3': 'nh3', 'NOx': 'no2',
    }
    df['poll_key'] = df['pollutant_id'].str.strip().str.upper().map(
        {k.upper(): v for k, v in poll_map.items()}
    )
    df = df.dropna(subset=['poll_key', 'avg'])

    group_cols = [c for c in ['city', 'state', 'station', 'last_update'] if c in df.columns]

    rows = []
    for keys, grp in df.groupby(group_cols):
        poll_vals = dict(zip(grp['poll_key'], grp['avg']))

        # ── Unit fix: data.gov.in sends CO in µg/m³ but CPCB breakpoints use mg/m³
        # Always divide CO by 1000 to convert µg/m³ → mg/m³
        if 'co' in poll_vals and poll_vals['co'] is not None:
            poll_vals['co'] = poll_vals['co'] / 1000.0

        aqi = india_aqi_from_conc(**{k: v for k, v in poll_vals.items()
                                     if k in ['pm25','pm10','no2','so2','co','o3','nh3']})
        row = dict(zip(group_cols, keys if isinstance(keys, tuple) else [keys]))
        row['AQI'] = aqi
        # Also store individual pollutant concentrations for reference
        for pk, pv in poll_vals.items():
            row[pk.upper()] = round(pv, 2)
        rows.append(row)

    if not rows:
        return pd.DataFrame()

    result = pd.DataFrame(rows)
    result = result.sort_values('AQI', ascending=False).reset_index(drop=True)
    return result


# ================================================================
#  MONGODB
# ================================================================
@st.cache_resource(show_spinner=False)
def get_mongo():
    if not MONGO_AVAILABLE:
        return None, False
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
        client.server_info()
        return client[DB_NAME], True
    except Exception:
        return None, False

def save_live_batch(db, records_df):
    if db is None: return 0
    try:
        docs = records_df.to_dict(orient='records')
        for d in docs:
            d['_fetched_at'] = datetime.datetime.utcnow()
        db[COLL_LIVE].insert_many(docs, ordered=False)
        return len(docs)
    except Exception:
        return 0

def fetch_live_logs(db, limit=100):
    if db is None: return pd.DataFrame()
    try:
        docs = list(db[COLL_LIVE].find({}, {"_id":0}).sort("_fetched_at",-1).limit(limit))
        return pd.DataFrame(docs) if docs else pd.DataFrame()
    except Exception:
        return pd.DataFrame()

def save_historical_to_mongo(db, df):
    if db is None: return 0
    try:
        coll = db[COLL_HIST]
        if coll.count_documents({}) > 0:
            return -1
        recs = df.to_dict(orient='records')
        for r in recs:
            if hasattr(r.get('Date'), 'strftime'):
                r['Date'] = r['Date'].strftime('%Y-%m-%d')
        coll.insert_many(recs, ordered=False)
        return len(recs)
    except Exception:
        return 0


# ================================================================
#  LOAD & PREPROCESS HISTORICAL DATA
# ================================================================
@st.cache_data(show_spinner="Loading historical dataset...")
def load_data():
    df = pd.read_csv('city_day.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values(['City','Date']).reset_index(drop=True)
    polls = [p for p in ['PM2.5','PM10','NO','NO2','NOx','NH3','CO','SO2','O3','Benzene','Toluene']
             if p in df.columns]
    for c in polls:
        df[c] = df.groupby('City')[c].transform(lambda x: x.fillna(x.median()))
    for c in polls:
        df[c] = df[c].fillna(df[c].median())
    df = df.dropna(subset=['AQI']).reset_index(drop=True)
    cap = df['AQI'].quantile(0.99)
    df  = df[df['AQI'] <= cap].reset_index(drop=True)
    df['Month']          = df['Date'].dt.month
    df['DayOfWeek']      = df['Date'].dt.dayofweek
    df['Year']           = df['Date'].dt.year
    df['Season_encoded'] = df['Month'].map({12:0,1:0,2:0,3:1,4:1,5:1,6:2,7:2,8:2,9:3,10:3,11:3})
    le = LabelEncoder()
    df['City_encoded'] = le.fit_transform(df['City'])
    return df


# ================================================================
#  XGBOOST MODEL
# ================================================================
@st.cache_resource(show_spinner="Training XGBoost model...")
def train_model(df):
    df2 = df.copy().sort_values(['City','Date'])
    for col in ['PM2.5','PM10','NO2','O3']:
        if col in df2.columns:
            df2[f'{col}_lag1']  = df2.groupby('City')[col].shift(1)
            df2[f'{col}_roll3'] = df2.groupby('City')[col].transform(lambda x: x.rolling(3,min_periods=1).mean())
    if 'PM2.5' in df2.columns: df2['PM25_x_Season'] = df2['PM2.5'] * df2['Season_encoded']
    if 'PM10'  in df2.columns: df2['PM10_x_Month']  = df2['PM10']  * df2['Month']
    new_cols = [c for c in df2.columns if 'lag1' in c or 'roll3' in c or 'x_' in c]
    for c in new_cols: df2[c] = df2[c].fillna(df2[c].median())
    base_f   = ['PM2.5','PM10','NO2','CO','SO2','O3','NH3','Month','DayOfWeek','Year','City_encoded','Season_encoded']
    features = [f for f in base_f + new_cols if f in df2.columns]
    df2    = df2.dropna(subset=features+['AQI']).reset_index(drop=True)
    split  = int(len(df2) * 0.8)
    tr, te = df2.iloc[:split], df2.iloc[split:]
    model  = XGBRegressor(n_estimators=600, learning_rate=0.025, max_depth=6,
                          subsample=0.85, colsample_bytree=0.85, min_child_weight=3,
                          gamma=0.1, reg_alpha=0.05, reg_lambda=1.2,
                          random_state=42, verbosity=0)
    model.fit(tr[features], tr['AQI'], eval_set=[(te[features], te['AQI'])], verbose=False)
    p   = model.predict(te[features])
    met = {'RMSE': round(float(np.sqrt(mean_squared_error(te['AQI'], p))),2),
           'MAE':  round(float(mean_absolute_error(te['AQI'], p)),2),
           'R2':   round(float(r2_score(te['AQI'], p)),4)}
    return model, features, met, te, p, df2


# ================================================================
#  ANOMALY DETECTION
# ================================================================
@st.cache_data(show_spinner="Running anomaly detection...")
def detect_anomalies(df):
    af = ['PM2.5','PM10','NO2','CO','SO2','O3','NH3','Month','DayOfWeek','City_encoded','Season_encoded']
    ft = [f for f in af if f in df.columns]
    iso = IsolationForest(contamination=0.05, random_state=42)
    df  = df.copy()
    df['Anomaly'] = iso.fit_predict(df[ft])
    df['Anomaly'] = df['Anomaly'].map({1:'Normal', -1:'Anomaly'})
    return df


# ================================================================
#  STARTUP
# ================================================================
df              = load_data()
df_anom         = detect_anomalies(df)
model, features, metrics, test_df, preds, df_feat = train_model(df)
db, mongo_ok    = get_mongo()
cities          = sorted(df['City'].unique())
seasons         = {0:'Winter',1:'Spring',2:'Summer',3:'Monsoon'}
SEASON_ORDER    = ['Winter','Spring','Summer','Monsoon']


# ================================================================
#  SIDEBAR
# ================================================================
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:20px 0 12px;">
        <div style="font-family:'Inter',sans-serif;font-size:1.5rem;
                    font-weight:700;color:#1565c0;letter-spacing:2px;">
            🌿 AQI MONITOR
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")

    page = st.radio("Navigation", label_visibility="collapsed", options=[
        "🏠  Overview",
        "📊  City Analysis",
        "🗺️  Hotspot Map",
        "⚠️  Anomaly Detection",
        "🎯  AQI Predictor",
        "🏙️  Compare Cities",
        "📡  Live AQI (data.gov.in)",
    ])

    st.markdown("---")
    selected_city = st.selectbox(
        "🏙️ Active City", cities,
        index=cities.index('Delhi') if 'Delhi' in cities else 0,
        key="global_city"
    )
    st.markdown("""<div style="font-size:0.72rem;color:#000000;margin-top:-8px;margin-bottom:8px;">
        ↑ Changes all pages</div>""", unsafe_allow_html=True)

    date_range = st.date_input("📅 Date Range", [df['Date'].min(), df['Date'].max()])

    

    


# ================================================================
#  PAGE 1 — OVERVIEW
# ================================================================
if page == "🏠  Overview":
    banner("Air Quality Dashboard",
           "Forecasting across Indian cities · Historical data 2015–2020")

    avg   = df['AQI'].mean()
    cat,_,_ = aqi_category(avg)
    worst = df.groupby('City')['AQI'].mean().idxmax()
    best  = df.groupby('City')['AQI'].mean().idxmin()
    most_poll = df.groupby('City')['AQI'].mean()

    c1,c2,c3,c4,c5 = st.columns(5)
    with c1: st.metric("📁 Total Records",  f"{len(df):,}")
    with c2: st.metric("🏙️ Cities",         df['City'].nunique())
    with c3: st.metric("📊 Overall Avg AQI",f"{avg:.0f}", cat)
    with c4: st.metric("🔴 Most Polluted",  worst)
    with c5: st.metric("🟢 Cleanest City",  best)

    city_avg_val   = df[df['City']==selected_city]['AQI'].mean()
    cat2,clr2,bg2  = aqi_category(city_avg_val)
    st.markdown(f"""
    <div class="aqi-card" style="background:{bg2};border-color:{clr2};">
        <div class="aqi-city">Historical Avg — <b>{selected_city}</b> (2015–2020)</div>
        <div class="aqi-num" style="color:{clr2}">{city_avg_val:.0f}</div>
        <div class="aqi-cat" style="color:{clr2}">{cat2}</div>
    </div>""", unsafe_allow_html=True)

    sec("Average AQI by City — Ranked")
    city_aqi = df.groupby('City')['AQI'].mean().sort_values(ascending=False)
    fig, ax  = plt.subplots(figsize=(16,5))
    chart_style(fig,[ax])
    bars = ax.bar(city_aqi.index, city_aqi.values,
                  color=[aqi_color(v) for v in city_aqi.values],
                  edgecolor='#ffffff', linewidth=0.8, zorder=3)
    for bar, cn in zip(bars, city_aqi.index):
        if cn == selected_city:
            bar.set_edgecolor('#ffffff')
            bar.set_linewidth(2.5)
    for bar, val in zip(bars, city_aqi.values):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1.5,
                f'{val:.0f}', ha='center', va='bottom', fontsize=7.5, color='#57534e', fontweight='bold')
    ax.axhline(200, color='#f0883e', linestyle='--', linewidth=1.2, alpha=0.7, label='Poor (200)')
    ax.axhline(100, color='#e3b341', linestyle='--', linewidth=1.2, alpha=0.7, label='Moderate (100)')
    ax.set_xticklabels(city_aqi.index, rotation=40, ha='right', fontsize=9)
    ax.set_ylabel('Average AQI')
    ax.set_title(f'Average AQI by City — {selected_city} highlighted with white border')
    ax.legend(facecolor='#ffffff', edgecolor='#e7e5e4')
    plt.tight_layout(); st.pyplot(fig); plt.close()

    c1, c2 = st.columns(2)
    with c1:
        sec("Monthly AQI Trend — All Cities")
        monthly = df.groupby(df['Date'].dt.to_period('M'))['AQI'].mean()
        monthly.index = monthly.index.to_timestamp()
        fig2, ax2 = plt.subplots(figsize=(8,4))
        chart_style(fig2,[ax2])
        ax2.plot(monthly.index, monthly.values, color='#1565c0', linewidth=2)
        ax2.fill_between(monthly.index, monthly.values, alpha=0.1, color='#1565c0')
        ax2.set_ylabel('Avg AQI')
        ax2.set_title('Monthly Average AQI — All Cities')
        plt.tight_layout(); st.pyplot(fig2); plt.close()
    with c2:
        sec("AQI Category Distribution")
        df['AQI_Cat'] = df['AQI'].apply(lambda x: aqi_category(x)[0])
        cc    = df['AQI_Cat'].value_counts()
        order = ['Good','Satisfactory','Moderate','Poor','Very Poor','Severe']
        cc    = cc.reindex([c for c in order if c in cc.index])
        clrs  = [aqi_color({'Good':25,'Satisfactory':75,'Moderate':150,
                            'Poor':250,'Very Poor':350,'Severe':450}[c]) for c in cc.index]
        fig3, ax3 = plt.subplots(figsize=(6,4))
        fig3.patch.set_facecolor('#0d1117')
        ax3.set_facecolor('#ffffff')
        wedges,texts,autotexts = ax3.pie(
            cc.values, labels=cc.index, colors=clrs,
            autopct='%1.1f%%', startangle=140, pctdistance=0.82,
            wedgeprops=dict(edgecolor='#ffffff', linewidth=2))
        for t in texts:     t.set_color('#57534e'); t.set_fontsize(9)
        for t in autotexts: t.set_color('#ffffff'); t.set_fontsize(8); t.set_fontweight('bold')
        ax3.set_title('AQI Category Split', color='#1c1917')
        plt.tight_layout(); st.pyplot(fig3); plt.close()

    sec("AQI Reference Scale")
    refs = [("🟢 Good","0–50","#1565c0"),("🟢 Satisfactory","51–100","#43a047"),
            ("🟡 Moderate","101–200","#e3b341"),("🟠 Poor","201–300","#f0883e"),
            ("🔴 Very Poor","301–400","#f85149"),("🟣 Severe","401–500","#bc8cff")]
    rc = st.columns(6)
    for col,(cat_n,rng,clr) in zip(rc,refs):
        with col:
            st.markdown(f"""
            <div style="background:{clr}22;border:2px solid {clr};border-radius:10px;
                        padding:12px 6px;text-align:center;">
                <div style="color:{clr};font-family:'Inter',sans-serif;
                            font-weight:700;font-size:0.88rem">{cat_n}</div>
                <div style="color:{clr};font-size:0.75rem;opacity:0.85">{rng}</div>
            </div>""", unsafe_allow_html=True)


# ================================================================
#  PAGE 2 — CITY ANALYSIS
# ================================================================
elif page == "📊  City Analysis":
    banner(f"City Analysis — {selected_city}",
           "Detailed AQI trends, seasonal patterns, and pollutant breakdown")

    df_city = df[df['City']==selected_city].copy()
    if len(date_range)==2:
        df_city = df_city[(df_city['Date']>=pd.Timestamp(date_range[0])) &
                          (df_city['Date']<=pd.Timestamp(date_range[1]))]
    if df_city.empty:
        st.warning("No data for selected date range."); st.stop()

    avg,cat,clr,bg = df_city['AQI'].mean(), *aqi_category(df_city['AQI'].mean())
    c1,c2,c3,c4,c5 = st.columns(5)
    with c1: st.metric("📊 Avg AQI",  f"{avg:.0f}")
    with c2: st.metric("🏷️ Category", cat)
    with c3: st.metric("⬆️ Max AQI",  f"{df_city['AQI'].max():.0f}")
    with c4: st.metric("⬇️ Min AQI",  f"{df_city['AQI'].min():.0f}")
    with c5: st.metric("📋 Days",     len(df_city))

    st.download_button(f"⬇️ Export {selected_city} CSV",
                       df_city.to_csv(index=False), f"{selected_city}_aqi.csv","text/csv")

    sec("Daily AQI Timeline")
    fig,ax = plt.subplots(figsize=(14,4))
    chart_style(fig,[ax])
    ax.plot(df_city['Date'], df_city['AQI'], color='#1565c0', linewidth=1.3, alpha=0.9)
    ax.fill_between(df_city['Date'], df_city['AQI'], alpha=0.08, color='#1565c0')
    ax.axhline(200, color='#f0883e', linestyle='--', alpha=0.6, linewidth=1.3, label='Poor')
    ax.axhline(100, color='#e3b341', linestyle='--', alpha=0.6, linewidth=1.0, label='Moderate')
    ax.set_ylabel('AQI'); ax.set_title(f'Daily AQI — {selected_city}')
    ax.legend(facecolor='#ffffff', edgecolor='#e7e5e4')
    plt.tight_layout(); st.pyplot(fig); plt.close()

    c1,c2 = st.columns(2)
    with c1:
        sec("Seasonal AQI Pattern")
        df_city['Season'] = df_city['Season_encoded'].map(seasons)
        s_avg = df_city.groupby('Season')['AQI'].mean().reindex(SEASON_ORDER)
        fig2,ax2 = plt.subplots(figsize=(6,4))
        chart_style(fig2,[ax2])
        ax2.bar(s_avg.index, s_avg.values,
                color=[aqi_color(v) for v in s_avg.values],
                edgecolor='#ffffff', linewidth=0.8)
        for i,(x2,y2) in enumerate(zip(s_avg.index, s_avg.values)):
            ax2.text(i, y2+1, f'{y2:.0f}', ha='center', fontsize=9, color='#57534e', fontweight='bold')
        ax2.set_ylabel('Avg AQI'); ax2.set_title('Seasonal Pattern')
        plt.tight_layout(); st.pyplot(fig2); plt.close()
    with c2:
        sec("Pollutant Correlation Heatmap")
        pc = [p for p in ['PM2.5','PM10','NO2','SO2','CO','O3','NH3','AQI'] if p in df_city.columns]
        corr = df_city[pc].corr()
        fig3,ax3 = plt.subplots(figsize=(6,5))
        fig3.patch.set_facecolor('#0d1117')
        sns.heatmap(corr, annot=True, fmt='.2f', cmap='YlOrRd',
                    linewidths=0.5, ax=ax3, annot_kws={'size':8,'color':'#e6edf3'},
                    cbar_kws={'shrink':0.8})
        ax3.set_facecolor('#f8faf8')
        ax3.tick_params(colors='#57534e')
        ax3.set_title('Pollutant Correlation', color='#1c1917')
        plt.tight_layout(); st.pyplot(fig3); plt.close()

    sec("Average Pollutant Levels vs Safe Limits")
    pc2 = [p for p in ['PM2.5','PM10','NO2','SO2','CO','O3','NH3'] if p in df_city.columns]
    avg_p  = df_city[pc2].mean()
    safe_l = {'PM2.5':60,'PM10':100,'NO2':80,'SO2':80,'CO':2,'O3':100,'NH3':400}
    clrs4  = ['#f85149' if avg_p[p]>safe_l.get(p,9999) else '#1565c0' for p in pc2]
    fig4,ax4 = plt.subplots(figsize=(10,3.5))
    chart_style(fig4,[ax4])
    ax4.bar(pc2, avg_p.values, color=clrs4, edgecolor='#ffffff', linewidth=0.8, label='Avg Level')
    ax4.bar(pc2, [safe_l.get(p,0) for p in pc2], color='#30363d',
            edgecolor='#ffffff', linewidth=0.8, alpha=0.4, label='Safe Limit')
    ax4.set_ylabel('Avg Concentration'); ax4.set_title(f'Pollutant Levels — {selected_city}')
    ax4.legend(facecolor='#ffffff', edgecolor='#e7e5e4')
    plt.tight_layout(); st.pyplot(fig4); plt.close()




# ================================================================
#  PAGE 4 — HOTSPOT MAP
# ================================================================
elif page == "🗺️  Hotspot Map":
    banner("AQI Hotspot Map — India",
           "Interactive pollution map · Circle size = pollution level · Click any city")

    ca = df.groupby('City')['AQI'].mean().reset_index()
    ca.columns = ['City','Avg_AQI']
    m  = folium.Map(location=[22.5,82.0], zoom_start=5, tiles='CartoDB dark_matter')

    for _,row in ca.iterrows():
        city = row['City']; aqi = row['Avg_AQI']
        if city not in CITY_COORDS: continue
        lat,lon = CITY_COORDS[city]
        cat,clr,_ = aqi_category(aqi)
        is_sel = (city == selected_city)
        folium.CircleMarker(
            location=[lat,lon],
            radius=max(10, min(30, aqi/12)),
            color='#ffffff' if is_sel else clr,
            fill=True, fill_color=clr, fill_opacity=0.75,
            weight=4 if is_sel else 1.5,
            popup=folium.Popup(
                f"<div style='font-family:sans-serif;text-align:center;padding:8px;min-width:140px'>"
                f"<b style='font-size:1rem'>{city}</b><br>"
                f"<span style='font-size:1.8rem;font-weight:bold;color:{clr}'>{aqi:.0f}</span><br>"
                f"<b style='color:{clr}'>{cat}</b></div>", max_width=200),
            tooltip=f"{'★ ' if is_sel else ''}{city}: AQI {aqi:.0f} ({cat})"
        ).add_to(m)

    hd = [[CITY_COORDS[r['City']][0], CITY_COORDS[r['City']][1], r['Avg_AQI']]
          for _,r in ca.iterrows() if r['City'] in CITY_COORDS]
    HeatMap(hd, radius=45, blur=30, min_opacity=0.3).add_to(m)

    sec(f"Interactive Map — {selected_city} marked with white border")
    st_folium(m, width=None, height=540)

    sec("City × Month Heatmap — Top 12 Most Polluted")
    top12 = ca.nlargest(12,'Avg_AQI')['City'].tolist()
    piv   = df[df['City'].isin(top12)].pivot_table(
        values='AQI', index='City', columns='Month', aggfunc='mean')
    piv.columns = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
    fig,ax = plt.subplots(figsize=(15,6))
    fig.patch.set_facecolor('#0d1117')
    sns.heatmap(piv, annot=True, fmt='.0f', cmap='YlOrRd',
                linewidths=0.3, linecolor='#0d1117', ax=ax,
                annot_kws={'size':9,'weight':'bold'},
                cbar_kws={'label':'AQI'})
    ax.tick_params(colors='#8b949e')
    ax.set_facecolor('#0d1117')
    ax.set_title('Monthly Average AQI — Top 12 Polluted Cities', color='#e6edf3', fontsize=13)
    ax.set_xlabel(''); ax.set_ylabel('')
    plt.tight_layout(); st.pyplot(fig); plt.close()


# ================================================================
#  PAGE 5 — ANOMALY DETECTION
# ================================================================
elif page == "⚠️  Anomaly Detection":
    banner(f"Anomaly Detection — {selected_city}",
           "Isolation Forest detects abnormal pollution spikes — Diwali, stubble burning & more")

    dc = df_anom[df_anom['City']==selected_city]
    an = dc[dc['Anomaly']=='Anomaly']
    nr = dc[dc['Anomaly']=='Normal']

    c1,c2,c3,c4 = st.columns(4)
    with c1: st.metric("📋 Total Records", len(dc))
    with c2: st.metric("⚠️ Anomalies",     len(an))
    with c3: st.metric("✅ Normal Days",    len(nr))
    with c4: st.metric("📊 Anomaly Rate",  f"{len(an)/len(dc)*100:.1f}%")

    sec("Anomaly Timeline")
    fig,ax = plt.subplots(figsize=(14,4))
    chart_style(fig,[ax])
    ax.scatter(nr['Date'], nr['AQI'], c='#30363d', s=8, alpha=0.6, label='Normal', zorder=3)
    ax.scatter(an['Date'], an['AQI'], c='#f85149', s=50, alpha=0.9, label='Anomaly',
               zorder=5, edgecolors='#ffa198', linewidth=0.8)
    ax.axhline(dc['AQI'].mean(), color='#1565c0', linestyle='--', linewidth=1, alpha=0.7,
               label=f"Mean AQI ({dc['AQI'].mean():.0f})")
    ax.set_ylabel('AQI'); ax.set_title(f'Anomaly Detection — {selected_city}')
    ax.legend(facecolor='#ffffff', edgecolor='#e7e5e4')
    plt.tight_layout(); st.pyplot(fig); plt.close()

    c1,c2 = st.columns([1,1])
    with c1:
        sec("Top 15 Anomaly Events")
        top = an[['Date','AQI']].sort_values('AQI',ascending=False).head(15).copy()
        top['Date']         = top['Date'].dt.strftime('%Y-%m-%d')
        top['AQI']          = top['AQI'].round(1)
        top['Category']     = top['AQI'].apply(lambda x: aqi_category(x)[0])
        top['Likely Cause'] = top['Date'].apply(
            lambda d: '🎆 Diwali'  if d[5:7] in ['10','11'] else
                      '🌾 Harvest' if d[5:7] in ['09','10'] else
                      '🌬️ Winter'  if d[5:7] in ['12','01','02'] else '🔥 Other')
        st.dataframe(top.reset_index(drop=True), use_container_width=True, hide_index=True)
    with c2:
        sec("Anomaly Count by City")
        ac = df_anom[df_anom['Anomaly']=='Anomaly'].groupby('City').size().sort_values(ascending=True)
        fig2,ax2 = plt.subplots(figsize=(6,6))
        chart_style(fig2,[ax2])
        clrs2 = ['#f85149' if c==selected_city else '#1565c0' for c in ac.index]
        ax2.barh(ac.index, ac.values, color=clrs2, edgecolor='#ffffff', linewidth=0.5)
        for i,v in enumerate(ac.values):
            ax2.text(v+0.2, i, str(v), va='center', fontsize=9, color='#c9d1d9')
        ax2.set_xlabel('Number of Anomalies')
        ax2.set_title('Anomaly Events by City')
        plt.tight_layout(); st.pyplot(fig2); plt.close()





# ================================================================
#  PAGE 7 — AQI PREDICTOR
# ================================================================
elif page == "🎯  AQI Predictor":
    banner("AQI Predictor",
           "Enter pollutant concentrations → instant India CPCB AQI prediction")

    refs = [("Good","0–50","#1565c0"),("Satisfactory","51–100","#43a047"),
            ("Moderate","101–200","#e3b341"),("Poor","201–300","#f0883e"),
            ("Very Poor","301–400","#f85149"),("Severe","401–500","#bc8cff")]
    rc = st.columns(6)
    for col,(cat_n,rng,clr) in zip(rc,refs):
        with col:
            st.markdown(f"""
            <div style="background:{clr}22;border:2px solid {clr};border-radius:10px;
                        padding:12px 6px;text-align:center;margin-bottom:8px;">
                <div style="color:{clr};font-family:'Inter',sans-serif;
                            font-weight:700;font-size:0.88rem">{cat_n}</div>
                <div style="color:{clr};font-size:0.75rem;opacity:0.85">{rng}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    with st.form("pred_form"):
        st.markdown("#### 💨 Particulate Matter")
        c1,c2 = st.columns(2)
        with c1: pm25 = st.number_input("PM2.5 µg/m³  (Safe: < 60)",  0.0,1000.0,60.0,0.1)
        with c2: pm10 = st.number_input("PM10 µg/m³   (Safe: < 100)", 0.0,1000.0,100.0,0.1)
        st.markdown("#### 🧪 Gaseous Pollutants")
        c3,c4,c5 = st.columns(3)
        with c3:
            no2 = st.number_input("NO2 µg/m³  (Safe: < 80)",  0.0,500.0,40.0,0.1)
            so2 = st.number_input("SO2 µg/m³  (Safe: < 80)",  0.0,500.0,20.0,0.1)
        with c4:
            co  = st.number_input("CO mg/m³   (Safe: < 2)",   0.0,50.0,1.0,0.01)
            o3  = st.number_input("O3 µg/m³   (Safe: < 100)", 0.0,500.0,40.0,0.1)
        with c5:
            nh3 = st.number_input("NH3 µg/m³  (Safe: < 400)", 0.0,500.0,10.0,0.1)
            st.markdown(" ")
        st.markdown("#### 📍 Location & Time")
        c6,c7,c8 = st.columns(3)
        with c6:
            ic = st.selectbox("City", sorted(df['City'].unique()),
                              index=list(sorted(df['City'].unique())).index(selected_city)
                              if selected_city in df['City'].unique() else 0)
        with c7:
            im = st.selectbox("Month", range(1,13),
                              format_func=lambda x:['Jan','Feb','Mar','Apr','May','Jun',
                              'Jul','Aug','Sep','Oct','Nov','Dec'][x-1])
        with c8:
            iw = st.selectbox("Day", range(7),
                              format_func=lambda x:['Mon','Tue','Wed','Thu','Fri','Sat','Sun'][x])
        sub = st.form_submit_button("🔍  Predict AQI", use_container_width=True)

    if sub:
        ce  = int(df[df['City']==ic]['City_encoded'].iloc[0])
        se  = {12:0,1:0,2:0,3:1,4:1,5:1,6:2,7:2,8:2,9:3,10:3,11:3}[im]
        iv  = {'PM2.5':pm25,'PM10':pm10,'NO2':no2,'CO':co,'SO2':so2,'O3':o3,'NH3':nh3,
               'Month':im,'DayOfWeek':iw,'Year':2024,'City_encoded':ce,'Season_encoded':se}
        cm  = df[df['City']==ic].median(numeric_only=True)
        for f in features:
            if f not in iv: iv[f] = float(cm.get(f,0))
        idf  = pd.DataFrame([[iv[f] for f in features]], columns=features)
        pred = max(0, round(float(model.predict(idf)[0]),1))
        cat,clr,bg = aqi_category(pred)

        cpcb_aqi = india_aqi_from_conc(pm25=pm25,pm10=pm10,no2=no2,so2=so2,co=co,o3=o3,nh3=nh3)

        col1,col2 = st.columns(2)
        with col1:
            st.markdown(f"""
            <div class="aqi-card" style="background:{bg};border-color:{clr};">
                <div class="aqi-city">🤖 ML Model Prediction — <b>{ic}</b></div>
                <div class="aqi-num" style="color:{clr}">{pred:.0f}</div>
                <div class="aqi-cat" style="color:{clr}">{cat}</div>
            </div>""", unsafe_allow_html=True)
        with col2:
            if cpcb_aqi:
                cat2,clr2,bg2 = aqi_category(cpcb_aqi)
                st.markdown(f"""
                <div class="aqi-card" style="background:{bg2};border-color:{clr2};">
                    <div class="aqi-city">📐 CPCB Formula Calculation</div>
                    <div class="aqi-num" style="color:{clr2}">{cpcb_aqi}</div>
                    <div class="aqi-cat" style="color:{clr2}">{cat2}</div>
                </div>""", unsafe_allow_html=True)
            else:
                st.info("CPCB formula needs at least one valid pollutant value.")

        adv = {
            'Good':        "✅ Air is clean. Enjoy outdoor activities freely.",
            'Satisfactory':"🟢 Satisfactory. Sensitive groups should take minor precautions.",
            'Moderate':    "🟡 Moderate. Reduce prolonged outdoor exposure.",
            'Poor':        "🟠 Poor. Wear N95 mask. Avoid outdoor activity.",
            'Very Poor':   "🔴 Very Poor! Stay indoors. Keep windows closed.",
            'Severe':      "🟣 SEVERE EMERGENCY — Use air purifiers. Do not go outside.",
        }
        if cat in ['Poor','Very Poor','Severe']:
            st.error(adv.get(cat,''))
        else:
            st.success(adv.get(cat,''))


# ================================================================
#  PAGE 8 — COMPARE CITIES
# ================================================================
elif page == "🏙️  Compare Cities":
    banner("Compare Cities",
           "Side-by-side AQI comparison, trend overlays, and pollutant breakdown")

    sec("Select Cities to Compare")
    compare_cities = st.multiselect(
        "Choose 2–5 cities", cities,
        default=[cities[0], cities[1]] if len(cities)>=2 else cities
    )
    if len(compare_cities) < 2:
        st.info("Please select at least 2 cities."); st.stop()

    sec("Average AQI Comparison")
    avg_comp = df[df['City'].isin(compare_cities)].groupby('City')['AQI'].mean()
    c_cols = st.columns(len(compare_cities))
    for col,city in zip(c_cols, compare_cities):
        v = avg_comp.get(city, 0)
        cat,clr,_ = aqi_category(v)
        with col:
            st.markdown(f"""
            <div style="background:#161b22;border:2px solid {clr};border-radius:14px;
                        padding:20px 10px;text-align:center;margin-bottom:8px;">
                <div style="font-size:0.8rem;color:#8b949e;margin-bottom:6px;">{city}</div>
                <div style="font-family:'Inter',sans-serif;font-size:2.8rem;
                            font-weight:700;color:{clr};line-height:1">{v:.0f}</div>
                <div style="font-size:0.75rem;font-weight:600;color:{clr};margin-top:4px">{cat}</div>
            </div>""", unsafe_allow_html=True)

    sec("AQI Trend Overlay")
    fig,ax = plt.subplots(figsize=(14,5))
    chart_style(fig,[ax])
    palette = ['#059669','#3b82f6','#f59e0b','#ea580c','#8b5cf6','#ef4444']
    for i,city in enumerate(compare_cities):
        cdata = df[df['City']==city].copy()
        monthly = cdata.groupby(cdata['Date'].dt.to_period('M'))['AQI'].mean()
        monthly.index = monthly.index.to_timestamp()
        ax.plot(monthly.index, monthly.values, linewidth=2, label=city,
                color=palette[i % len(palette)], alpha=0.9)
    ax.set_ylabel('Monthly Avg AQI')
    ax.set_title('AQI Trend Comparison — Monthly Average')
    ax.legend(facecolor='#ffffff', edgecolor='#e7e5e4')
    plt.tight_layout(); st.pyplot(fig); plt.close()

    sec("Pollutant Level Radar")
    pc_list = ['PM2.5','PM10','NO2','SO2','O3','NH3']
    pc_avail = [p for p in pc_list if p in df.columns]
    comp_polls = df[df['City'].isin(compare_cities)].groupby('City')[pc_avail].mean()
    fig2,ax2 = plt.subplots(figsize=(10,4))
    chart_style(fig2,[ax2])
    x_pos = range(len(pc_avail))
    bar_w = 0.8 / len(compare_cities)
    for i,city in enumerate(compare_cities):
        vals = [comp_polls.loc[city,p] if city in comp_polls.index else 0 for p in pc_avail]
        offset = (i - len(compare_cities)/2 + 0.5) * bar_w
        ax2.bar([x+offset for x in x_pos], vals, bar_w*0.9,
                label=city, color=palette[i%len(palette)], edgecolor='#ffffff', linewidth=0.5, alpha=0.85)
    ax2.set_xticks(list(x_pos))
    ax2.set_xticklabels(pc_avail)
    ax2.set_ylabel('Avg Concentration')
    ax2.set_title('Pollutant Level Comparison')
    ax2.legend(facecolor='#ffffff', edgecolor='#e7e5e4')
    plt.tight_layout(); st.pyplot(fig2); plt.close()


# ================================================================
#  PAGE 9 — LIVE AQI (data.gov.in)
# ================================================================
elif page == "📡  Live AQI (data.gov.in)":
    banner("Live AQI — data.gov.in",
           "Real-time AQI from Indian Government CPCB monitoring stations")

    
    tab1, tab2 = st.tabs(["🌍 All Stations", "🏙️ Filter by City/State"])

    # ── Tab 1: All Stations ──────────────────────────────────────
    with tab1:
        col1, col2 = st.columns([3,1])
        with col2:
            if st.button("🔄 Refresh Live Data"):
                fetch_govdata_all.clear()
                st.rerun()
            pollutant_filter = st.selectbox(
                "Filter by Pollutant",
                ["All","PM2.5","PM10","NO2","SO2","CO","OZONE","NH3"],
                key="pf_all"
            )

        with st.spinner("Fetching live data from data.gov.in..."):
            raw_df, status = fetch_govdata_all()

        if status != "ok":
            st.markdown(f'<div class="err-box">❌ API Error: {status}</div>', unsafe_allow_html=True)
            st.stop()

        live_df = parse_live_df(raw_df)
        if live_df.empty:
            st.warning("No data returned. The API may be down or your key may need renewal.")
            st.stop()

        # Apply pollutant filter
        if pollutant_filter != "All" and 'pollutant_id' in live_df.columns:
            live_df = live_df[live_df['pollutant_id'].str.upper().str.contains(pollutant_filter, na=False)]

        # Compute proper AQI using CPCB formula
        st.markdown("<br>", unsafe_allow_html=True)
        with st.spinner("Computing AQI from pollutant concentrations..."):
            aqi_station_df = compute_aqi_from_live_df(live_df)

        cities_count = live_df['city'].nunique() if 'city' in live_df.columns else 0
        states_count = live_df['state'].nunique() if 'state' in live_df.columns else 0
        total_stations = aqi_station_df['station'].nunique() if (
            not aqi_station_df.empty and 'station' in aqi_station_df.columns) else len(live_df)

        # Overall AQI = average of per-station AQI values (proper!)
        if not aqi_station_df.empty and 'AQI' in aqi_station_df.columns:
            valid_aqi = aqi_station_df['AQI'].dropna()
            avg_aqi_live = valid_aqi.mean() if len(valid_aqi) > 0 else None
        else:
            avg_aqi_live = None

        c1,c2,c3,c4 = st.columns(4)
        with c1: st.metric("📡 Stations (with AQI)", total_stations)
        with c2: st.metric("🏙️ Cities Covered", cities_count)
        with c3: st.metric("🗺️ States", states_count)
        with c4:
            if avg_aqi_live and not np.isnan(avg_aqi_live):
                cat,_,_ = aqi_category(avg_aqi_live)
                st.metric("📊 Avg AQI (All India)", f"{avg_aqi_live:.0f}", cat)

        # Big AQI card summary
        if avg_aqi_live and not np.isnan(avg_aqi_live):
            cat_all, clr_all, bg_all = aqi_category(avg_aqi_live)
            st.markdown(f"""
            <div class="aqi-card" style="background:{bg_all};border-color:{clr_all};max-width:420px;margin:16px auto;">
                <div class="aqi-city">🇮🇳 All India Live Average — {len(valid_aqi)} stations</div>
                <div class="aqi-num" style="color:{clr_all}">{avg_aqi_live:.0f}</div>
                <div class="aqi-cat" style="color:{clr_all}">{cat_all}</div>
                <div style="font-size:0.78rem;color:{clr_all};opacity:0.7;margin-top:8px;">
                    Computed via India CPCB breakpoint formula (PM2.5, PM10, NO2, SO2, CO, O3, NH3)
                </div>
            </div>""", unsafe_allow_html=True)

        # Per-city average AQI chart (now uses real AQI, not raw concentration)
        if not aqi_station_df.empty and 'city' in aqi_station_df.columns and 'AQI' in aqi_station_df.columns:
            sec("AQI by City — Live Overview (CPCB Formula)")
            city_live = (aqi_station_df.dropna(subset=['AQI'])
                         .groupby('city')['AQI']
                         .mean()
                         .sort_values(ascending=False)
                         .head(30))

            fig,ax = plt.subplots(figsize=(16,5))
            chart_style(fig,[ax])
            bars = ax.bar(city_live.index, city_live.values,
                          color=[aqi_color(v) for v in city_live.values],
                          edgecolor='#ffffff', linewidth=0.8, zorder=3)
            for bar,val in zip(bars, city_live.values):
                ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1,
                        f'{val:.0f}', ha='center', va='bottom', fontsize=7.5,
                        color='#57534e', fontweight='bold')
            ax.set_xticklabels(city_live.index, rotation=45, ha='right', fontsize=8)
            ax.set_ylabel('AQI (India CPCB Scale)')
            ax.set_title('Live AQI by City — Top 30 (data.gov.in, CPCB formula applied)')
            ax.axhline(200, color='#f0883e', linestyle='--', linewidth=1.2, alpha=0.7, label='Poor (200)')
            ax.axhline(100, color='#e3b341', linestyle='--', linewidth=1.2, alpha=0.7, label='Moderate (100)')
            ax.legend(facecolor='#ffffff', edgecolor='#e7e5e4')
            plt.tight_layout(); st.pyplot(fig); plt.close()

            # AUTO-SAVE to MongoDB every fetch
            if mongo_ok:
                n = save_live_batch(db, live_df)
                st.markdown(f'<div class="db-box">🗄️ <b>Auto-saved to MongoDB:</b> {n} records → <b>{COLL_LIVE}</b></div>',
                            unsafe_allow_html=True)

        sec("Station-level AQI Table (with computed AQI)")
        if not aqi_station_df.empty:
            # Colour-code AQI column
            st.dataframe(aqi_station_df, use_container_width=True, hide_index=True)
            st.download_button("⬇️ Download Station AQI Data",
                               aqi_station_df.to_csv(index=False),
                               "live_aqi_stations.csv","text/csv")
        else:
            st.warning("Could not compute AQI — no matching pollutant columns found.")

        with st.expander("📋 View Raw API Data (pollutant concentrations)"):
            st.dataframe(live_df, use_container_width=True, hide_index=True)
            st.download_button("⬇️ Download Raw API Data",
                               live_df.to_csv(index=False),
                               "live_aqi_raw.csv","text/csv")

    # ── Tab 2: Filter by City/State ──────────────────────────────
    with tab2:
        sec("Filter by City")
        # Build city list from live data if available, else use a broad known list
        _known_cities = [
            "Agra","Ahmedabad","Aizawl","Amaravati","Amritsar","Aurangabad",
            "Bengaluru","Bhopal","Bhubaneswar","Brajrajnagar","Chandigarh",
            "Chennai","Coimbatore","Dehradun","Delhi","Dhanbad","Ernakulam",
            "Faridabad","Ghaziabad","Greater Noida","Gurugram","Guwahati",
            "Hapur","Howrah","Hubli","Hyderabad","Indore","Jaipur","Jamshedpur",
            "Jodhpur","Kanpur","Kochi","Kolkata","Kozhikode","Lucknow",
            "Madurai","Mangaluru","Meerut","Moradabad","Mumbai","Muzaffarpur",
            "Mysuru","Nagpur","Noida","Patna","Pune","Raipur","Ranchi",
            "Shillong","Srinagar","Surat","Talcher","Thiruvananthapuram",
            "Udaipur","Varanasi","Visakhapatnam",
        ]
        col1, col2 = st.columns([3,1])
        with col1:
            city_search = st.selectbox(
                "Select city",
                options=[""] + sorted(_known_cities),
                index=0,
                format_func=lambda x: "— Choose a city —" if x == "" else x,
                key="live_city_select"
            )
        with col2:
            st.markdown("<br>", unsafe_allow_html=True)
            search_btn = st.button("🔍 Fetch City Data")

        if search_btn and city_search:
            with st.spinner(f"Fetching data for {city_search}..."):
                city_raw, city_status = fetch_govdata_city(city_search.strip(), limit=500)

            if city_status != "ok":
                st.markdown(f'<div class="err-box">❌ {city_status}</div>', unsafe_allow_html=True)
            else:
                city_parsed = parse_live_df(city_raw)
                if city_parsed.empty:
                    st.warning(f"No data found for '{city_search}'. Try checking spelling.")
                else:
                    st.success(f"✅ Found {len(city_parsed)} records for '{city_search}'")

                    # Compute proper CPCB AQI
                    city_aqi_df = compute_aqi_from_live_df(city_parsed)

                    if not city_aqi_df.empty and 'AQI' in city_aqi_df.columns:
                        valid = city_aqi_df['AQI'].dropna()
                        if len(valid) > 0:
                            avg_val  = valid.mean()
                            max_val  = valid.max()
                            min_val  = valid.min()
                            cat,clr,bg = aqi_category(avg_val)

                            # Summary metrics
                            mc1,mc2,mc3 = st.columns(3)
                            with mc1: st.metric("📊 Avg AQI",  f"{avg_val:.0f}", cat)
                            with mc2: st.metric("⬆️ Max AQI",  f"{max_val:.0f}")
                            with mc3: st.metric("⬇️ Min AQI",  f"{min_val:.0f}")

                            # Big AQI card
                            st.markdown(f"""
                            <div class="aqi-card" style="background:{bg};border-color:{clr};">
                                <div class="aqi-city">🏙️ Live AQI — <b>{city_search.title()}</b>
                                    &nbsp;|&nbsp; {len(valid)} station(s)</div>
                                <div class="aqi-num" style="color:{clr}">{avg_val:.0f}</div>
                                <div class="aqi-cat" style="color:{clr}">{cat}</div>
                                <div style="font-size:0.78rem;color:{clr};opacity:0.7;margin-top:8px;">
                                    Computed via India CPCB breakpoint formula — not raw pollutant average
                                </div>
                            </div>""", unsafe_allow_html=True)

                            sec(f"Station-level AQI — {city_search.title()}")
                            st.dataframe(city_aqi_df, use_container_width=True, hide_index=True)
                            st.download_button(f"⬇️ Download {city_search} AQI Data",
                                               city_aqi_df.to_csv(index=False),
                                               f"{city_search}_aqi.csv","text/csv")
                    else:
                        st.warning("Could not compute AQI — API data may not include enough pollutants.")

                    # Pollutant breakdown chart (raw concentrations)
                    if 'pollutant_id' in city_parsed.columns and 'avg' in city_parsed.columns:
                        sec("Pollutant Concentrations (Raw µg/m³)")
                        pb = city_parsed.groupby('pollutant_id')['avg'].mean().sort_values(ascending=False)
                        fig,ax = plt.subplots(figsize=(10,4))
                        chart_style(fig,[ax])
                        ax.bar(pb.index, pb.values,
                               color=['#1565c0','#1976d2','#e3b341','#f0883e','#f85149','#bc8cff','#79c0ff'],
                               edgecolor='#ffffff', linewidth=0.8)
                        for i,(x2,y2) in enumerate(zip(pb.index, pb.values)):
                            ax.text(i, y2+0.5, f'{y2:.1f}', ha='center', fontsize=9,
                                    color='#57534e', fontweight='bold')
                        ax.set_ylabel('Avg Concentration (µg/m³ or mg/m³)')
                        ax.set_title(f'Pollutant Concentrations — {city_search.title()} (these ≠ AQI)')
                        plt.tight_layout(); st.pyplot(fig); plt.close()

                    with st.expander("📋 Raw API data"):
                        st.dataframe(city_parsed, use_container_width=True, hide_index=True)

        else:
            st.markdown("""
            <div class="info-box">
            💡 <b>Tip:</b> Type a city name above and click Fetch.<br>
            Common cities: <code>Delhi</code>, <code>Mumbai</code>, <code>Patna</code>,
            <code>Lucknow</code>, <code>Kolkata</code>, <code>Hyderabad</code>
            </div>
            """, unsafe_allow_html=True)


