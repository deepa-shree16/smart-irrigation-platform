import os
import sys
import json
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from streamlit_folium import st_folium

# Ensure project root is in python path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.data_loader import load_crop_data, load_environment_data, load_fertilizer_data
from src.auth import (
    init_db, register_user, authenticate_user, save_farm,
    get_user_farms, log_prediction_event, get_user_history
)
from src.gis_service import (
    REGIONAL_GIS_DB, estimate_soil_from_coordinates,
    fetch_live_gis_telemetry, create_gis_map
)

# Initialize SQLite database
init_db()

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Raitha Mitra ",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM STYLING (MODERN DASHBOARD CSS)
# ==========================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .raitha-hero {
        background: linear-gradient(135deg, #14532d 0%, #166534 50%, #047857 100%);
        color: white;
        padding: 2.2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 24px rgba(20, 83, 45, 0.22);
    }
    .raitha-badge {
        font-size: 0.85rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: #86efac;
        margin-bottom: 0.5rem;
    }
    .raitha-title {
        font-size: 3rem;
        font-weight: 900;
        letter-spacing: -0.02em;
        line-height: 1.1;
        margin-bottom: 0.4rem;
    }
    .raitha-kannada {
        font-size: 1.35rem;
        font-weight: 600;
        color: #bbf7d0;
        margin-bottom: 1rem;
    }
    .raitha-desc {
        font-size: 1.05rem;
        line-height: 1.6;
        max-width: 880px;
        color: #f0fdf4;
        margin: 0;
    }
    
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1b5e20;
        margin-bottom: 0.2rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #4b6b56;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: #ffffff;
        border-radius: 12px;
        padding: 1.2rem;
        border: 1px solid #e0ede4;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.04);
        margin-bottom: 1rem;
        transition: transform 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(0, 0, 0, 0.08);
    }
    .card-title {
        font-size: 0.82rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #557b60;
        margin-bottom: 0.4rem;
    }
    .card-value {
        font-size: 1.6rem;
        font-weight: 800;
        color: #1b5e20;
    }
    .gis-banner {
        background: linear-gradient(135deg, #064e3b 0%, #047857 50%, #0d9488 100%);
        color: white;
        padding: 1.2rem 1.6rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 14px rgba(6, 78, 59, 0.2);
    }
    .status-badge-on {
        display: inline-block;
        background-color: #dcfce7;
        color: #166534;
        font-weight: 700;
        padding: 0.45rem 1.2rem;
        border-radius: 8px;
        border: 1.5px solid #22c55e;
        font-size: 1.05rem;
        letter-spacing: 0.03em;
    }
    .status-badge-off {
        display: inline-block;
        background-color: #f1f5f9;
        color: #475569;
        font-weight: 700;
        padding: 0.45rem 1.2rem;
        border-radius: 8px;
        border: 1.5px solid #94a3b8;
        font-size: 1.05rem;
        letter-spacing: 0.03em;
    }
    .section-header {
        font-size: 1.25rem;
        font-weight: 700;
        color: #2e7d32;
        border-bottom: 2px solid #e8f5e9;
        padding-bottom: 0.4rem;
        margin-top: 1.2rem;
        margin-bottom: 1rem;
    }
    .telemetry-pill {
        display: inline-block;
        background: #ecfdf5;
        border: 1px solid #a7f3d0;
        color: #065f46;
        padding: 0.3rem 0.8rem;
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.85rem;
        margin-right: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# SESSION STATE INITIALIZATION
# ==========================================
if "user" not in st.session_state:
    st.session_state["user"] = None
if "selected_farm" not in st.session_state:
    st.session_state["selected_farm"] = None
if "live_telemetry" not in st.session_state:
    st.session_state["live_telemetry"] = None

# ==========================================
# MODEL LOADERS (CACHED)
# ==========================================
@st.cache_resource
def load_all_models():
    save_dir = os.path.join(BASE_DIR, "saved_models")
    crop_path = os.path.join(save_dir, "crop_model.joblib")
    env_path = os.path.join(save_dir, "environment_model.joblib")
    fert_path = os.path.join(save_dir, "fertilizer_model.joblib")
    metrics_path = os.path.join(save_dir, "model_metrics.json")
    
    if not (os.path.exists(crop_path) and os.path.exists(env_path) and os.path.exists(fert_path)):
        from train_all_models import train_all
        train_all()
        
    crop_pkg = joblib.load(crop_path)
    env_pkg = joblib.load(env_path)
    fert_pkg = joblib.load(fert_path)
    
    metrics = {}
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            metrics = json.load(f)
            
    return crop_pkg, env_pkg, fert_pkg, metrics

crop_pkg, env_pkg, fert_pkg, model_metrics = load_all_models()

# Agricultural profile metadata (Completely free of emojis)
CROP_INFO = {
    "rice": {"water_need": "High (900-1200 mm)", "soil_ph": "5.5 - 7.0", "duration": "100-150 days", "season": "Kharif", "irrigation_freq": "Continuous flooding or alternate wetting"},
    "maize": {"water_need": "Medium (500-800 mm)", "soil_ph": "5.8 - 7.2", "duration": "90-120 days", "season": "Kharif/Rabi", "irrigation_freq": "Every 7-10 days, critical at silking"},
    "chickpea": {"water_need": "Low (300-400 mm)", "soil_ph": "6.0 - 7.5", "duration": "90-110 days", "season": "Rabi", "irrigation_freq": "1-2 light irrigations, drought tolerant"},
    "kidneybeans": {"water_need": "Medium (400-500 mm)", "soil_ph": "6.0 - 6.8", "duration": "90-120 days", "season": "Kharif", "irrigation_freq": "Frequent shallow irrigations"},
    "pigeonpeas": {"water_need": "Low to Medium (600 mm)", "soil_ph": "6.5 - 7.5", "duration": "150-180 days", "season": "Kharif", "irrigation_freq": "Drought tolerant, irrigate at flowering"},
    "mothbeans": {"water_need": "Very Low (200-300 mm)", "soil_ph": "7.0 - 8.5", "duration": "75-90 days", "season": "Kharif", "irrigation_freq": "Arid crop, minimal watering needed"},
    "mungbean": {"water_need": "Low (350-400 mm)", "soil_ph": "6.2 - 7.2", "duration": "60-70 days", "season": "Zaid/Kharif", "irrigation_freq": "Irrigate at flowering and pod development"},
    "blackgram": {"water_need": "Low (350-400 mm)", "soil_ph": "6.5 - 7.5", "duration": "70-80 days", "season": "Kharif/Rabi", "irrigation_freq": "Light irrigation every 10-14 days"},
    "lentil": {"water_need": "Low (300-350 mm)", "soil_ph": "6.0 - 7.5", "duration": "110-130 days", "season": "Rabi", "irrigation_freq": "Avoid waterlogging; 1-2 irrigations suffice"},
    "pomegranate": {"water_need": "Medium (500-700 mm)", "soil_ph": "6.5 - 7.5", "duration": "Perennial", "season": "Year-round", "irrigation_freq": "Drip irrigation recommended daily/alternate days"},
    "banana": {"water_need": "Very High (1500-2000 mm)", "soil_ph": "6.0 - 7.5", "duration": "11-12 months", "season": "Year-round", "irrigation_freq": "Frequent copious watering; high drip rate"},
    "mango": {"water_need": "Medium (700-1000 mm)", "soil_ph": "5.5 - 7.5", "duration": "Perennial", "season": "Summer", "irrigation_freq": "Deep watering during fruit enlargement"},
    "grapes": {"water_need": "Medium (500-700 mm)", "soil_ph": "6.5 - 8.0", "duration": "Perennial", "season": "Spring/Summer", "irrigation_freq": "Controlled deficit drip irrigation"},
    "watermelon": {"water_need": "Medium (400-600 mm)", "soil_ph": "6.0 - 7.0", "duration": "80-100 days", "season": "Zaid/Summer", "irrigation_freq": "Frequent light irrigations; reduce before harvest"},
    "muskmelon": {"water_need": "Medium (400-500 mm)", "soil_ph": "6.0 - 7.0", "duration": "75-90 days", "season": "Zaid/Summer", "irrigation_freq": "Drip irrigation; withhold near fruit maturity"},
    "apple": {"water_need": "High (1000-1200 mm)", "soil_ph": "5.5 - 6.5", "duration": "Perennial", "season": "Temperate", "irrigation_freq": "Regular watering during dry fruit-bearing spells"},
    "orange": {"water_need": "Medium-High (900-1100 mm)", "soil_ph": "6.0 - 7.5", "duration": "Perennial", "season": "Year-round", "irrigation_freq": "Drip irrigation at 4-7 day intervals"},
    "papaya": {"water_need": "High (1200-1500 mm)", "soil_ph": "6.0 - 6.5", "duration": "Perennial", "season": "Year-round", "irrigation_freq": "Shallow frequent watering; sensitive to standing water"},
    "coconut": {"water_need": "High (1300-2000 mm)", "soil_ph": "5.2 - 8.0", "duration": "Perennial", "season": "Tropical", "irrigation_freq": "40-50 liters/palm/day through basin or drip"},
    "cotton": {"water_need": "Medium (600-900 mm)", "soil_ph": "6.0 - 8.0", "duration": "150-180 days", "season": "Kharif", "irrigation_freq": "Critical during squaring and boll formation"},
    "jute": {"water_need": "High (1000-1200 mm)", "soil_ph": "6.0 - 7.5", "duration": "120-140 days", "season": "Kharif", "irrigation_freq": "High humidity and standing moisture required"},
    "coffee": {"water_need": "High (1200-1800 mm)", "soil_ph": "5.5 - 6.5", "duration": "Perennial", "season": "Shade tropical", "irrigation_freq": "Blossom and backing irrigation in dry season"}
}

FERT_GUIDE = {
    "Urea": {"npk": "46-0-0", "use": "Primary Nitrogen fertilizer; promotes vigorous leaf and vegetative growth.", "timing": "Split doses: basal and top dressing."},
    "DAP": {"npk": "18-46-0", "use": "Di-ammonium Phosphate; high phosphorus for robust root establishment.", "timing": "Apply at sowing/transplanting time."},
    "14-35-14": {"npk": "14-35-14", "use": "Balanced NPK with high phosphate; ideal for flowering & early root vigour.", "timing": "Basal application."},
    "28-28": {"npk": "28-28-0", "use": "Equal high Nitrogen and Phosphorus; excellent for high-demand cereal crops.", "timing": "Vegetative and tillering stages."},
    "17-17-17": {"npk": "17-17-17", "use": "Complete balanced NPK; all-purpose nutrition for fruit and vegetable crops.", "timing": "Throughout growing cycle."},
    "20-20": {"npk": "20-20-0", "use": "Nitrogen-Phosphorus complex; boosts root depth and shoot density.", "timing": "Early vegetative growth."},
    "10-26-26": {"npk": "10-26-26", "use": "High Potassium & Phosphate; enhances grain filling, disease resistance, and fruit sweetness.", "timing": "Flowering and fruiting stage."}
}

# ==========================================
# GATEWAY CHECK: RAITHA MITRA PRE-AUTHENTICATION FRONT PAGE
# ==========================================
if st.session_state["user"] is None:
    # Minimal Sidebar when logged out
    st.sidebar.markdown("### RAITHA MITRA")
    st.sidebar.markdown("**Farmer Access Portal**")
    st.sidebar.info("Sign in or create a farmer account on the main screen to access Raitha Mitra.")
    st.sidebar.markdown("---")
    st.sidebar.caption("System Status: 3 ML Models Operational")

    # Front Complete Page: RAITHA MITRA LANDING & AUTHENTICATION DASHBOARD
    st.markdown("""
    <div class="raitha-hero">
        <div class="raitha-title">RAITHA MITRA</div>
        <div class="raitha-kannada">ರೈತ ಮಿತ್ರ — Smart Irrigation & Soil Nutrient Management Platform</div>
        
    </div>
    """, unsafe_allow_html=True)
    
    # Pre-auth portal tabs
    auth_tab1, auth_tab2, auth_tab3 = st.tabs([
        "Farmer Sign In (Login)",
        "Create Account (New Farmer Registration)",
        "About Raitha Mitra & How It Works"
    ])
    
    with auth_tab1:
        st.markdown("#### Access Raitha Mitra")
        st.write("Enter your credentials to manage your farm's GIS telemetry and autonomous irrigation schedules.")
        
        col_log1, col_log2 = st.columns([1.2, 1])
        with col_log1:
            with st.form("front_login_form"):
                user_input = st.text_input("Username", placeholder="Enter username")
                pass_input = st.text_input("Password", type="password", placeholder="Enter password")
                submit_login = st.form_submit_button("Sign In to Raitha Mitra", use_container_width=True)
                
                if submit_login:
                    if not (user_input and pass_input):
                        st.warning("Please enter both username and password.")
                    else:
                        ok, res = authenticate_user(user_input, pass_input)
                        if ok:
                            st.session_state["user"] = res
                            st.success(f"Authentication successful. Welcome, {res['full_name']}!")
                            st.rerun()
                        else:
                            st.error(res)
                        
        with col_log2:
            st.markdown("""
            <div class="metric-card">
                <div class="card-title">Farmer Login Guide</div>
                <p style="font-size: 0.9rem; color: #334155; line-height: 1.6;">
                    Log in with your registered username and password to access your farm's GIS telemetry, soil records, and automated irrigation controls.
                </p>
                <p style="font-size: 0.88rem; color: #557b60; margin-top: 0.6rem;">
                    New farmer? Click on the <strong>Create Account</strong> tab to register your profile.
                </p>
            </div>
            """, unsafe_allow_html=True)

    with auth_tab2:
        st.markdown("#### Register New Farmer Account")
        st.write("Create a secure profile protected with salted SHA-256 cryptographic password hashing.")
        
        reg_c1, reg_c2 = st.columns(2)
        with reg_c1:
            with st.form("front_register_form"):
                reg_name = st.text_input("Full Farmer Name", placeholder="e.g. Anand Gowda")
                reg_user = st.text_input("Choose Username", placeholder="e.g. anand_farm")
                reg_pass = st.text_input("Password", type="password", placeholder="Enter strong password")
                reg_phone = st.text_input("Mobile / Phone Number", placeholder="+91-XXXXXXXXXX")
                reg_state = st.text_input("State", value="Karnataka")
                submit_create = st.form_submit_button("Create Account & Access Raitha Mitra", use_container_width=True)
                
                if submit_create:
                    if not (reg_name and reg_user and reg_pass):
                        st.warning("Please fill all mandatory fields: Full Name, Username, and Password.")
                    else:
                        ok, res = register_user(reg_user, reg_pass, reg_name, reg_phone, reg_state)
                        if ok:
                            st.success("Account created successfully. Logging into Raitha Mitra...")
                            _, user_data = authenticate_user(reg_user, reg_pass)
                            st.session_state["user"] = user_data
                            st.rerun()
                        else:
                            st.error(res)
        with reg_c2:
            st.markdown("""
            <div class="metric-card">
                <div class="card-title">Why Register?</div>
                <ul style="font-size: 0.9rem; color: #334155; padding-left: 1.2rem; line-height: 1.6;">
                    <li>Save your farm boundary coordinates and parcel size in acres.</li>
                    <li>Automatic continuous retrieval of live satellite root-zone moisture and ambient climate.</li>
                    <li>Audit history of every irrigation actuation cycle and water dosage applied.</li>
                    <li>Tailored fertilizer and crop recommendation reports stored securely.</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

    with auth_tab3:
        st.markdown("#### About Raitha Mitra: Overcoming the Farmer Data Gap")
        st.write("""
        **The Problem:** Most farmers do not possess digital soil moisture probes or laboratory chemical soil tests ($N, P, K, \\text{pH}$).
        **The Solution:** Raitha Mitra automates the entire telemetry pipeline using Geographic Information Systems (GIS):
        """)
        
        f1, f2, f3 = st.columns(3)
        with f1:
            st.markdown("""
            <div class="metric-card">
                <div class="card-title">1. Automated GIS Sensing</div>
                <p style="font-size: 0.88rem; color: #334155;">
                    Entering your farm location automatically queries Open-Meteo satellite feeds to capture ambient temperature, humidity, solar irradiance, and root-zone soil moisture at 0-7 cm depth.
                </p>
            </div>
            """, unsafe_allow_html=True)
        with f2:
            st.markdown("""
            <div class="metric-card">
                <div class="card-title">2. Machine Learning Actuator</div>
                <p style="font-size: 0.88rem; color: #334155;">
                    A Random Forest model with 100% recall ensures that crops are never underwatered, triggering PUMP ON only when moisture deficits occur.
                </p>
            </div>
            """, unsafe_allow_html=True)
        with f3:
            st.markdown("""
            <div class="metric-card">
                <div class="card-title">3. Crop & Fertilizer Engine</div>
                <p style="font-size: 0.88rem; color: #334155;">
                    Evaluates regional soil texture (Black, Red, Loamy, Clayey, Sandy) to recommend the highest-yielding crop and the exact N-P-K mineral fertilizer balance.
                </p>
            </div>
            """, unsafe_allow_html=True)

    # Stop execution here so that non-logged-in users cannot view or access the main dashboard!
    st.stop()


# ==========================================
# POST-AUTHENTICATION: FULL WEBSITE ACCESS
# ==========================================
current_user = st.session_state["user"]

# Sync user farms & active farm profile
user_farms = get_user_farms(current_user["id"])
if "active_farm" not in st.session_state or st.session_state["active_farm"] is None:
    if user_farms:
        st.session_state["active_farm"] = user_farms[0]
    else:
        st.session_state["active_farm"] = {
            "id": None,
            "farm_name": "Sannidhi Agro Farm (Dharwad)",
            "latitude": 15.4589,
            "longitude": 75.0078,
            "soil_type": "Black",
            "current_crop": "Paddy",
            "area_acres": 3.0
        }

# Top Header: Just "RAITHA MITRA" (No "Dashboard")
st.markdown(f"""
<div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 2px solid #e2e8f0; padding-bottom: 0.8rem; margin-bottom: 1.5rem;">
    <div>
        <div style="font-size: 2.2rem; font-weight: 900; color: #166534; letter-spacing: -0.02em;">RAITHA MITRA</div>
        <div style="font-size: 0.95rem; color: #4b6b56;">Authenticated Farmer: <strong>{current_user['full_name']}</strong> | State: <strong>{current_user.get('state', 'Karnataka')}</strong></div>
    </div>
</div>
""", unsafe_allow_html=True)

# Authenticated Sidebar
st.sidebar.markdown("### RAITHA MITRA")
st.sidebar.markdown(f"**Farmer:** {current_user['full_name']}")
st.sidebar.caption(f"Username: `{current_user['username']}` | State: {current_user.get('state', 'Karnataka')}")

# Selected Farm, Coordinates & Current Crop card in sidebar
curr_f = st.session_state["active_farm"]
f_name = curr_f.get("farm_name", "Primary Farm")
f_lat = curr_f.get("latitude", 15.4589)
f_lon = curr_f.get("longitude", 75.0078)
f_crop = curr_f.get("current_crop", "Paddy")

st.sidebar.markdown(f"""
<div style="background: #ffffff; border: 1.5px solid #bbf7d0; border-radius: 10px; padding: 0.85rem; margin: 0.7rem 0 1rem 0; box-shadow: 0 2px 6px rgba(0,0,0,0.03);">
    <div style="font-size: 0.72rem; font-weight: 700; color: #047857; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 0.25rem;">Selected Farm Details</div>
    <div style="font-size: 1.05rem; font-weight: 800; color: #14532d; margin-bottom: 0.35rem;">{f_name}</div>
    <div style="font-size: 0.85rem; color: #334155; line-height: 1.55;">
        <b>Coordinates:</b> {f_lat:.4f}° N, {f_lon:.4f}° E<br>
        <b>Current Crop:</b> <span style="color: #15803d; font-weight: 800; text-transform: capitalize;">{f_crop}</span>
    </div>
</div>
""", unsafe_allow_html=True)

if st.sidebar.button("Logout", use_container_width=True):
    st.session_state["user"] = None
    st.session_state["selected_farm"] = None
    st.session_state["active_farm"] = None
    st.session_state["live_telemetry"] = None
    st.rerun()

st.sidebar.markdown("---")

# Main Navigation Menu (Clean, free of stickers, without System Architecture & Overview)
page = st.sidebar.radio(
    "Navigation Menu",
    [
        "GIS Farm Telemetry & Auto-Advisory",
        "Crop Recommendation (Manual Lab Mode)",
        "Smart Irrigation Pump Controller (Manual Mode)",
        "Fertilizer Recommendation (Manual Mode)",
        "Farm Irrigation History Log",
        "Model Performance & Metrics"
    ],
    index=0
)


# ==========================================
# 1. GIS FARM TELEMETRY & AUTO-ADVISORY (MAIN WORKFLOW)
# ==========================================
if page == "GIS Farm Telemetry & Auto-Advisory":
    st.markdown('<div class="main-title">GIS-Powered Automated Farm Telemetry & Advisory</div>', unsafe_allow_html=True)
    
    user_farms = get_user_farms(current_user["id"])
    
    st.markdown('<div class="section-header">Select or Register Your Farm Location</div>', unsafe_allow_html=True)
    
    loc_col1, loc_col2 = st.columns([1, 1.2])
    
    with loc_col1:
        farm_mode = st.radio("Location Mode", ["Select Existing Farm", "Choose from Agricultural Districts", "Custom GPS Coordinates"], horizontal=True)
        
        lat, lon, d_name, s_type, acres, f_crop = 15.4589, 75.0078, "My Farm", "Black", 2.5, "Paddy"
        
        if farm_mode == "Select Existing Farm":
            if user_farms:
                farm_names = [f["farm_name"] for f in user_farms]
                active_name = st.session_state.get("active_farm", {}).get("farm_name", farm_names[0])
                active_idx = farm_names.index(active_name) if active_name in farm_names else 0
                sel_name = st.selectbox("Your Saved Farms", farm_names, index=active_idx)
                matched_farm = next(f for f in user_farms if f["farm_name"] == sel_name)
                lat = matched_farm["latitude"]
                lon = matched_farm["longitude"]
                d_name = matched_farm["farm_name"]
                s_type = matched_farm["soil_type"]
                acres = matched_farm.get("area_acres", 2.5)
                f_crop = matched_farm.get("current_crop", "Paddy")
                st.session_state["active_farm"] = matched_farm
            else:
                st.info("No saved farms found. Switch to 'Choose from Agricultural Districts' to add your first farm.")
                farm_mode = "Choose from Agricultural Districts"
                
        if farm_mode == "Choose from Agricultural Districts":
            district_list = list(REGIONAL_GIS_DB.keys())
            sel_district = st.selectbox("Select Your Farming District / Region", district_list, index=0)
            d_info = REGIONAL_GIS_DB[sel_district]
            lat = d_info["lat"]
            lon = d_info["lon"]
            d_name = f"{current_user['full_name']}'s Farm ({sel_district.split(',')[0]})"
            s_type = d_info["soil_type"]
            acres = st.number_input("Farm Land Area (Acres)", 0.5, 500.0, 3.0, step=0.5)
            f_crop = st.session_state.get("active_farm", {}).get("current_crop", "Paddy")
            
            st.session_state["active_farm"] = {
                "id": None,
                "farm_name": d_name,
                "latitude": lat,
                "longitude": lon,
                "soil_type": s_type,
                "area_acres": acres,
                "current_crop": f_crop
            }
            
            if st.button("Save this Farm Location to Profile"):
                save_farm(current_user["id"], d_name, sel_district.split(",")[0], d_info["state"], lat, lon, s_type, acres, f_crop)
                st.success(f"Farm '{d_name}' saved to your farmer profile.")
                st.rerun()
                
        elif farm_mode == "Custom GPS Coordinates":
            c_lat = st.number_input("Latitude", -90.0, 90.0, 15.4589, format="%.5f")
            c_lon = st.number_input("Longitude", -180.0, 180.0, 75.0078, format="%.5f")
            c_name = st.text_input("Farm Name", value="My Field Parcel")
            c_acres = st.number_input("Land Area (Acres)", 0.5, 500.0, 2.5, step=0.5)
            lat, lon, d_name, acres = c_lat, c_lon, c_name, c_acres
            soil_est = estimate_soil_from_coordinates(lat, lon)
            s_type = soil_est["soil_type"]
            f_crop = st.session_state.get("active_farm", {}).get("current_crop", "Paddy")
            
            st.session_state["active_farm"] = {
                "id": None,
                "farm_name": d_name,
                "latitude": lat,
                "longitude": lon,
                "soil_type": s_type,
                "area_acres": acres,
                "current_crop": f_crop
            }
            
            if st.button("Save Custom Farm Location"):
                save_farm(current_user["id"], d_name, "Custom", "India", lat, lon, s_type, acres, f_crop)
                st.success("Custom farm saved successfully.")
                st.rerun()
                
        # Direct selector to view or update current crop cultivated on this farm
        crop_options = ["Paddy", "Maize", "Cotton", "Sugarcane", "Wheat", "Chickpea", "Ground Nuts", "Barley", "Millets", "Tobacco", "Oil seeds", "Pulses", "Coffee", "Banana", "Mango"]
        curr_crop_idx = 0
        if f_crop in crop_options:
            curr_crop_idx = crop_options.index(f_crop)
        selected_crop = st.selectbox("Current Crop Cultivated in this Farm", crop_options, index=curr_crop_idx)
        if selected_crop != f_crop:
            st.session_state["active_farm"]["current_crop"] = selected_crop
            if "id" in st.session_state["active_farm"] and st.session_state["active_farm"]["id"]:
                from src.auth import update_farm_crop
                update_farm_crop(st.session_state["active_farm"]["id"], selected_crop)
            st.rerun()
            
        # Fetch Live GIS Telemetry
        soil_data = estimate_soil_from_coordinates(lat, lon)
        with st.spinner("Querying GIS Satellite Telemetry..."):
            telemetry = fetch_live_gis_telemetry(lat, lon)
            st.session_state["live_telemetry"] = telemetry

    with loc_col2:
        st.markdown("##### Interactive GIS Satellite Map (ESRI & OSM Layers)")
        m = create_gis_map(lat, lon, farm_name=d_name, soil_type=s_type, telemetry=telemetry)
        st_folium(m, height=330, width=None, returned_objects=[])

    # Auto-Recorded GIS Data Cards
    st.markdown('<div class="section-header">Automatically Recorded GIS & Remote Sensing Data</div>', unsafe_allow_html=True)
    st.caption(f"Data source: **{telemetry.get('source', 'Live Open-Meteo Satellite Feed')}** at GPS Coordinates: `{lat:.4f}° N, {lon:.4f}° E`")
    
    tel1, tel2, tel3, tel4, tel5, tel6 = st.columns(6)
    with tel1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="card-title">Soil Type</div>
            <div class="card-value">{s_type}</div>
            <small style="color:#557b60;">pH: {soil_data.get('ph', 7.0)}</small>
        </div>
        """, unsafe_allow_html=True)
    with tel2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="card-title">Ambient Temp</div>
            <div class="card-value">{telemetry['temperature']}°C</div>
            <small style="color:#557b60;">Live Weather API</small>
        </div>
        """, unsafe_allow_html=True)
    with tel3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="card-title">Air Humidity</div>
            <div class="card-value">{telemetry['humidity']}%</div>
            <small style="color:#557b60;">Relative Humidity</small>
        </div>
        """, unsafe_allow_html=True)
    with tel4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="card-title">Soil Moisture</div>
            <div class="card-value">{telemetry['soil_moisture_pct']}%</div>
            <small style="color:#557b60;">Depth 0-7 cm</small>
        </div>
        """, unsafe_allow_html=True)
    with tel5:
        st.markdown(f"""
        <div class="metric-card">
            <div class="card-title">Solar Radiation</div>
            <div class="card-value">{telemetry['light_intensity']} Lux</div>
            <small style="color:#557b60;">Sunlight Index</small>
        </div>
        """, unsafe_allow_html=True)
    with tel6:
        st.markdown(f"""
        <div class="metric-card">
            <div class="card-title">Live Rainfall</div>
            <div class="card-value">{telemetry['rainfall_mm']} mm</div>
            <small style="color:#557b60;">Precipitation</small>
        </div>
        """, unsafe_allow_html=True)

    # Baseline Soil Nutrients
    base_n = soil_data.get("base_N", 65)
    base_p = soil_data.get("base_P", 45)
    base_k = soil_data.get("base_K", 42)
    base_ph = soil_data.get("ph", 6.8)
    base_rain = soil_data.get("rain_annual", 800) / 6.0 # representative seasonal rainfall

    with st.expander("Advanced: Inspect or Adjust Auto-Recorded Baseline Parameters (Optional)"):
        st.write("The GIS engine populated these default regional chemical baselines. If you have a recent soil card, you may adjust them:")
        adj1, adj2, adj3, adj4 = st.columns(4)
        adj_n = adj1.number_input("Nitrogen (N) [mg/kg]", 0, 140, base_n)
        adj_p = adj2.number_input("Phosphorus (P) [mg/kg]", 5, 145, base_p)
        adj_k = adj3.number_input("Potassium (K) [mg/kg]", 5, 205, base_k)
        adj_ph = adj4.number_input("Soil pH", 3.5, 9.5, float(base_ph), step=0.1)

    # Run Precision Agriculture ML Advisory
    st.markdown('<div class="section-header">Generate Automated Precision Agriculture Advisory</div>', unsafe_allow_html=True)
    
    run_gis_pipeline = st.button("Run GIS-Driven Precision Agriculture & Smart Irrigation", use_container_width=True)
    
    if run_gis_pipeline:
        # 1. CROP RECOMMENDATION
        crop_model = crop_pkg["model"]
        crop_in = pd.DataFrame([{
            "N": adj_n, "P": adj_p, "K": adj_k,
            "temperature": telemetry["temperature"], "humidity": telemetry["humidity"],
            "ph": adj_ph, "rainfall": base_rain
        }])[crop_pkg["features"]]
        
        rec_crop = crop_model.predict(crop_in)[0]
        crop_conf = float(np.max(crop_model.predict_proba(crop_in)[0])) * 100
        
        # Synchronize active farm profile with recommended crop
        if "active_farm" in st.session_state and st.session_state["active_farm"]:
            st.session_state["active_farm"]["current_crop"] = rec_crop.capitalize()
            if "id" in st.session_state["active_farm"] and st.session_state["active_farm"]["id"]:
                from src.auth import update_farm_crop
                update_farm_crop(st.session_state["active_farm"]["id"], rec_crop.capitalize())
        
        # 2. FERTILIZER RECOMMENDATION
        fert_pipe = fert_pkg["pipeline"]
        fert_crop_choice = "Paddy" if rec_crop.lower() in ["rice", "jute"] else ("Maize" if rec_crop.lower() in ["maize", "wheat", "cotton"] else "Pulses")
        if fert_crop_choice not in fert_pkg["crop_types"]:
            fert_crop_choice = fert_pkg["crop_types"][0]
            
        fert_in = pd.DataFrame([{
            "Soil Type": s_type if s_type in fert_pkg["soil_types"] else "Loamy",
            "Crop Type": fert_crop_choice,
            "Temperature": int(telemetry["temperature"]),
            "Humidity": int(telemetry["humidity"]),
            "Moisture": int(telemetry["soil_moisture_pct"]),
            "Nitrogen": int(min(adj_n, 42)),
            "Potassium": int(min(adj_k, 19)),
            "Phosphorous": int(min(adj_p, 42))
        }])
        rec_fert = fert_pipe.predict(fert_in)[0]
        fert_conf = float(np.max(fert_pipe.predict_proba(fert_in)[0])) * 100
        
        # 3. SMART IRRIGATION PUMP ACTUATOR
        pump_model = env_pkg["pump_model"]
        curr_hour = 12.0
        env_in = pd.DataFrame([{
            "Temperature_C": telemetry["temperature"],
            "Humidity_pct": int(telemetry["humidity"]),
            "Soil_Moisture_pct": telemetry["soil_moisture_pct"],
            "Light_Intensity": telemetry["light_intensity"],
            "Hour": curr_hour
        }])[env_pkg["pump_features"]]
        
        pump_decision = int(pump_model.predict(env_in)[0])
        pump_probs = pump_model.predict_proba(env_in)[0]
        pump_on_prob = float(pump_probs[1]) * 100
        
        # Water dosage calculation
        target_moist = 75.0
        deficit = max(0.0, target_moist - telemetry["soil_moisture_pct"])
        area_m2 = acres * 4046.86 # 1 acre = 4046.86 m2
        water_depth_mm = deficit * 0.35
        total_liters = water_depth_mm * (area_m2 * 0.1) # selective bed irrigation
        pump_runtime_min = (total_liters / 40.0) if total_liters > 0 else 0
        
        # Save to Database Log
        log_prediction_event(
            user_id=current_user["id"],
            farm_id=matched_farm["id"] if "matched_farm" in locals() else None,
            farm_name=d_name,
            lat=lat, lon=lon,
            temp=telemetry["temperature"],
            hum=telemetry["humidity"],
            moist=telemetry["soil_moisture_pct"],
            soil_type=s_type,
            crop=rec_crop,
            fert=rec_fert,
            pump=pump_decision,
            liters=round(total_liters, 0)
        )
        
        st.markdown("---")
        st.markdown(f'<div class="section-header">Complete Precision Farm Advisory Report: {d_name}</div>', unsafe_allow_html=True)
        
        res_c1, res_c2, res_c3 = st.columns(3)
        
        # Crop Card
        with res_c1:
            st.markdown(f"""
            <div class="metric-card" style="border-top: 5px solid #2e7d32;">
                <div class="card-title">1. Recommended Crop</div>
                <div class="card-value" style="text-transform: capitalize;">{rec_crop}</div>
                <p style="color:#2e7d32; font-weight:600; margin-top:0.4rem;">Model Confidence: {crop_conf:.1f}%</p>
                <hr style="margin:0.6rem 0;">
                <div style="font-size:0.85rem; color:#334155; line-height:1.5;">
                    <b>Water Need:</b> {CROP_INFO.get(rec_crop.lower(), {}).get('water_need', 'Moderate')}<br>
                    <b>Duration:</b> {CROP_INFO.get(rec_crop.lower(), {}).get('duration', '90-120 days')}<br>
                    <b>Season:</b> {CROP_INFO.get(rec_crop.lower(), {}).get('season', 'Kharif')}
                </div>
            </div>
            """, unsafe_allow_html=True)
            
        # Fertilizer Card
        with res_c2:
            f_guide = FERT_GUIDE.get(rec_fert, {})
            st.markdown(f"""
            <div class="metric-card" style="border-top: 5px solid #00796b;">
                <div class="card-title">2. Prescribed Fertilizer</div>
                <div class="card-value">{rec_fert}</div>
                <p style="color:#00796b; font-weight:600; margin-top:0.4rem;">Recommendation Conf: {fert_conf:.1f}%</p>
                <hr style="margin:0.6rem 0;">
                <div style="font-size:0.85rem; color:#334155; line-height:1.5;">
                    <b>NPK Formula:</b> {f_guide.get('npk', 'N/A')}<br>
                    <b>Primary Use:</b> {f_guide.get('use', 'Restores soil nutrients')}<br>
                    <b>Timing:</b> {f_guide.get('timing', 'Split application')}
                </div>
            </div>
            """, unsafe_allow_html=True)
            
        # Irrigation Actuator Card
        with res_c3:
            pump_badge = '<span class="status-badge-on">PUMP ACTIVE - ON (Irrigate Now)</span>' if pump_decision == 1 else '<span class="status-badge-off">PUMP IDLE - OFF (Optimal Moisture)</span>'
            border_color = "#22c55e" if pump_decision == 1 else "#94a3b8"
            st.markdown(f"""
            <div class="metric-card" style="border-top: 5px solid {border_color};">
                <div class="card-title">3. Smart Irrigation Actuator</div>
                <div style="margin: 0.4rem 0;">{pump_badge}</div>
                <p style="color:#1e293b; font-weight:600; margin-top:0.4rem;">Pump ON Probability: {pump_on_prob:.1f}%</p>
                <hr style="margin:0.6rem 0;">
                <div style="font-size:0.85rem; color:#334155; line-height:1.5;">
                    <b>Current Soil Moisture:</b> {telemetry['soil_moisture_pct']}%<br>
                    <b>Water Dosage:</b> {total_liters:.0f} Liters<br>
                    <b>Est. Runtime:</b> {pump_runtime_min:.1f} mins (at 40 L/min pump)
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.success("Telemetry & Advisory Record Saved: This automated advisory has been logged to your farm's cybersecurity-protected database history.")

# ==========================================
# 2. CROP RECOMMENDATION (MANUAL/LAB MODE)
# ==========================================
elif page == "Crop Recommendation (Manual Lab Mode)":
    st.markdown('<div class="main-title">Crop Recommendation Engine (Manual Mode)</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">For farmers with laboratory soil testing reports who wish to manually fine-tune chemical values.</div>', unsafe_allow_html=True)
    
    st.markdown("##### Quick Presets")
    pcol1, pcol2, pcol3, pcol4 = st.columns(4)
    preset = None
    if pcol1.button("Paddy / Rice Field Preset"):
        preset = {"N": 90, "P": 45, "K": 40, "temp": 24.0, "hum": 82.0, "ph": 6.5, "rain": 240.0}
    if pcol2.button("Maize / Corn Field Preset"):
        preset = {"N": 80, "P": 45, "K": 20, "temp": 23.0, "hum": 65.0, "ph": 6.2, "rain": 85.0}
    if pcol3.button("Coffee Plantation Preset"):
        preset = {"N": 105, "P": 25, "K": 30, "temp": 26.0, "hum": 58.0, "ph": 6.8, "rain": 160.0}
    if pcol4.button("Melon Patch Preset"):
        preset = {"N": 100, "P": 18, "K": 50, "temp": 28.0, "hum": 92.0, "ph": 6.4, "rain": 110.0}
        
    with st.form("manual_crop_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            n_val = st.slider("Nitrogen (N) [mg/kg]", 0, 140, preset["N"] if preset else 50)
            p_val = st.slider("Phosphorus (P) [mg/kg]", 5, 145, preset["P"] if preset else 53)
            k_val = st.slider("Potassium (K) [mg/kg]", 5, 205, preset["K"] if preset else 48)
        with c2:
            temp_val = st.slider("Temperature (°C)", 8.0, 45.0, preset["temp"] if preset else 25.0, step=0.5)
            hum_val = st.slider("Relative Humidity (%)", 14.0, 100.0, preset["hum"] if preset else 71.0, step=0.5)
        with c3:
            ph_val = st.slider("Soil pH Value", 3.5, 10.0, preset["ph"] if preset else 6.5, step=0.1)
            rain_val = st.slider("Rainfall (mm)", 20.0, 300.0, preset["rain"] if preset else 105.0, step=1.0)
            
        sub = st.form_submit_button("Predict Optimal Crop", use_container_width=True)
        
    if sub or preset is not None:
        crop_model = crop_pkg["model"]
        in_df = pd.DataFrame([{"N": n_val, "P": p_val, "K": k_val, "temperature": temp_val, "humidity": hum_val, "ph": ph_val, "rainfall": rain_val}])[crop_pkg["features"]]
        pred = crop_model.predict(in_df)[0]
        probs = crop_model.predict_proba(in_df)[0]
        top_idx = np.argsort(probs)[::-1][:3]
        
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%); padding: 1.5rem; border-radius: 14px; border: 2px solid #81c784;">
            <div style="font-size: 0.9rem; font-weight: 600; color: #2e7d32; text-transform: uppercase;">Top Recommended Crop</div>
            <div style="font-size: 2.4rem; font-weight: 800; color: #1b5e20; text-transform: capitalize; margin: 0.3rem 0;">{pred}</div>
            <div style="font-size: 1.1rem; color: #388e3c; font-weight: 600;">Model Confidence: {probs[top_idx[0]]*100:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)

# ==========================================
# 4. SMART IRRIGATION CONTROLLER (MANUAL)
# ==========================================
elif page == "Smart Irrigation Pump Controller (Manual Mode)":
    st.markdown('<div class="main-title">Predictive Smart Irrigation Controller (Manual Mode)</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Direct sensor testing for IoT hardware prototyping and threshold calibration.</div>', unsafe_allow_html=True)
    
    st.markdown("##### Environmental Presets")
    sc1, sc2, sc3, sc4 = st.columns(4)
    env_preset = None
    if sc1.button("06:00 AM Morning Watering Cycle"):
        env_preset = {"temp": 27.2, "hum": 79, "moist": 62.0, "light": 0, "hour": 6.0}
    if sc2.button("01:00 PM Dry Sunny Afternoon"):
        env_preset = {"temp": 34.0, "hum": 62, "moist": 52.0, "light": 850, "hour": 13.0}
    if sc3.button("06:00 PM Evening Irrigation Cycle"):
        env_preset = {"temp": 32.1, "hum": 67, "moist": 60.0, "light": 50, "hour": 18.0}
    if sc4.button("Post-Rain Saturated Soil"):
        env_preset = {"temp": 26.0, "hum": 88, "moist": 84.0, "light": 100, "hour": 15.0}

    with st.form("manual_irr_form"):
        col1, col2 = st.columns(2)
        with col1:
            sm = st.slider("Soil Moisture (%)", 40.0, 90.0, env_preset["moist"] if env_preset else 62.0, step=0.5)
            tc = st.slider("Ambient Temperature (°C)", 20.0, 42.0, env_preset["temp"] if env_preset else 28.0, step=0.5)
            hp = st.slider("Air Humidity (%)", 50, 95, env_preset["hum"] if env_preset else 75, step=1)
        with col2:
            lux = st.slider("Light Intensity (Lux)", 0, 1000, env_preset["light"] if env_preset else 150, step=10)
            hr = st.slider("Hour of Day (Decimal)", 0.0, 23.5, env_preset["hour"] if env_preset else 6.0, step=0.5, format="%.1f hrs")
            area = st.number_input("Field Area (m²)", 10, 50000, 300)
            
        sub_irr = st.form_submit_button("Evaluate Irrigation Decision", use_container_width=True)
        
    if sub_irr or env_preset is not None:
        m = env_pkg["pump_model"]
        in_p = pd.DataFrame([{"Temperature_C": tc, "Humidity_pct": hp, "Soil_Moisture_pct": sm, "Light_Intensity": lux, "Hour": hr}])[env_pkg["pump_features"]]
        dec = int(m.predict(in_p)[0])
        pr = m.predict_proba(in_p)[0][1] * 100
        
        if dec == 1:
            st.markdown(f'<div class="status-badge-on">PUMP ACTIVE - ON (Irrigate Now) — Activation Confidence: {pr:.1f}%</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="status-badge-off">PUMP IDLE - OFF (Adequate Moisture) — Turn-Off Confidence: {100-pr:.1f}%</div>', unsafe_allow_html=True)

# ==========================================
# 5. FERTILIZER RECOMMENDATION (MANUAL)
# ==========================================
elif page == "Fertilizer Recommendation (Manual Mode)":
    st.markdown('<div class="main-title">Fertilizer Recommendation Engine (Manual Mode)</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Prescribes mineral fertilizer formulas based on soil texture and current crop.</div>', unsafe_allow_html=True)
    
    with st.form("manual_fert_form"):
        f1, f2, f3 = st.columns(3)
        with f1:
            soil_sel = st.selectbox("Soil Type", fert_pkg["soil_types"])
            crop_sel = st.selectbox("Cultivated Crop", fert_pkg["crop_types"])
            moist_sel = st.slider("Moisture (%)", 20, 70, 40)
        with f2:
            t_f = st.slider("Temperature (°C)", 20, 42, 30)
            h_f = st.slider("Humidity (%)", 45, 80, 60)
        with f3:
            n_f = st.slider("Nitrogen (N)", 0, 50, 20)
            k_f = st.slider("Potassium (K)", 0, 25, 5)
            p_f = st.slider("Phosphorous (P)", 0, 45, 20)
            
        sub_fert = st.form_submit_button("Recommend Fertilizer", use_container_width=True)
        
    if sub_fert:
        pipe = fert_pkg["pipeline"]
        in_f = pd.DataFrame([{"Soil Type": soil_sel, "Crop Type": crop_sel, "Temperature": t_f, "Humidity": h_f, "Moisture": moist_sel, "Nitrogen": n_f, "Potassium": k_f, "Phosphorous": p_f}])
        pred_f = pipe.predict(in_f)[0]
        conf_f = np.max(pipe.predict_proba(in_f)[0]) * 100
        st.success(f"Recommended Fertilizer: **{pred_f}** (Confidence: {conf_f:.1f}%)")

# ==========================================
# 6. FARM IRRIGATION HISTORY LOG
# ==========================================
elif page == "Farm Irrigation History Log":
    st.markdown('<div class="main-title">Farm Telemetry & Irrigation History Log</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Audit trail of all recorded GIS telemetry, crop predictions, and automated pump actuation events stored in the SQLite database.</div>', unsafe_allow_html=True)
    
    history = get_user_history(current_user["id"], limit=50)
    if history:
        h_df = pd.DataFrame(history)
        display_cols = ["timestamp", "farm_name", "soil_type", "temperature", "humidity", "soil_moisture", "recommended_crop", "prescribed_fertilizer", "pump_decision", "water_liters"]
        available_cols = [c for c in display_cols if c in h_df.columns]
        rename_map = {
            "timestamp": "Timestamp", "farm_name": "Farm", "soil_type": "Soil",
            "temperature": "Temp (°C)", "humidity": "Humidity (%)", "soil_moisture": "Moisture (%)",
            "recommended_crop": "Crop", "prescribed_fertilizer": "Fertilizer",
            "pump_decision": "Pump State (1=ON)", "water_liters": "Water (L)"
        }
        st.dataframe(h_df[available_cols].rename(columns=rename_map), use_container_width=True)
    else:
        st.info("No telemetry logs found yet. Run an automated advisory from the 'GIS Farm Telemetry & Auto-Advisory' tab to generate your first audit record.")

# ==========================================
# 7. MODEL PERFORMANCE & METRICS
# ==========================================
elif page == "Model Performance & Metrics":
    st.markdown('<div class="main-title">Model Performance & Evaluation Hub</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Quantitative machine learning metrics, cross-validation distributions, and confusion matrices.</div>', unsafe_allow_html=True)
    
    t1, t2, t3 = st.tabs(["Crop Classifier", "Predictive Pump Control", "Fertilizer Recommendation"])
    
    with t1:
        cm = model_metrics.get("crop_recommendation", {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Test Accuracy", f"{cm.get('accuracy', 0)*100:.2f}%")
        c2.metric("5-Fold Cross-Val", f"{cm.get('cv_accuracy_mean', 0)*100:.2f}%", delta=f"±{cm.get('cv_accuracy_std', 0)*100:.2f}%")
        c3.metric("Macro Precision", f"{cm.get('precision_macro', 0)*100:.2f}%")
        c4.metric("Macro F1-Score", f"{cm.get('f1_macro', 0)*100:.2f}%")
        
        st.markdown("#### Feature Importances")
        crop_imp = cm.get("feature_importances", {})
        if crop_imp:
            f_df = pd.DataFrame(list(crop_imp.items()), columns=["Feature", "Importance"]).sort_values(by="Importance", ascending=False)
            st.bar_chart(f_df.set_index("Feature"), color="#2e7d32")
            
    with t2:
        em = model_metrics.get("environment_prediction", {})
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Pump Accuracy", f"{em.get('pump_accuracy', 0)*100:.2f}%")
        e2.metric("Balanced Accuracy", f"{em.get('pump_balanced_accuracy', 0)*100:.2f}%")
        e3.metric("Recall (Pump ON)", f"{em.get('pump_recall', 0)*100:.2f}%", help="100% recall guarantees zero missed irrigation cycles")
        e4.metric("ROC-AUC Score", f"{em.get('pump_roc_auc', 0):.4f}")
        
        st.markdown("#### Actuator Confusion Matrix")
        conf_mat = em.get("pump_confusion_matrix", [[0, 0], [0, 0]])
        fig, ax = plt.subplots(figsize=(4, 3))
        sns.heatmap(conf_mat, annot=True, fmt="d", cmap="Blues", xticklabels=["Pump OFF", "Pump ON"], yticklabels=["Pump OFF", "Pump ON"], ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        st.pyplot(fig)

    with t3:
        fm = model_metrics.get("fertilizer_recommendation", {})
        f1, f2, f3, f4 = st.columns(4)
        f1.metric("Test Accuracy", f"{fm.get('accuracy', 0)*100:.2f}%")
        f2.metric("5-Fold Cross-Val", f"{fm.get('cv_accuracy_mean', 0)*100:.2f}%", delta=f"±{fm.get('cv_accuracy_std', 0)*100:.2f}%")
        f3.metric("Macro Precision", f"{fm.get('precision_macro', 0)*100:.2f}%")
        f4.metric("Macro F1-Score", f"{fm.get('f1_macro', 0)*100:.2f}%")

st.markdown("---")
st.caption("Raitha Mitra - Smart Irrigation & Precision Agriculture Platform | Integrated GIS, Remote Sensing & Machine Learning")
