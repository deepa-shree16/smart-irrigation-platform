import requests
import folium
from folium import plugins
import math

# Major Agricultural District Baseline Database (India & Global)
REGIONAL_GIS_DB = {
    "Dharwad, Karnataka": {
        "lat": 15.4589, "lon": 75.0078, "state": "Karnataka",
        "soil_type": "Black", "ph": 7.8, "base_N": 65, "base_P": 45, "base_K": 42, "rain_annual": 750
    },
    "Belagavi, Karnataka": {
        "lat": 15.8497, "lon": 74.4977, "state": "Karnataka",
        "soil_type": "Black", "ph": 7.6, "base_N": 70, "base_P": 48, "base_K": 45, "rain_annual": 820
    },
    "Mandya, Karnataka": {
        "lat": 12.5238, "lon": 76.8970, "state": "Karnataka",
        "soil_type": "Red", "ph": 6.4, "base_N": 85, "base_P": 44, "base_K": 38, "rain_annual": 700
    },
    "Mysuru, Karnataka": {
        "lat": 12.2958, "lon": 76.6394, "state": "Karnataka",
        "soil_type": "Red", "ph": 6.5, "base_N": 75, "base_P": 40, "base_K": 35, "rain_annual": 780
    },
    "Bengaluru Rural, Karnataka": {
        "lat": 13.0827, "lon": 77.5877, "state": "Karnataka",
        "soil_type": "Red", "ph": 6.3, "base_N": 65, "base_P": 38, "base_K": 42, "rain_annual": 850
    },
    "Pune, Maharashtra": {
        "lat": 18.5204, "lon": 73.8567, "state": "Maharashtra",
        "soil_type": "Black", "ph": 7.9, "base_N": 60, "base_P": 48, "base_K": 45, "rain_annual": 720
    },
    "Nashik, Maharashtra": {
        "lat": 19.9975, "lon": 73.7898, "state": "Maharashtra",
        "soil_type": "Black", "ph": 7.7, "base_N": 72, "base_P": 52, "base_K": 50, "rain_annual": 800
    },
    "Nagpur, Maharashtra": {
        "lat": 21.1458, "lon": 79.0882, "state": "Maharashtra",
        "soil_type": "Black", "ph": 7.8, "base_N": 65, "base_P": 45, "base_K": 40, "rain_annual": 1100
    },
    "Ludhiana, Punjab": {
        "lat": 30.9010, "lon": 75.8573, "state": "Punjab",
        "soil_type": "Loamy", "ph": 7.3, "base_N": 95, "base_P": 55, "base_K": 44, "rain_annual": 680
    },
    "Guntur, Andhra Pradesh": {
        "lat": 16.3067, "lon": 80.4365, "state": "Andhra Pradesh",
        "soil_type": "Black", "ph": 7.6, "base_N": 80, "base_P": 48, "base_K": 40, "rain_annual": 860
    },
    "Coimbatore, Tamil Nadu": {
        "lat": 11.0168, "lon": 76.9558, "state": "Tamil Nadu",
        "soil_type": "Red", "ph": 6.8, "base_N": 70, "base_P": 40, "base_K": 35, "rain_annual": 650
    },
    "Thanjavur, Tamil Nadu": {
        "lat": 10.7870, "lon": 79.1378, "state": "Tamil Nadu",
        "soil_type": "Clayey", "ph": 6.2, "base_N": 90, "base_P": 45, "base_K": 40, "rain_annual": 950
    },
    "Alappuzha, Kerala": {
        "lat": 9.4981, "lon": 76.3388, "state": "Kerala",
        "soil_type": "Clayey", "ph": 5.4, "base_N": 55, "base_P": 32, "base_K": 35, "rain_annual": 2500
    },
    "Jaipur, Rajasthan": {
        "lat": 26.9124, "lon": 75.7873, "state": "Rajasthan",
        "soil_type": "Sandy", "ph": 8.1, "base_N": 35, "base_P": 25, "base_K": 30, "rain_annual": 550
    },
    "Varanasi, Uttar Pradesh": {
        "lat": 25.3176, "lon": 82.9739, "state": "Uttar Pradesh",
        "soil_type": "Loamy", "ph": 7.2, "base_N": 88, "base_P": 48, "base_K": 42, "rain_annual": 1000
    },
    "Bhopal, Madhya Pradesh": {
        "lat": 23.2599, "lon": 77.4126, "state": "Madhya Pradesh",
        "soil_type": "Black", "ph": 7.7, "base_N": 65, "base_P": 42, "base_K": 38, "rain_annual": 1150
    },
    "Ahmedabad, Gujarat": {
        "lat": 23.0225, "lon": 72.5714, "state": "Gujarat",
        "soil_type": "Loamy", "ph": 7.5, "base_N": 62, "base_P": 38, "base_K": 45, "rain_annual": 780
    },
    "Hyderabad, Telangana": {
        "lat": 17.3850, "lon": 78.4867, "state": "Telangana",
        "soil_type": "Red", "ph": 6.6, "base_N": 70, "base_P": 42, "base_K": 38, "rain_annual": 820
    }
}

def estimate_soil_from_coordinates(lat: float, lon: float):
    """
    Estimates dominant soil type and chemical baseline using nearest agro-climatic region
    or geographic heuristics.
    """
    closest_dist = float("inf")
    closest_data = None
    
    for region, data in REGIONAL_GIS_DB.items():
        d = math.hypot(lat - data["lat"], lon - data["lon"])
        if d < closest_dist:
            closest_dist = d
            closest_data = data.copy()
            closest_data["region_match"] = region

    if closest_dist < 4.0 and closest_data:
        return closest_data
        
    # Heuristic fallback based on Indian subcontinental coordinates
    if 18.0 <= lat <= 26.0 and 70.0 <= lon <= 76.0:
        return {"soil_type": "Sandy", "ph": 8.0, "base_N": 35, "base_P": 25, "base_K": 30, "region_match": "Arid Zone"}
    elif 15.0 <= lat <= 22.0 and 73.0 <= lon <= 80.0:
        return {"soil_type": "Black", "ph": 7.8, "base_N": 65, "base_P": 45, "base_K": 42, "region_match": "Deccan Regur Zone"}
    elif 8.0 <= lat <= 15.0:
        return {"soil_type": "Red", "ph": 6.4, "base_N": 75, "base_P": 40, "base_K": 36, "region_match": "Peninsular Red Zone"}
    elif lat > 24.0:
        return {"soil_type": "Loamy", "ph": 7.2, "base_N": 85, "base_P": 50, "base_K": 42, "region_match": "Alluvial Gangetic Zone"}
    else:
        return {"soil_type": "Loamy", "ph": 6.8, "base_N": 60, "base_P": 40, "base_K": 40, "region_match": "General Farming Zone"}

def fetch_live_gis_telemetry(lat: float, lon: float):
    """
    Queries Open-Meteo satellite & meteorological API to retrieve real-time weather,
    solar irradiance, and root-zone soil moisture/temperature at the farmer's GPS coordinates.
    """
    api_url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={lat}&longitude={lon}&"
        f"current=temperature_2m,relative_humidity_2m,precipitation,rain,shortwave_radiation&"
        f"hourly=soil_temperature_0cm,soil_moisture_0_to_1cm&"
        f"timezone=auto"
    )
    
    # Sensible defaults in case of network timeout
    telemetry = {
        "temperature": 28.5,
        "humidity": 68.0,
        "rainfall_mm": 0.0,
        "light_intensity": 250,
        "soil_moisture_pct": 62.0,
        "soil_temperature": 26.0,
        "source": "Agro-Climatic Baseline (Offline Fallback)",
        "status": "warning"
    }
    
    try:
        resp = requests.get(api_url, timeout=4)
        if resp.status_code == 200:
            data = resp.json()
            curr = data.get("current", {})
            hourly = data.get("hourly", {})
            
            temp = float(curr.get("temperature_2m", telemetry["temperature"]))
            hum = float(curr.get("relative_humidity_2m", telemetry["humidity"]))
            rain = float(curr.get("precipitation", 0.0))
            rad = float(curr.get("shortwave_radiation", 0.0))
            
            # Convert solar radiation (W/m^2) to Lux index (approx 1 W/m^2 ~ 1.2 lux in sensor scale)
            light_lux = int(min(950, max(0, rad * 1.1)))
            
            # Volumetric soil moisture (m^3/m^3) to capacitive percentage (typical saturation ~ 0.40 - 0.45)
            sm_arr = hourly.get("soil_moisture_0_to_1cm", [])
            st_arr = hourly.get("soil_temperature_0cm", [])
            
            raw_sm = sm_arr[0] if sm_arr else 0.25
            # Scale 0.15 - 0.40 volumetric to 45% - 85% capacitive sensor scale
            soil_pct = float(min(88.0, max(46.0, (raw_sm / 0.40) * 80.0)))
            soil_temp = float(st_arr[0]) if st_arr else temp
            
            telemetry = {
                "temperature": round(temp, 1),
                "humidity": round(hum, 1),
                "rainfall_mm": round(rain, 1),
                "light_intensity": light_lux,
                "soil_moisture_pct": round(soil_pct, 1),
                "soil_temperature": round(soil_temp, 1),
                "source": "Open-Meteo Satellite GIS Telemetry (Live)",
                "status": "success"
            }
    except Exception as e:
        # Graceful fallback handled
        pass

    return telemetry

def create_gis_map(lat: float, lon: float, farm_name: str = "My Farm", soil_type: str = "Loamy", telemetry: dict = None):
    """
    Renders an interactive Folium GIS map with ESRI Satellite imagery and OpenStreetMap layers.
    """
    # Create Folium Map centered on farm
    m = folium.Map(
        location=[lat, lon],
        zoom_start=14,
        tiles="OpenStreetMap",
        control_scale=True
    )
    
    # Add Esri Satellite Tile Layer
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery",
        name="Satellite Imagery",
        overlay=False,
        control=True
    ).add_to(m)
    
    # Add OpenStreetMap as alternative
    folium.TileLayer("OpenStreetMap", name="Street Map").add_to(m)
    
    # Farm Boundary Buffer Circle (approx 2-3 acre parcel radius ~ 60-80 meters)
    folium.Circle(
        location=[lat, lon],
        radius=120,
        color="#15803d",
        weight=2,
        fill=True,
        fill_color="#22c55e",
        fill_opacity=0.25,
        tooltip=f"Farm Perimeter: {farm_name}"
    ).add_to(m)
    
    # Marker Popup HTML
    t_temp = telemetry.get("temperature", 28.0) if telemetry else 28.0
    t_moist = telemetry.get("soil_moisture_pct", 65.0) if telemetry else 65.0
    t_hum = telemetry.get("humidity", 70.0) if telemetry else 70.0
    
    popup_html = f"""
    <div style="font-family: Arial, sans-serif; min-width: 180px;">
        <h4 style="margin: 0 0 5px 0; color: #15803d;">{farm_name}</h4>
        <div style="font-size: 12px; color: #334155;">
            <b>Soil Type:</b> {soil_type}<br>
            <b>Lat/Lon:</b> {lat:.4f}, {lon:.4f}<br>
            <hr style="margin: 5px 0;">
            <b>Live Temp:</b> {t_temp}°C<br>
            <b>Live Moisture:</b> {t_moist}%<br>
            <b>Air Humidity:</b> {t_hum}%
        </div>
    </div>
    """
    
    folium.Marker(
        location=[lat, lon],
        popup=folium.Popup(popup_html, max_width=250),
        tooltip=f"{farm_name} (Click for telemetry)",
        icon=folium.Icon(color="green", icon="info-sign")
    ).add_to(m)
    
    folium.LayerControl().add_to(m)
    return m

if __name__ == "__main__":
    lat, lon = 15.4589, 75.0078
    soil_info = estimate_soil_from_coordinates(lat, lon)
    print("Soil Estimation:", soil_info)
    telemetry = fetch_live_gis_telemetry(lat, lon)
    print("Live Telemetry:", telemetry)
