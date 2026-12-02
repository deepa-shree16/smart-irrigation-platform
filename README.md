# Raitha Mitra - Smart Irrigation & Precision Agriculture Platform

A complete, production-grade Machine Learning and GIS-integrated platform for autonomous irrigation scheduling, optimal crop recommendation, and balanced soil nutrient management.

---

## Problem Solved: Overcoming the Farmer's Data Gap

> **The Real-World Challenge:** Most smallholder and commercial farmers do not possess digital soil moisture probes, weather stations, or recent laboratory soil chemical test reports (N, P, K, pH). Forcing farmers to manually guess these numbers leads to inaccurate predictions.

### The Solution: Raitha Mitra GIS & Remote Sensing Automation
1. **Front Page Landing & Farmer Authentication**: When launched, the complete front page opens as **Raitha Mitra**. The farmer securely logs in with their username and password or creates a new account. Data is safeguarded with salted **SHA-256 cryptographic hashing** in a local SQLite database.
2. **Access Control**: The website dashboard and tools are accessible **only after logging in**.
3. **Farm Location Input**: The farmer simply selects their agricultural district, enters GPS coordinates, or pins their field on an **interactive GIS satellite map**.
4. **Automated GIS Telemetry Recording**:
   - **Soil Type Classification**: Auto-detected based on regional agro-ecological zones (e.g., Black/Regur in Deccan, Red in Peninsular, Alluvial/Loamy in Gangetic, Clayey in Coastal, Sandy in Arid).
   - **Ambient Temperature**: Retrieved in real-time from open satellite meteorological feeds (°C).
   - **Air Humidity**: Live atmospheric moisture percentage (%).
   - **Root-Zone Soil Moisture**: Live volumetric satellite telemetry at 0–7 cm depth scaled to field capacity percentage (%).
   - **Solar Irradiance / Light Intensity**: Live solar flux converted to lux index.
   - **Regional Chemical Baseline**: Auto-populated typical baseline N, P, K (mg/kg) and soil pH for that agro-climatic zone.
5. **Autonomous Machine Learning Advisory**:
   - **Crop Recommendation**: Predicts the optimal crop to cultivate (Random Forest Classifier).
   - **Fertilizer Prescription**: Prescribes the exact mineral/chemical fertilizer tailored to that soil and crop.
   - **Smart Irrigation Actuator**: Controls pump activation (PUMP ACTIVE - ON / PUMP IDLE - OFF), computes water volume dosage in liters, and estimates pump runtime.
6. **Audit Trail**: Every advisory event is archived in the farmer's encrypted database history log.

---

## Machine Learning Model Performance Summary

| Model | Task | Algorithm & Pipeline | Test Accuracy | Cross-Validation | Key Metrics |
|---|---|---|---|---|---|
| **Crop Recommendation** | Multi-class Classification (22 crops) | `RandomForestClassifier(n_estimators=100)` | **99.55%** | **99.55% ± 0.32%** (5-Fold) | Macro Precision: 99.57%<br>Macro F1: 99.55% |
| **Predictive Irrigation** | Binary Actuator Control (`Pump_Status`: 0/1) | `RandomForestClassifier(class_weight='balanced')` | **99.48%** | Balanced Acc: **99.73%** | Recall (Pump ON): **100.00%** (Zero missed waterings)<br>ROC-AUC: **1.0000** |
| **Fertilizer Recommendation** | Multi-class Classification (7 fertilizers) | `Pipeline(OneHotEncoder + RandomForestClassifier)` | **100.00%** | **93.00% ± 5.10%** (5-Fold) | Macro Precision: 100.00%<br>Macro F1: 100.00% |

All trained models and evaluation metadata are stored in `saved_models/`:
- `saved_models/crop_model.joblib`
- `saved_models/environment_model.joblib`
- `saved_models/fertilizer_model.joblib`
- `saved_models/model_metrics.json`

---

## Project Directory Structure

```
smart irrigation/
├── dataset/
│   ├── crop recommendation/Crop_recommendation.csv
│   ├── Environmental Predic/environment_predic.xlsx
│   └── firtilizer recommendation/Fertilizer_Prediction.csv
├── saved_models/
│   ├── crop_model.joblib
│   ├── environment_model.joblib
│   ├── fertilizer_model.joblib
│   └── model_metrics.json
├── src/
│   ├── auth.py                      # SQLite database & SHA-256 salted password auth
│   ├── gis_service.py               # Live Open-Meteo API & Folium GIS mapping
│   ├── data_loader.py               # Relative dataset path loader
│   ├── train_crop_model.py          # Crop recommendation model trainer
│   ├── train_environment_model.py   # Smart irrigation pump actuator trainer
│   └── train_fertilizer_model.py    # Fertilizer recommendation pipeline trainer
├── app.py                           # Modern Streamlit GIS Web Application (Raitha Mitra)
├── train_all_models.py              # Master training script for all 3 models
├── test_inference.py                # End-to-end unit & integration test suite
├── farmer_database.db               # SQLite database with user profiles & farm history
├── requirements.txt                 # Project dependencies
└── README.md                        # Documentation & reference guide
```

---

## Setup & Execution Instructions

### 1. Install Required Dependencies
Open a PowerShell or Command Prompt terminal in your project directory:

```bash
pip install -r requirements.txt
```

### 2. (Optional) Run Tests or Retrain Models
All models are pre-trained and saved. You can verify inference across all models with:

```bash
python test_inference.py
```

### 3. Launch the Streamlit Web Application
Run the following command:

```bash
streamlit run app.py
```

Your browser will automatically open:
```
Local URL: http://localhost:8501
```

---

## How to Use the Application

1. **Front Screen - Raitha Mitra Portal**:
   - The application opens directly to the **Raitha Mitra** landing page.
   - Enter your credentials in the Sign In form, or register a new farmer profile under the **"Create Account"** tab.
2. **Access the Farmer Dashboard**:
   - Once authenticated, the complete agricultural dashboard unlocks in the sidebar and main view.
3. **Select Farm Location**:
   - Choose your district (e.g., *Dharwad, Belagavi, Mandya, Mysuru, Pune, Ludhiana, Coimbatore, etc.*) or enter custom GPS coordinates.
   - The interactive **ESRI Satellite Map** immediately centers on your land parcel.
4. **Auto-Recorded GIS Data**:
   - The system displays **Soil Type, Ambient Temperature, Air Humidity, Root-Zone Moisture %, and Solar Irradiance** fetched via satellite remote sensing without needing lab soil tests.
5. **Generate Precision Advisory**:
   - Click **"Run GIS-Driven Precision Agriculture & Smart Irrigation"**.
   - Instantly receive:
     - **Recommended Crop** (with growth duration, season, and water requirements).
     - **Prescribed Fertilizer** (NPK ratio, application instructions, and timing).
     - **Smart Irrigation Actuator Decision** (`PUMP ACTIVE - ON` or `PUMP IDLE - OFF`, required water volume in liters, and pump runtime).
6. **Audit History**:
   - Navigate to **"Farm Irrigation History Log"** to inspect your farm's past audit trail.
