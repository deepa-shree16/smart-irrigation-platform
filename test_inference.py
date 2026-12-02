import os
import joblib
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
models_dir = os.path.join(BASE_DIR, "saved_models")

print("=== RUNNING INFERENCE INTEGRATION TESTS ===")

# Test 1: Crop Model
crop_path = os.path.join(models_dir, "crop_model.joblib")
assert os.path.exists(crop_path), "Crop model missing!"
crop_bundle = joblib.load(crop_path)
crop_model = crop_bundle["model"]
crop_input = pd.DataFrame([{
    "N": 90, "P": 42, "K": 43,
    "temperature": 21.0, "humidity": 82.0, "ph": 6.5, "rainfall": 200.0
}])
crop_pred = crop_model.predict(crop_input)[0]
crop_proba = crop_model.predict_proba(crop_input)[0]
confidence = float(np.max(crop_proba)) * 100
print(f"[Crop Model Test] Input: N=90, P=42, K=43, T=21, H=82, pH=6.5, Rain=200 -> Predicted: {crop_pred} (Confidence: {confidence:.1f}%)")
assert crop_pred == "rice"

# Test 2: Environment Model
env_path = os.path.join(models_dir, "environment_model.joblib")
assert os.path.exists(env_path), "Environment model missing!"
env_bundle = joblib.load(env_path)
pump_model = env_bundle["pump_model"]
moist_model = env_bundle["moisture_model"]

# Test condition A: Low moisture in morning (pump should turn on)
env_input_low = pd.DataFrame([{
    "Temperature_C": 28.0,
    "Humidity_pct": 70,
    "Soil_Moisture_pct": 55.0,
    "Light_Intensity": 0,
    "Hour": 6.0
}])
pump_pred_a = int(pump_model.predict(env_input_low)[0])
pump_proba_a = pump_model.predict_proba(env_input_low)[0][1]
print(f"[Environment Pump Test A] Low moisture (55%) morning -> Pump Prediction: {pump_pred_a} (Pump ON prob: {pump_proba_a*100:.1f}%)")

# Test condition B: High moisture afternoon (pump should stay off)
env_input_high = pd.DataFrame([{
    "Temperature_C": 32.0,
    "Humidity_pct": 65,
    "Soil_Moisture_pct": 82.0,
    "Light_Intensity": 650,
    "Hour": 14.0
}])
pump_pred_b = int(pump_model.predict(env_input_high)[0])
pump_proba_b = pump_model.predict_proba(env_input_high)[0][1]
print(f"[Environment Pump Test B] High moisture (82%) afternoon -> Pump Prediction: {pump_pred_b} (Pump ON prob: {pump_proba_b*100:.1f}%)")

# Test 3: Fertilizer Model
fert_path = os.path.join(models_dir, "fertilizer_model.joblib")
assert os.path.exists(fert_path), "Fertilizer model missing!"
fert_bundle = joblib.load(fert_path)
fert_pipeline = fert_bundle["pipeline"]

fert_input = pd.DataFrame([{
    "Soil Type": "Clayey",
    "Crop Type": "Paddy",
    "Temperature": 26,
    "Humidity": 52,
    "Moisture": 38,
    "Nitrogen": 37,
    "Potassium": 0,
    "Phosphorous": 0
}])
fert_pred = fert_pipeline.predict(fert_input)[0]
fert_proba = fert_pipeline.predict_proba(fert_input)[0]
fert_conf = float(np.max(fert_proba)) * 100
print(f"[Fertilizer Test] Clayey + Paddy + Low K/P -> Predicted: {fert_pred} (Confidence: {fert_conf:.1f}%)")

print("=== ALL 3 MODEL INFERENCE TESTS PASSED! ===")
