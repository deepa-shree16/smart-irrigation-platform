import os
import sys
import json
import time

# Ensure project root is in sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.train_crop_model import train_crop_model
from src.train_environment_model import train_environment_model
from src.train_fertilizer_model import train_fertilizer_model

def train_all():
    print("=================================================================")
    print("       SMART IRRIGATION SYSTEM: TRAINING ALL 3 ML MODELS         ")
    print("=================================================================\n")
    start_time = time.time()
    
    save_dir = os.path.join(BASE_DIR, "saved_models")
    os.makedirs(save_dir, exist_ok=True)
    
    print("[1/3] Training Crop Recommendation Model...")
    crop_metrics = train_crop_model(save_dir)
    print("  -> Crop model trained and saved successfully.\n")
    
    print("[2/3] Training Environment Prediction & Smart Irrigation Model...")
    env_metrics = train_environment_model(save_dir)
    print("  -> Environment model trained and saved successfully.\n")
    
    print("[3/3] Training Fertilizer Prediction Model...")
    fert_metrics = train_fertilizer_model(save_dir)
    print("  -> Fertilizer model trained and saved successfully.\n")
    
    all_metrics = {
        "crop_recommendation": crop_metrics,
        "environment_prediction": env_metrics,
        "fertilizer_recommendation": fert_metrics,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    
    metrics_path = os.path.join(save_dir, "model_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=4)
        
    print(f"All model metrics exported to: {metrics_path}")
    print(f"Total training pipeline completed in {time.time() - start_time:.2f} seconds.")
    print("=================================================================")
    return all_metrics

if __name__ == "__main__":
    train_all()
