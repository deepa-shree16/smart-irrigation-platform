import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, r2_score, mean_squared_error, mean_absolute_error
)

from src.data_loader import load_environment_data

def train_environment_model(save_dir="saved_models"):
    os.makedirs(save_dir, exist_ok=True)
    df = load_environment_data()
    
    # 1. Primary Model: Predictive Irrigation / Pump Activation Classifier
    pump_features = ['Temperature_C', 'Humidity_pct', 'Soil_Moisture_pct', 'Light_Intensity', 'Hour']
    pump_target = 'Pump_Status'
    
    X_pump = df[pump_features]
    y_pump = df[pump_target]
    
    X_tr_p, X_te_p, y_tr_p, y_te_p = train_test_split(
        X_pump, y_pump, test_size=0.2, random_state=42, stratify=y_pump
    )
    
    rf_pump = RandomForestClassifier(
        n_estimators=120,
        max_depth=10,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    rf_pump.fit(X_tr_p, y_tr_p)
    
    y_pred_p = rf_pump.predict(X_te_p)
    y_proba_p = rf_pump.predict_proba(X_te_p)[:, 1]
    
    pump_acc = accuracy_score(y_te_p, y_pred_p)
    pump_bal_acc = balanced_accuracy_score(y_te_p, y_pred_p)
    pump_prec = precision_score(y_te_p, y_pred_p, pos_label=1, zero_division=0)
    pump_rec = recall_score(y_te_p, y_pred_p, pos_label=1, zero_division=0)
    pump_f1 = f1_score(y_te_p, y_pred_p, pos_label=1, zero_division=0)
    pump_roc = roc_auc_score(y_te_p, y_proba_p)
    
    pump_importances = dict(zip(pump_features, [float(x) for x in rf_pump.feature_importances_]))
    
    # 2. Secondary Model: Soil Moisture Estimator (Regression)
    moist_features = ['Temperature_C', 'Humidity_pct', 'Light_Intensity', 'Hour']
    moist_target = 'Soil_Moisture_pct'
    
    X_moist = df[moist_features]
    y_moist = df[moist_target]
    
    X_tr_m, X_te_m, y_tr_m, y_te_m = train_test_split(
        X_moist, y_moist, test_size=0.2, random_state=42
    )
    
    rf_moist = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    rf_moist.fit(X_tr_m, y_tr_m)
    
    y_pred_m = rf_moist.predict(X_te_m)
    r2 = r2_score(y_te_m, y_pred_m)
    mae = mean_absolute_error(y_te_m, y_pred_m)
    rmse = float(np.sqrt(mean_squared_error(y_te_m, y_pred_m)))
    
    results = {
        "model_name": "Random Forest Predictive Irrigation & Environment Bundle",
        "task": "Environment Prediction & Smart Irrigation Pump Decision",
        "pump_accuracy": float(pump_acc),
        "pump_balanced_accuracy": float(pump_bal_acc),
        "pump_precision": float(pump_prec),
        "pump_recall": float(pump_rec),
        "pump_f1": float(pump_f1),
        "pump_roc_auc": float(pump_roc),
        "pump_feature_importances": pump_importances,
        "pump_features": pump_features,
        "pump_classes": [0, 1],
        "pump_confusion_matrix": confusion_matrix(y_te_p, y_pred_p).tolist(),
        "moisture_r2": float(r2),
        "moisture_mae": float(mae),
        "moisture_rmse": float(rmse),
        "moisture_features": moist_features,
        "total_samples": len(df)
    }
    
    model_payload = {
        "pump_model": rf_pump,
        "moisture_model": rf_moist,
        "pump_features": pump_features,
        "moisture_features": moist_features,
        "metadata": results
    }
    
    model_path = os.path.join(save_dir, "environment_model.joblib")
    joblib.dump(model_payload, model_path)
    print(f"[Environment Model] Saved to {model_path}")
    print(f"[Environment Model] Pump Accuracy: {pump_acc*100:.2f}%, Recall (Pump ON): {pump_rec*100:.2f}%, ROC-AUC: {pump_roc:.4f}")
    
    return results

if __name__ == "__main__":
    train_environment_model()
