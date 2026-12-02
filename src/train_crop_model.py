import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

from src.data_loader import load_crop_data

def train_crop_model(save_dir="saved_models"):
    os.makedirs(save_dir, exist_ok=True)
    df = load_crop_data()
    
    feature_cols = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    target_col = 'label'
    
    X = df[feature_cols]
    y = df[target_col]
    
    # Train / Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Random Forest Classifier
    rf = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    
    # Predictions
    y_pred = rf.predict(X_test)
    
    # Metrics
    acc = accuracy_score(y_test, y_pred)
    prec_macro = precision_score(y_test, y_pred, average='macro', zero_division=0)
    rec_macro = recall_score(y_test, y_pred, average='macro', zero_division=0)
    f1_macro = f1_score(y_test, y_pred, average='macro', zero_division=0)
    
    cv_scores = cross_val_score(rf, X, y, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42))
    
    importances = dict(zip(feature_cols, [float(x) for x in rf.feature_importances_]))
    classes = sorted(list(rf.classes_))
    
    results = {
        "model_name": "Random Forest Classifier",
        "task": "Crop Recommendation",
        "accuracy": float(acc),
        "cv_accuracy_mean": float(cv_scores.mean()),
        "cv_accuracy_std": float(cv_scores.std()),
        "precision_macro": float(prec_macro),
        "recall_macro": float(rec_macro),
        "f1_macro": float(f1_macro),
        "feature_importances": importances,
        "classes": classes,
        "num_classes": len(classes),
        "total_samples": len(df),
        "feature_names": feature_cols,
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist()
    }
    
    # Save model and metadata
    model_payload = {
        "model": rf,
        "features": feature_cols,
        "target": target_col,
        "classes": classes,
        "metadata": results
    }
    
    model_path = os.path.join(save_dir, "crop_model.joblib")
    joblib.dump(model_payload, model_path)
    print(f"[Crop Model] Saved to {model_path}")
    print(f"[Crop Model] Accuracy: {acc*100:.2f}%, 5-Fold CV: {cv_scores.mean()*100:.2f}% (+/- {cv_scores.std()*100:.2f}%)")
    
    return results

if __name__ == "__main__":
    train_crop_model()
