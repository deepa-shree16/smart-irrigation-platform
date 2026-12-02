import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

from src.data_loader import load_fertilizer_data

def train_fertilizer_model(save_dir="saved_models"):
    os.makedirs(save_dir, exist_ok=True)
    df = load_fertilizer_data()
    
    target_col = "Fertilizer Name"
    cat_features = ["Soil Type", "Crop Type"]
    num_features = ["Temperature", "Humidity", "Moisture", "Nitrogen", "Potassium", "Phosphorous"]
    all_features = cat_features + num_features
    
    X = df[all_features]
    y = df[target_col]
    
    # Store unique category choices for the Streamlit UI
    soil_types = sorted(list(df["Soil Type"].unique()))
    crop_types = sorted(list(df["Crop Type"].unique()))
    fertilizer_classes = sorted(list(df[target_col].unique()))
    
    # Preprocessor pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features),
            ("num", "passthrough", num_features)
        ]
    )
    
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42))
    ])
    
    # Train / Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    prec_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
    
    # 5-fold Cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipeline, X, y, cv=cv)
    
    results = {
        "model_name": "Pipeline(OneHotEncoder + RandomForestClassifier)",
        "task": "Fertilizer Recommendation",
        "accuracy": float(acc),
        "cv_accuracy_mean": float(cv_scores.mean()),
        "cv_accuracy_std": float(cv_scores.std()),
        "precision_macro": float(prec_macro),
        "recall_macro": float(rec_macro),
        "f1_macro": float(f1_macro),
        "classes": fertilizer_classes,
        "num_classes": len(fertilizer_classes),
        "soil_types": soil_types,
        "crop_types": crop_types,
        "numerical_features": num_features,
        "categorical_features": cat_features,
        "total_samples": len(df),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=fertilizer_classes).tolist()
    }
    
    model_payload = {
        "pipeline": pipeline,
        "features": all_features,
        "target": target_col,
        "soil_types": soil_types,
        "crop_types": crop_types,
        "classes": fertilizer_classes,
        "metadata": results
    }
    
    model_path = os.path.join(save_dir, "fertilizer_model.joblib")
    joblib.dump(model_payload, model_path)
    print(f"[Fertilizer Model] Saved to {model_path}")
    print(f"[Fertilizer Model] Test Accuracy: {acc*100:.2f}%, 5-Fold CV: {cv_scores.mean()*100:.2f}% (+/- {cv_scores.std()*100:.2f}%)")
    
    return results

if __name__ == "__main__":
    train_fertilizer_model()
