import os
import pandas as pd
import numpy as np

base_dir = os.path.dirname(os.path.abspath(__file__))
# Let's locate the datasets
candidates = [
    os.path.join(base_dir, "dataset", "crop recommendation", "Crop_recommendation.csv"),
    os.path.join(base_dir, "dataset", "Environmental Predic", "environment_predic.xlsx"),
    os.path.join(base_dir, "dataset", "firtilizer recommendation", "Fertilizer_Prediction.csv")
]

print("=== DATASET INSPECTION SCRIPT ===")
for p in candidates:
    print(f"\n{'='*70}\nInspecting: {p}\n{'='*70}")
    if not os.path.exists(p):
        print(f"ERROR: File not found at {p}")
        continue
    
    if p.endswith('.csv'):
        df = pd.read_csv(p)
    elif p.endswith('.xlsx') or p.endswith('.xls'):
        df = pd.read_excel(p)
    else:
        print("Unknown extension!")
        continue

    print(f"Shape: {df.shape} (rows: {df.shape[0]}, cols: {df.shape[1]})")
    print("\nColumns and Data Types:")
    for col in df.columns:
        print(f"  - '{col}': dtype={df[col].dtype}, nulls={df[col].isnull().sum()} ({df[col].isnull().mean()*100:.2f}%)")

    print("\nFirst 3 rows:")
    print(df.head(3))

    print("\nCategorical columns unique values summary:")
    for col in df.columns:
        if df[col].dtype == 'object' or df[col].nunique() < 25:
            unique_vals = df[col].unique()
            print(f"  Column '{col}' ({df[col].nunique()} unique): {list(unique_vals[:15])}")

    print("\nNumerical summary:")
    print(df.describe().T[['min', 'mean', 'max']])
