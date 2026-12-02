import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def get_dataset_paths():
    """
    Resolves dataset paths safely, checking both subdirectories and flat dataset directories.
    """
    crop_candidates = [
        os.path.join(BASE_DIR, "dataset", "crop recommendation", "Crop_recommendation.csv"),
        os.path.join(BASE_DIR, "dataset", "Crop_recommendation.csv"),
        os.path.join(BASE_DIR, "Crop_recommendation.csv"),
    ]
    env_candidates = [
        os.path.join(BASE_DIR, "dataset", "Environmental Predic", "environment_predic.xlsx"),
        os.path.join(BASE_DIR, "dataset", "environment_predic.xlsx"),
        os.path.join(BASE_DIR, "environment_predic.xlsx"),
    ]
    fert_candidates = [
        os.path.join(BASE_DIR, "dataset", "firtilizer recommendation", "Fertilizer_Prediction.csv"),
        os.path.join(BASE_DIR, "dataset", "firtilizer recommendation", "Fertilizer_prediction.csv"),
        os.path.join(BASE_DIR, "dataset", "Fertilizer_Prediction.csv"),
        os.path.join(BASE_DIR, "dataset", "Fertilizer_prediction.csv"),
        os.path.join(BASE_DIR, "Fertilizer_Prediction.csv"),
    ]

    def find_first(candidates, name):
        for path in candidates:
            if os.path.exists(path):
                return path
        raise FileNotFoundError(f"Could not locate dataset: {name}. Checked: {candidates}")

    return {
        "crop": find_first(crop_candidates, "Crop Recommendation"),
        "environment": find_first(env_candidates, "Environment Prediction"),
        "fertilizer": find_first(fert_candidates, "Fertilizer Prediction"),
    }

def load_crop_data():
    paths = get_dataset_paths()
    df = pd.read_csv(paths["crop"])
    df.columns = df.columns.str.strip()
    return df

def load_environment_data():
    paths = get_dataset_paths()
    df = pd.read_excel(paths["environment"])
    df.columns = df.columns.str.strip()
    # Feature engineering: parse time to decimal hour (e.g. 06:30 -> 6.5)
    if "Time" in df.columns:
        time_parsed = pd.to_datetime(df["Time"].astype(str), format="%H:%M", errors="coerce")
        df["Hour"] = time_parsed.dt.hour + (time_parsed.dt.minute / 60.0)
    elif "Timestamp" in df.columns:
        ts_parsed = pd.to_datetime(df["Timestamp"].astype(str), errors="coerce")
        df["Hour"] = ts_parsed.dt.hour + (ts_parsed.dt.minute / 60.0)
    else:
        df["Hour"] = 12.0
    df["Hour"] = df["Hour"].fillna(12.0)
    return df

def load_fertilizer_data():
    paths = get_dataset_paths()
    df = pd.read_csv(paths["fertilizer"])
    df.columns = df.columns.str.strip()
    # Normalize column names if slight misspellings exist
    rename_dict = {}
    for col in df.columns:
        if col.lower() == "temparature":
            rename_dict[col] = "Temperature"
        elif col.lower() == "humidity":
            rename_dict[col] = "Humidity"
    if rename_dict:
        df = df.rename(columns=rename_dict)
    return df

if __name__ == "__main__":
    paths = get_dataset_paths()
    print("Resolved dataset paths:")
    for k, v in paths.items():
        print(f"  {k}: {v} (exists: {os.path.exists(v)})")
    
    crop_df = load_crop_data()
    print(f"Crop dataset shape: {crop_df.shape}")
    
    env_df = load_environment_data()
    print(f"Environment dataset shape: {env_df.shape}, Hour col generated: {'Hour' in env_df.columns}")
    
    fert_df = load_fertilizer_data()
    print(f"Fertilizer dataset shape: {fert_df.shape}, columns: {list(fert_df.columns)}")
