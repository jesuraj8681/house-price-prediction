from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "house_price_model.joblib"
FEATURE_COLUMNS = ["area_sqft", "bedrooms", "bathrooms", "property_age", "location", "parking_spaces"]

def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run: python train.py")
    return joblib.load(MODEL_PATH)

def predict_price(model, features: pd.DataFrame) -> float:
    missing = set(FEATURE_COLUMNS) - set(features.columns)
    if missing:
        raise ValueError(f"Missing input columns: {sorted(missing)}")
    return float(model.predict(features[FEATURE_COLUMNS])[0])
