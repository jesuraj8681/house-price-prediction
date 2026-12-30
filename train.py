from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "housing.csv"
MODEL_PATH = ROOT / "models" / "house_price_model.joblib"
REPORT_PATH = ROOT / "reports" / "metrics.json"

def main():
    df = pd.read_csv(DATA_PATH)
    required = {"area_sqft", "bedrooms", "bathrooms", "property_age", "location", "parking_spaces", "price"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    df = df.drop_duplicates().dropna(subset=list(required)).copy()
    df = df[df["price"] > 0]
    X = df[["area_sqft", "bedrooms", "bathrooms", "property_age", "location", "parking_spaces"]]
    y = df["price"]

    numeric = ["area_sqft", "bedrooms", "bathrooms", "property_age", "parking_spaces"]
    categorical = ["location"]
    preprocess = ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("category", OneHotEncoder(handle_unknown="ignore"), categorical)
    ])
    model = Pipeline([
        ("preprocess", preprocess),
        ("regressor", LinearRegression())
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "test_rows": int(len(X_test)),
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(mean_squared_error(y_test, predictions) ** 0.5),
        "r2": float(r2_score(y_test, predictions))
    }
    MODEL_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    REPORT_PATH.write_text(json.dumps(metrics, indent=2))
    print("Model saved:", MODEL_PATH)
    print("Evaluation metrics:")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
