# House Price Prediction — Linear Regression

An end-to-end machine-learning project built with Python, Pandas, NumPy, Scikit-learn and Streamlit. It explores housing features, trains and evaluates a Linear Regression pipeline, saves the trained model, and provides a browser-based prediction interface.

> **Dataset note:** `data/housing.csv` is a synthetic starter dataset generated for this project. It is useful for testing the complete workflow, but it is not real market data and the resulting prices/metrics must not be presented as real-world accuracy. For a stronger portfolio submission, replace it with a properly licensed real housing dataset and retrain.

## Features
- Data inspection, cleaning and exploratory charts
- Numeric scaling and one-hot encoding for location
- Linear Regression training with an 80/20 train-test split
- MAE, RMSE and R² evaluation
- Saved model pipeline (`joblib`)
- Streamlit prediction UI

## 1. Open in VS Code
Extract the ZIP, open the `house_price_prediction` folder in VS Code, then open **Terminal → New Terminal**.

## 2. Create and activate a virtual environment (Windows PowerShell)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that terminal and activate again.

## 3. Explore the data
```powershell
python explore.py
```
Review the printed summary and charts created under `reports/`.

## 4. Train and evaluate
```powershell
python train.py
```
The model is saved to `models/house_price_model.joblib`; evaluation scores are saved to `reports/metrics.json`.

## 5. Launch the Streamlit application
```powershell
streamlit run app.py
```
Open the local URL shown in the terminal (usually `http://localhost:8501`).

## Dataset columns
| Column | Meaning |
|---|---|
| `area_sqft` | Built-up area in square feet |
| `bedrooms` | Number of bedrooms |
| `bathrooms` | Number of bathrooms |
| `property_age` | Property age in years |
| `location` | Urban, Suburban or Rural |
| `parking_spaces` | Number of parking spaces |
| `price` | Target price in Indian rupees |

To use a real dataset, keep these column names or update `train.py`, `explore.py` and `app.py` consistently. Remove invalid rows, inspect outliers, and document the data source/licence.

## GitHub
```powershell
git init
git add .
git commit -m "Build house price prediction app"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/house-price-prediction.git
git push -u origin main
```
Create the empty repository on GitHub first and replace `YOUR-USERNAME` with your GitHub username. Do not commit private data or credentials.

## Optional deployment
Deploy the repository with Streamlit Community Cloud. Set the main file path to `app.py`. The trained model file is ignored by Git, so either commit a model trained from this included synthetic dataset (remove the model ignore rule) or configure the deployment build to run `python train.py` before starting Streamlit. For a reproducible portfolio repo, it is usually better to include a small model artifact and clearly document the dataset.

## Project limitations
Linear Regression assumes a linear relationship and may underfit real housing markets. Results depend on dataset quality, location coverage, feature definitions and date. Do not use this demo to set an actual buying or selling price.
