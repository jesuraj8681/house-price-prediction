import streamlit as st
import pandas as pd
from src.model_utils import load_model, predict_price, FEATURE_COLUMNS

st.set_page_config(page_title="House Price Predictor", page_icon="🏡", layout="centered")
st.title("🏡 House Price Prediction")
st.write("Estimate a property's price using a trained Linear Regression model.")
st.info("This starter project includes a synthetic example dataset. Replace it with verified local housing data before using predictions for real decisions.")

try:
    model = load_model()
except FileNotFoundError:
    st.warning("Model file not found. Train the model first using the command in the README.")
    st.stop()

with st.form("prediction_form"):
    st.subheader("Property details")
    area = st.number_input("Area (sq. ft.)", min_value=200, max_value=10000, value=1200, step=50)
    c1, c2 = st.columns(2)
    with c1:
        bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=2)
        bathrooms = st.number_input("Bathrooms", min_value=1, max_value=8, value=2)
        age = st.number_input("Property age (years)", min_value=0, max_value=150, value=5)
    with c2:
        location = st.selectbox("Location type", ["Urban", "Suburban", "Rural"])
        parking = st.number_input("Parking spaces", min_value=0, max_value=10, value=1)
    submitted = st.form_submit_button("Predict price", type="primary")

if submitted:
    row = pd.DataFrame([{
        "area_sqft": area, "bedrooms": bedrooms, "bathrooms": bathrooms,
        "property_age": age, "location": location, "parking_spaces": parking
    }])
    estimate = predict_price(model, row)
    st.success(f"Estimated price: ₹{estimate:,.0f}")
    st.caption("This is a model estimate, not a property valuation or financial advice.")
