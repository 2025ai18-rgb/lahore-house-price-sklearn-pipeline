"""Streamlit web app: Lahore House Price Predictor (uses the trained scikit-learn pipeline)."""
#Importing libraries required for the web application.
import json
from pathlib import Path

import streamlit as st

# Importing functions from predictor.py to load the model and make predictions.
from predictor import OUT_DIR, load_model, get_options, to_sqft, predict_price, format_pkr

OUT = OUT_DIR
# Setting the page title, icon, and layout of the application.
st.set_page_config(page_title="Lahore House Price Predictor", page_icon="🏠", layout="centered")


@st.cache_resource
def get_model():
    return load_model()


@st.cache_data
def get_metrics():
    path = OUT / "test_metrics.json"
    return json.loads(path.read_text()) if path.exists() else {}

# Getting the trained model, available locations, property types, and metrics.
model = get_model()
locations, property_types = get_options(model)
metrics = get_metrics()

st.title("🏠 Lahore House Price Predictor")
st.caption("Predicts the sale price of a house in Lahore with a scikit-learn pipeline "
           "(GradientBoosting) trained on Zameen.com listings.")
# Creating separate tabs for price prediction and model information.
tab_predict, tab_model = st.tabs(["Predict price", "About the model"])

with tab_predict:
    col1, col2 = st.columns(2)
    with col1:
        # Taking property area and room details as input from the user.
        unit = st.selectbox("Area unit", ["Marla", "Kanal", "Square feet"])
        default_area = {"Marla": 10.0, "Kanal": 1.0, "Square feet": 2700.0}[unit]
        area = st.number_input(f"Area ({unit})", min_value=0.5, max_value=100000.0,
                               value=default_area, step=1.0)
        bedrooms = st.number_input("Bedrooms", min_value=0, max_value=10, value=4, step=1)
        bathrooms = st.number_input("Bathrooms", min_value=0, max_value=10, value=4, step=1)
    with col2:
        default_loc = locations.index("DHA Phase 6") if "DHA Phase 6" in locations else 0
        location = st.selectbox("Location", locations, index=default_loc)
        default_type = property_types.index("House") if "House" in property_types else 0
        property_type = st.selectbox("Property type", property_types, index=default_type)
# Converting the entered property area into square feet.
    area_sqft = to_sqft(area, unit)
    st.caption(f"Area used by the model: {area_sqft:,.0f} sq ft")
# Generating the predicted house price when the user clicks the button.
    if st.button("Predict price", type="primary"):
        if area_sqft < 500 or area_sqft > 11000:
            st.warning("The model was trained on houses between about 540 and 10,900 sq ft, "
                       "so this estimate may be unreliable.")
            # Using the trained machine learning model to predict the house price.
        price = predict_price(model, area_sqft, bedrooms, bathrooms, location, property_type)
        st.success(f"Estimated price: **PKR {price:,.0f}**  ({format_pkr(price)})")
        mape = metrics.get("test_mape_pct")
        if mape:
            lo, hi = price * (1 - mape / 100), price * (1 + mape / 100)
            st.write(f"Typical error on the test set is about {mape:.0f}%, so a rough range is "
                     f"**{format_pkr(lo)} to {format_pkr(hi)}**.")
        st.caption("This is an estimate from historical listing data, not a market valuation.")
# Displaying model performance metrics and data visualizations.
with tab_model:
    st.subheader("Test set performance")
    if metrics:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("R²", f"{metrics['test_r2']:.3f}")
        c2.metric("MAE", f"{metrics['test_mae'] / 1e6:.2f}M PKR")
        c3.metric("RMSE", f"{metrics['test_rmse'] / 1e6:.2f}M PKR")
        c4.metric("MAPE", f"{metrics['test_mape_pct']:.1f}%")
    st.write("Features used: area, bedrooms, bathrooms, location and property type. "
             "The model is trained mostly on houses (about 95% of the data), the data is a few "
             "years old, and very expensive houses are usually under-predicted.")
    # Displaying saved model evaluation graphs if the image files exist.
    for name, caption in [("feature_importance.png", "Feature importance"),
                          ("pred_vs_actual.png", "Predicted vs actual price"),
                          ("residuals.png", "Residuals")]:
        if (OUT / name).exists():
            st.image(str(OUT / name), caption=caption)
