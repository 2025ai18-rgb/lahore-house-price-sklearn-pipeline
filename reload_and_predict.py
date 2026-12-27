"""Viva demo for Project 2: reload the saved Pipeline with joblib and predict one new house.
Run (from the Project2 folder):  py reload_and_predict.py
"""
import joblib
import pandas as pd

# 1) reload the whole saved Pipeline (preprocessing + model) from disk
model = joblib.load("project2_outputs/house_price_pipeline.joblib")
print("Steps in the loaded Pipeline:", list(model.named_steps))

# 2) one new house, with the same 5 columns the model was trained on (area is in sq ft)
new_house = pd.DataFrame([{
    "area": 2700.0,
    "bedrooms": 4,
    "bathrooms": 4,
    "location": "DHA Defence",
    "property_type": "House",
}])

# 3) the Pipeline preprocesses the row itself, then predicts (price comes back in PKR)
price = model.predict(new_house)[0]
print(f"Predicted price: PKR {price:,.0f}  ({price / 1e7:.2f} Crore)")
