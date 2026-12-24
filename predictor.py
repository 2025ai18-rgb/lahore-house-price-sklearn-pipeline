"""  Helper functions for the web app: load the trained pipeline and make predictions."""
from pathlib import Path
import joblib
import pandas as pd

BASE = Path(__file__).parent
# model/plots live in project2_outputs/ if that folder exists, otherwise next to this file
OUT_DIR = BASE / "project2_outputs" if (BASE / "project2_outputs").exists() else BASE
MODEL_PATH = OUT_DIR / "house_price_pipeline.joblib"
SQFT_PER_MARLA = 272.25
SQFT_PER_KANAL = 5445.0   # 20 marla


def load_model(path=MODEL_PATH):
    return joblib.load(path)


def get_options(model):
    """Read the allowed locations and property types from the fitted OneHotEncoder."""
    enc = model.named_steps["prep"].named_transformers_["cat"].named_steps["oh"]
    cat_cols = model.named_steps["prep"].transformers_[1][2]
    options = dict(zip(cat_cols, enc.categories_))
    return sorted(options["location"]), sorted(options["property_type"])


def to_sqft(value, unit):
    return value * {"Marla": SQFT_PER_MARLA, "Kanal": SQFT_PER_KANAL, "Square feet": 1.0}[unit]


def predict_price(model, area_sqft, bedrooms, bathrooms, location, property_type):
    row = pd.DataFrame([{
        "area": float(area_sqft), "bedrooms": int(bedrooms), "bathrooms": int(bathrooms),
        "location": location, "property_type": property_type,
    }])
    return float(model.predict(row)[0])


def format_pkr(price):
    """Format a price the way it is quoted in Pakistan (Crore / Lakh)."""
    if price >= 1e7:
        return f"{price / 1e7:.2f} Crore"
    return f"{price / 1e5:.1f} Lakh"
