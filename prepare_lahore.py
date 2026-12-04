"""
Prepare Lahore data from zameen-updated.csv  ->  lahore_data.csv
Run:  py prepare_lahore.py
"""
import pandas as pd

df = pd.read_csv("zameen-updated.csv")
print("Original shape:", df.shape)

# 1) Keep only Lahore listings that are FOR SALE
df = df[(df["city"] == "Lahore") & (df["purpose"] == "For Sale")]
print("Lahore + For Sale:", df.shape)

# 2) 'area' column in this dataset is TEXT (like "4 Marla"), so we build
#    a numeric area in sq ft from 'Area Size' x unit (Marla / Kanal)
print("\nArea Type values:\n", df["Area Type"].value_counts())
unit = {"Marla": 272.25, "Kanal": 5445.0}   # 1 Marla = 272.25 sq ft, 1 Kanal = 20 Marla
df["area_sqft"] = pd.to_numeric(df["Area Size"], errors="coerce") * df["Area Type"].map(unit)
df["price"] = pd.to_numeric(df["price"], errors="coerce")

# 3) Build clean table with the column names Project 2 expects
out = pd.DataFrame({
    "area": df["area_sqft"],
    "bedrooms": df["bedrooms"],
    "bathrooms": df["baths"],
    "location": df["location"],
    "property_type": df["property_type"],
    "price": df["price"],
}).dropna()

# 4) Basic cleaning: valid values, remove extreme outliers (1st to 99th percentile)
out = out[(out["area"] > 0) & (out["price"] > 0) & (out["bedrooms"] >= 0) & (out["bathrooms"] >= 0)]
for col in ["price", "area"]:
    lo, hi = out[col].quantile([0.01, 0.99])
    out = out[out[col].between(lo, hi)]
out = out[(out["bedrooms"] <= 10) & (out["bathrooms"] <= 10)]

# 5) Group rare locations (<30 listings) into "Other" so one-hot stays small
counts = out["location"].value_counts()
rare = counts[counts < 30].index
out["location"] = out["location"].where(~out["location"].isin(rare), "Other")

out = out.drop_duplicates()
print("\nFinal shape:", out.shape)
print(out["property_type"].value_counts())
print("Locations:", out["location"].nunique())
print(out.describe().round(1))
out.to_csv("lahore_data.csv", index=False)
print("\nSaved lahore_data.csv")
