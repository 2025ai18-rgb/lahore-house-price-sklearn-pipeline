"""
Project 2: scikit-learn ML Pipeline - Lahore House Price Prediction
-------------------------------------------------------------------
Reads the cleaned data created in Project 1 (SQLite), builds a full
preprocessing + model Pipeline, runs cross-validation and hyperparameter
search, and evaluates ONCE on a held-out test set.

Usage:
    python project2_sklearn_pipeline.py --db house_prices.db --table properties
    python project2_sklearn_pipeline.py --csv lahore_data.csv --area-unit marla
"""
# Importing libraries required for data processing, model training, and file handling.
import argparse, json, os, sqlite3, warnings
# Importing NumPy, Pandas, and Joblib for numerical operations, data handling, and model saving.
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# Importing scikit-learn tools for data splitting, cross-validation, and hyperparameter tuning.
from sklearn.model_selection import train_test_split, KFold, cross_validate, RandomizedSearchCV
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance
# Ignoring unnecessary warning messages during execution.
warnings.filterwarnings("ignore")
SEED = 42
OUT = "project2_outputs"
os.makedirs(OUT, exist_ok=True)


# ----------------------------------------------------------------- 1. LOAD
# Loading house price data from a CSV file or SQLite database.
def load_data(db, table, csv=None, area_unit="sqft"):
    if csv:
        df = pd.read_csv(csv)
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
        df = df.rename(columns={"floors": "number_floors", "type": "property_type",
                                "baths": "bathrooms", "bedroom": "bedrooms", "beds": "bedrooms",
                                "city_area": "location", "year": "year_built"})
        if area_unit == "marla":
            df["area"] = df["area"] * 272.25
        elif area_unit == "kanal":
            df["area"] = df["area"] * 5445
        print(f"Loaded CSV '{csv}': {df.shape}")
        return df
    con = sqlite3.connect(db)
    if table is None:
        tables = pd.read_sql("SELECT name FROM sqlite_master WHERE type='table'", con)["name"].tolist()
        print("Tables found:", tables)
        table = tables[0]
    df = pd.read_sql(f"SELECT * FROM {table}", con)
    con.close()
    print(f"Loaded table '{table}': {df.shape}")
    return df

# Cleaning the dataset by removing unnecessary columns and invalid price values.
def prepare(df, target="price"):
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    # drop id-like / timestamp columns
    drop = [c for c in df.columns if c in ("id", "index") or c.endswith("_id")
            or "created" in c or "timestamp" in c or "url" in c]
    df = df.drop(columns=drop)
    df = df.dropna(subset=[target])
    df = df[df[target] > 0]
    # feature engineering
    if "year_built" in df.columns:
        df["house_age"] = (pd.Timestamp.now().year - df["year_built"]).clip(lower=0)
        df = df.drop(columns=["year_built"])
    return df


# --------------------------------------------------------- 2. PIPELINE PARTS
# Separating numerical and categorical features and preparing them for the model.
def build_preprocessor(X):
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    print("Numeric:", num_cols, "\nCategorical:", cat_cols)
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])

# Creating a machine learning pipeline that combines preprocessing and the model.
def make_pipeline(preprocessor, model):
    # log-transform the target (prices are right-skewed); predictions are
    # automatically converted back to PKR by TransformedTargetRegressor
    reg = TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)
    return Pipeline([("prep", preprocessor), ("model", reg)])

# Calculating Root Mean Squared Error to measure prediction accuracy.
def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


# --------------------------------------------------------------------- MAIN
def main(db, table, csv=None, area_unit="sqft"):
    df = prepare(load_data(db, table, csv, area_unit))
    X, y = df.drop(columns=["price"]), df["price"]

    # 3. SPLIT FIRST (prevents data leakage); test set untouched until the end
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
    print(f"Train: {X_train.shape}  Test: {X_test.shape}")

    prep = build_preprocessor(X_train)
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}

    # 4. BASELINES with cross-validation (train set only)
    rows = []
    for name, model in {"Dummy (mean)": DummyRegressor(), "Ridge": Ridge()}.items():
        s = cross_validate(make_pipeline(prep, model), X_train, y_train, cv=cv, scoring=scoring)
        rows.append({"model": name, "cv_rmse": -s["test_rmse"].mean(),
                     "cv_mae": -s["test_mae"].mean(), "cv_r2": s["test_r2"].mean(), "tuned": False})

    # 5. HYPERPARAMETER SEARCH (cross-validated, train set only)
    searches = {
        "RandomForest": (RandomForestRegressor(random_state=SEED), {
            "model__regressor__n_estimators": [100, 200, 400],
            "model__regressor__max_depth": [None, 5, 10, 20],
            "model__regressor__min_samples_leaf": [1, 2, 5],
            "model__regressor__max_features": ["sqrt", 0.5, 1.0]}),
        "GradientBoosting": (GradientBoostingRegressor(random_state=SEED), {
            "model__regressor__n_estimators": [100, 200, 400],
            "model__regressor__learning_rate": [0.01, 0.05, 0.1],
            "model__regressor__max_depth": [2, 3, 5],
            "model__regressor__subsample": [0.7, 0.85, 1.0]}),
    }
    fitted = {}
    for name, (model, grid) in searches.items():
        rs = RandomizedSearchCV(make_pipeline(prep, model), grid, n_iter=15, cv=cv,
                                scoring="neg_root_mean_squared_error",
                                random_state=SEED, n_jobs=-1)
        rs.fit(X_train, y_train)
        fitted[name] = rs
        # report full CV metrics for the tuned model
        s = cross_validate(rs.best_estimator_, X_train, y_train, cv=cv, scoring=scoring)
        rows.append({"model": name + " (tuned)", "cv_rmse": -s["test_rmse"].mean(),
                     "cv_mae": -s["test_mae"].mean(), "cv_r2": s["test_r2"].mean(), "tuned": True})
        print(f"{name}: best params = {rs.best_params_}")

    cv_table = pd.DataFrame(rows).sort_values("cv_rmse")
    print("\n=== Cross-validation results (train set) ===\n", cv_table.round(3).to_string(index=False))
    cv_table.to_csv(f"{OUT}/cv_results.csv", index=False)

    # 6. FINAL EVALUATION - test set used ONCE, on the CV winner
    winner = max(fitted, key=lambda k: fitted[k].best_score_)
    final = fitted[winner].best_estimator_
    pred = final.predict(X_test)
    metrics = {"winner": winner,
               "test_rmse": rmse(y_test, pred),
               "test_mae": float(mean_absolute_error(y_test, pred)),
               "test_r2": float(r2_score(y_test, pred)),
               "test_mape_pct": float(np.mean(np.abs((y_test - pred) / y_test)) * 100),
               "best_params": {k: (v if isinstance(v, (int, float, str, type(None))) else str(v))
                               for k, v in fitted[winner].best_params_.items()}}
    print("\n=== FINAL TEST SET RESULTS ===")
    print(json.dumps(metrics, indent=2))
    json.dump(metrics, open(f"{OUT}/test_metrics.json", "w"), indent=2)

    # 7. PLOTS
    plt.figure(figsize=(5, 5))
    plt.scatter(y_test, pred, alpha=0.5)
    lim = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]
    plt.plot(lim, lim, "r--"); plt.xlabel("Actual price"); plt.ylabel("Predicted price")
    plt.title("Predicted vs Actual"); plt.tight_layout(); plt.savefig(f"{OUT}/pred_vs_actual.png", dpi=150); plt.close()

    resid = y_test - pred
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].scatter(pred, resid, alpha=0.5); ax[0].axhline(0, color="r", ls="--")
    ax[0].set_xlabel("Predicted"); ax[0].set_ylabel("Residual"); ax[0].set_title("Residuals vs Predicted")
    ax[1].hist(resid, bins=30); ax[1].set_title("Residual distribution")
    plt.tight_layout(); plt.savefig(f"{OUT}/residuals.png", dpi=150); plt.close()
# Measuring the importance of each feature in the model's predictions.
    imp = permutation_importance(final, X_test, y_test, n_repeats=10, random_state=SEED, n_jobs=-1)
    order = np.argsort(imp.importances_mean)
    plt.figure(figsize=(6, 4))
    plt.barh(np.array(X_test.columns)[order], imp.importances_mean[order])
    plt.title("Permutation importance (test set)"); plt.tight_layout()
    plt.savefig(f"{OUT}/feature_importance.png", dpi=150); plt.close()

    # 8. SAVE the full pipeline (preprocessing + model together)
    joblib.dump(final, f"{OUT}/house_price_pipeline.joblib")
    print(f"\nSaved pipeline, metrics and plots in ./{OUT}/")

# Running the main function when this Python file is executed directly.
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="houses.db")
    ap.add_argument("--table", default=None)
    ap.add_argument("--csv", default=None, help="use a CSV file instead of the database")
    ap.add_argument("--area-unit", default="sqft", choices=["sqft", "marla", "kanal"])
    a = ap.parse_args()
    main(a.db, a.table, a.csv, a.area_unit)
