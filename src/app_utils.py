from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "navi_mumbai_housing.csv"

NUMERICAL_FEATURES = ["bhk", "carpet_area_sqft", "bathrooms", "floor_num", "age_years", "parking"]
CATEGORICAL_FEATURES = ["locality", "furnishing"]
TARGET_COLUMN = "price_lakhs"


@st.cache_resource
def load_data_and_model():
    df = pd.read_csv(DATA_PATH)
    X = df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, NUMERICAL_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
    ])

    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out()

    X_train_df = pd.DataFrame(X_train_proc, columns=feature_names)
    X_test_df = pd.DataFrame(X_test_proc, columns=feature_names)

    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train_df, y_train)

    y_pred = model.predict(X_test_df)
    metrics = {
        "r2": float(r2_score(y_test, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "mae": float(mean_absolute_error(y_test, y_pred)),
    }
    return df, preprocessor, model, feature_names, metrics


def calculate_emi(price_lakhs: float, down_payment_pct: int, interest_rate: float, tenure_years: int) -> int:
    loan_amt = price_lakhs * 100000 * (1 - down_payment_pct / 100.0)
    if loan_amt <= 0:
        return 0
    monthly_r = (interest_rate / 100.0) / 12.0
    n_months = tenure_years * 12
    emi = (loan_amt * monthly_r * ((1 + monthly_r) ** n_months)) / (((1 + monthly_r) ** n_months) - 1)
    return int(round(emi))


def get_leaderboard_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Model": [
                "Random Forest Regressor (Production)",
                "Ridge Regression (alpha=1.0)",
                "Linear Regression (OLS)",
                "Lasso Regression (alpha=0.1)",
                "Manual Batch Gradient Descent (NumPy)",
            ],
            "MAE (Lakhs)": [6.96, 10.65, 10.68, 10.62, None],
            "RMSE (Lakhs)": [9.27, 16.17, 16.20, 16.23, 16.44],
            "R2 Score": [0.9743, 0.9218, 0.9216, 0.9213, 0.9192],
        }
    )
