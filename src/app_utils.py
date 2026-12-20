from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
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

LIGHT_THEME_CSS = """
<style>
.stApp { background-color: #f8fafc; color: #0f172a; }
section[data-testid="stSidebar"] { background-color: #f1f5f9; border-right: 1px solid #cbd5e1; }
.hero-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #0369a1 100%);
    border-radius: 16px; padding: 24px 28px; margin-bottom: 20px;
}
.hero-tag { color: #7dd3fc; font-size: 0.78rem; font-weight: 700; letter-spacing: 0.08em; }
.hero-title { font-size: 2rem; font-weight: 800; color: #ffffff; margin: 4px 0; }
.hero-sub { color: #e2e8f0; font-size: 0.95rem; }
.val-card {
    background-color: #ffffff; border: 2px solid #cbd5e1; border-top: 5px solid #047857;
    border-radius: 16px; padding: 22px; text-align: center;
}
.val-summary { color: #334155; font-size: 0.95rem; font-weight: 600; }
.val-price { font-size: 2.7rem; font-weight: 800; color: #047857; margin: 6px 0; }
.val-crores { color: #475569; font-size: 0.95rem; font-weight: 600; margin-bottom: 10px; }
.val-range {
    display: inline-block; background-color: #eff6ff; border: 1px solid #93c5fd;
    color: #1d4ed8; padding: 5px 16px; border-radius: 999px; font-size: 0.86rem; font-weight: 700;
}
.kpi-box { background-color: #ffffff; border: 1px solid #cbd5e1; border-radius: 12px; padding: 12px; text-align: center; }
.kpi-label { color: #475569; font-size: 0.8rem; font-weight: 600; }
.kpi-value { color: #0369a1; font-size: 1.15rem; font-weight: 800; margin-top: 4px; }
</style>
"""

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

def build_charts(df: pd.DataFrame, selected_locality: str):
    loc_medians = df.groupby("locality")["price_lakhs"].median().reset_index().sort_values("price_lakhs")
    loc_medians["Highlight"] = loc_medians["locality"].apply(lambda x: "Selected" if x == selected_locality else "Other")
    fig_bar = px.bar(
        loc_medians, x="price_lakhs", y="locality", orientation="h", color="Highlight",
        color_discrete_map={"Selected": "#047857", "Other": "#0284c7"},
        labels={"price_lakhs": "Median Price (₹ Lakhs)", "locality": ""},
        title=f"How {selected_locality} Compares Across MMR Nodes",
    )
    fig_bar.update_layout(paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", font_color="#0f172a", height=280, margin=dict(l=10, r=10, t=40, b=10), showlegend=False)

    fig_scatter = px.scatter(
        df.sample(800, random_state=42), x="carpet_area_sqft", y="price_lakhs", color="locality",
        title="Carpet Area vs. Property Price by Locality",
        labels={"carpet_area_sqft": "Carpet Area (Sq. Ft.)", "price_lakhs": "Price (₹ Lakhs)"},
    )
    fig_scatter.update_layout(paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", font_color="#0f172a")

    fig_box = px.box(
        df, x="bhk", y="price_lakhs", color="furnishing",
        title="Price Distribution by BHK & Furnishing Tier",
        labels={"bhk": "Configuration (BHK)", "price_lakhs": "Price (₹ Lakhs)"},
    )
    fig_box.update_layout(paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", font_color="#0f172a")
    return fig_bar, fig_scatter, fig_box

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
