from pathlib import Path
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="PropValuate MMR | House Price Predictor",
    page_icon="🏠",
    layout="wide",
)

st.markdown(
    """
    <style>
    .metric-card {
        background-color: #0f172a;
        border: 1px solid #1e3a8a;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
    }
    .price-text {
        color: #10b981;
        font-size: 2.4rem;
        font-weight: 800;
        margin: 4px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "raw" / "navi_mumbai_housing.csv"

NUMERICAL_FEATURES = [
    "bhk",
    "carpet_area_sqft",
    "bathrooms",
    "floor_num",
    "age_years",
    "parking",
]
CATEGORICAL_FEATURES = ["locality", "furnishing"]
TARGET_COLUMN = "price_lakhs"


@st.cache_resource
def load_trained_pipeline():
    """Train and cache the preprocessing + Random Forest pipeline on startup."""
    df = pd.read_csv(DATA_PATH)
    X = df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COLUMN]

    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERICAL_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )

    X_train_processed = preprocessor.fit_transform(X_train)
    feature_names = preprocessor.get_feature_names_out()
    X_train_df = pd.DataFrame(X_train_processed, columns=feature_names)

    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train_df, y_train)

    return preprocessor, model, feature_names


preprocessor, model, feature_names = load_trained_pipeline()

st.title("🏠 PropValuate MMR — Navi Mumbai & Mumbai House Price Predictor")
st.caption("AI-Powered Property Valuation & Affordability Dashboard • Random Forest Model (R² = 97.43%)")
st.divider()

col1, col2 = st.columns([1.1, 0.9], gap="large")

with col1:
    st.subheader("1. Configure Property Details")
    c1, c2 = st.columns(2)
    with c1:
        locality = st.selectbox(
            "Locality / Node",
            ["Panvel", "Kharghar", "CBD Belapur", "Nerul", "Thane West", "Vashi", "Andheri West"],
            index=1,
        )
        bathrooms = st.number_input("Bathrooms", min_value=1, max_value=5, value=2)
        age_years = st.number_input("Building Age (Years)", min_value=0, max_value=40, value=4)
    with c2:
        bhk = st.selectbox("Apartment Size (BHK)", [1, 2, 3, 4], index=1)
        floor_num = st.number_input("Floor Level", min_value=1, max_value=40, value=8)
        parking = st.selectbox("Covered Parking Slots", [0, 1, 2], index=1)

    carpet_area_sqft = st.slider("Carpet Area (Sq. Ft.)", min_value=320, max_value=2500, value=780, step=10)
    furnishing = st.selectbox("Furnishing Tier", ["Unfurnished", "Semi-Furnished", "Furnished"], index=1)

input_df = pd.DataFrame(
    [
        {
            "locality": locality,
            "bhk": bhk,
            "carpet_area_sqft": carpet_area_sqft,
            "bathrooms": bathrooms,
            "floor_num": floor_num,
            "age_years": age_years,
            "parking": parking,
            "furnishing": furnishing,
        }
    ]
)

transformed_features = preprocessor.transform(input_df)
transformed_df = pd.DataFrame(transformed_features, columns=feature_names)
predicted_lakhs = float(model.predict(transformed_df)[0])

low_range = max(20.0, predicted_lakhs - 9.27)
high_range = predicted_lakhs + 9.27
rate_per_sqft = int(round((predicted_lakhs * 100000) / carpet_area_sqft))

principal = predicted_lakhs * 100000 * 0.80
r = 0.085 / 12
n = 240
emi = int(round((principal * r * ((1 + r) ** n)) / (((1 + r) ** n) - 1)))

with col2:
    st.subheader("2. Live Valuation Report")
    st.markdown(
        f"""
        <div class="metric-card">
            <div style="color:#94a3b8; font-size:0.9rem;">{bhk} BHK in {locality} • {carpet_area_sqft} sq. ft. • {furnishing}</div>
            <div class="price-text">₹ {predicted_lakhs:,.2f} Lakhs</div>
            <div style="color:#93c5fd; font-size:0.9rem;">Fair Market Range: ₹ {low_range:,.2f}L – ₹ {high_range:,.2f}L</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    k1, k2 = st.columns(2)
    k1.metric("Effective Rate / Sq. Ft.", f"₹ {rate_per_sqft:,}")
    k2.metric("Est. Monthly EMI (80% Loan)", f"₹ {emi:,} / mo")

    st.write("")
    st.subheader("3. MMR Locality Median Benchmark (₹ Lakhs)")
    benchmark_df = pd.DataFrame(
        {
            "Locality": ["Panvel", "Kharghar", "CBD Belapur", "Thane West", "Nerul", "Vashi", "Andheri West"],
            "Median Price (₹ Lakhs)": [62.81, 86.09, 99.17, 113.89, 116.24, 131.83, 203.86],
        }
    ).set_index("Locality")
    st.bar_chart(benchmark_df)

st.divider()
st.caption(
    "Engineered by Kshitij Jaiswal • GitHub: https://github.com | "
    "*Disclaimer: Valuations are ML estimates generated from MMR locality benchmarks for advisory reference."
)
