import pandas as pd
import streamlit as st
from src.app_utils import (
    LIGHT_THEME_CSS,
    build_charts,
    calculate_emi,
    get_leaderboard_df,
    load_data_and_model,
)

st.set_page_config(
    page_title="PropValuate MMR | AI Real Estate Intelligence",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(LIGHT_THEME_CSS, unsafe_allow_html=True)

df, preprocessor, model, feature_names, metrics = load_data_and_model()

with st.sidebar:
    st.markdown("### ⚡ Quick Demo Presets")
    preset = st.radio(
        "Load a sample MMR property:",
        [
            "Custom Configuration",
            "2 BHK - Kharghar (780 sq.ft)",
            "1 BHK - Panvel (500 sq.ft)",
            "3 BHK - Vashi (1,150 sq.ft)",
            "3 BHK - Andheri West (1,200 sq.ft)",
        ],
    )
    st.divider()
    st.markdown("### 📊 Model Accuracy")
    st.metric("Algorithm", "Random Forest (100 Trees)")
    st.metric("Test R2 Accuracy", f"{metrics['r2']*100:.2f}%")
    st.metric("Test RMSE", f"± ₹{metrics['rmse']:.2f} L")
    st.divider()
    st.markdown("### 👨‍💻 Developer")
    st.markdown("Built by **Kshitij Jaiswal**")
    st.markdown("- [GitHub Profile](https://github.com/Kjaiswal01)")
    st.markdown("- [Project Repository](https://github.com/Kjaiswal01)")
    st.markdown("- [LinkedIn Profile](https://www.linkedin.com/in/kshitij-jaiswal-361460298/)")

preset_map = {
    "Custom Configuration": ("Kharghar", 2, 780, 2, 8, 4, 1, "Semi-Furnished"),
    "2 BHK - Kharghar (780 sq.ft)": ("Kharghar", 2, 780, 2, 8, 4, 1, "Semi-Furnished"),
    "1 BHK - Panvel (500 sq.ft)": ("Panvel", 1, 500, 1, 5, 2, 1, "Unfurnished"),
    "3 BHK - Vashi (1,150 sq.ft)": ("Vashi", 3, 1150, 3, 12, 7, 2, "Furnished"),
    "3 BHK - Andheri West (1,200 sq.ft)": ("Andheri West", 3, 1200, 3, 15, 5, 2, "Furnished"),
}
def_loc, def_bhk, def_area, def_bath, def_floor, def_age, def_park, def_furn = preset_map[preset]

localities_list = ["Panvel", "Kharghar", "CBD Belapur", "Nerul", "Thane West", "Vashi", "Andheri West"]
furnishing_list = ["Unfurnished", "Semi-Furnished", "Furnished"]

st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-tag">AI REAL ESTATE VALUATION & MARKET INTELLIGENCE</div>
        <div class="hero-title">🏙️ PropValuate MMR</div>
        <div class="hero-sub">Instant Machine Learning property pricing, EMI affordability, and locality benchmarks across Navi Mumbai & Mumbai Suburbs.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs(["💰 Live Property Valuator", "📊 MMR Market Analytics", "⚙️ ML Architecture & Benchmarks"])

with tab1:
    left_col, right_col = st.columns([1.05, 0.95], gap="large")

    with left_col:
        st.subheader("Configure Property Specifications")
        c1, c2 = st.columns(2)
        with c1:
            locality = st.selectbox("Location / Node", localities_list, index=localities_list.index(def_loc))
            bathrooms = st.number_input("Bathrooms", min_value=1, max_value=5, value=def_bath)
            age_years = st.number_input("Building Age (Years)", min_value=0, max_value=40, value=def_age)
        with c2:
            bhk = st.selectbox("Configuration (BHK)", [1, 2, 3, 4], index=[1, 2, 3, 4].index(def_bhk))
            floor_num = st.number_input("Floor Level", min_value=1, max_value=40, value=def_floor)
            parking = st.selectbox("Covered Parking Slots", [0, 1, 2], index=[0, 1, 2].index(def_park))

        carpet_area_sqft = st.slider("Carpet Area (Sq. Ft.)", min_value=320, max_value=2500, value=def_area, step=10)
        furnishing = st.selectbox("Furnishing Status", furnishing_list, index=furnishing_list.index(def_furn))

        with st.expander("🏦 Customize Home Loan EMI Parameters"):
            down_payment_pct = st.slider("Down Payment (%)", min_value=10, max_value=80, value=20, step=5)
            interest_rate = st.slider("Annual Interest Rate (%)", min_value=7.0, max_value=12.0, value=8.5, step=0.1)
            tenure_years = st.slider("Loan Tenure (Years)", min_value=5, max_value=30, value=20, step=5)

    input_df = pd.DataFrame([{
        "locality": locality, "bhk": bhk, "carpet_area_sqft": carpet_area_sqft,
        "bathrooms": bathrooms, "floor_num": floor_num, "age_years": age_years,
        "parking": parking, "furnishing": furnishing,
    }])
    transformed_df = pd.DataFrame(preprocessor.transform(input_df), columns=feature_names)
    pred_lakhs = float(model.predict(transformed_df)[0])

    low_est = max(20.0, pred_lakhs - metrics["rmse"])
    high_est = pred_lakhs + metrics["rmse"]
    rate_sqft = int(round((pred_lakhs * 100000) / carpet_area_sqft))
    emi = calculate_emi(pred_lakhs, down_payment_pct, interest_rate, tenure_years)
    down_lakhs = pred_lakhs * (down_payment_pct / 100.0)

    fig_bar, fig_scatter, fig_box = build_charts(df, locality)

    with right_col:
        st.subheader("Executive Valuation Output")
        st.markdown(
            f"""
            <div class="val-card">
                <div class="val-summary">{bhk} BHK in {locality} | {carpet_area_sqft:,} sq. ft. | {furnishing}</div>
                <div class="val-price">₹ {pred_lakhs:,.2f} Lakhs</div>
                <div class="val-crores">≈ ₹ {pred_lakhs/100:.4f} Crores</div>
                <div class="val-range">Fair Market Band: ₹ {low_est:,.2f}L – ₹ {high_est:,.2f}L</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.write("")
        k1, k2, k3 = st.columns(3)
        k1.markdown(f'<div class="kpi-box"><div class="kpi-label">Rate / Sq. Ft.</div><div class="kpi-value">₹ {rate_sqft:,}</div></div>', unsafe_allow_html=True)
        k2.markdown(f'<div class="kpi-box"><div class="kpi-label">Est. Monthly EMI</div><div class="kpi-value">₹ {emi:,}</div></div>', unsafe_allow_html=True)
        k3.markdown(f'<div class="kpi-box"><div class="kpi-label">Down Payment</div><div class="kpi-value">₹ {down_lakhs:.1f} L</div></div>', unsafe_allow_html=True)

        st.write("")
        st.plotly_chart(fig_bar, use_container_width=True)

with tab2:
    st.subheader("MMR Residential Market Insights (5,000 Properties)")
    m1, m2 = st.columns(2)
    with m1:
        st.plotly_chart(fig_scatter, use_container_width=True)
    with m2:
        st.plotly_chart(fig_box, use_container_width=True)

with tab3:
    st.subheader("End-to-End ML Pipeline & Model Evaluation")
    st.write("1. **Data Ingestion (`src/data_loader.py`):** 5,000 MMR property records across 7 key nodes with realistic price-per-sq-ft distributions and missing value injection.")
    st.write("2. **Leak-Free Preprocessing (`src/preprocessing.py`):** 80/20 train-test split performed prior to fitting `SimpleImputer(median)`, `StandardScaler`, and `OneHotEncoder(drop='first')`.")
    st.write("3. **Algorithm Benchmarking (`src/train.py` & `src/manual_linear_regression.py`):** Implemented Batch Gradient Descent from scratch in NumPy (`R2 = 0.9192`) and benchmarked against Ridge, Lasso, and Random Forest (`R2 = 0.9743`).")
    st.dataframe(get_leaderboard_df(), use_container_width=True, hide_index=True)

st.divider()
st.markdown(
    "Engineered by **Kshitij Jaiswal** | "
    "[GitHub Profile](https://github.com/Kjaiswal01) | "
    "[Project Repository](https://github.com/Kjaiswal01) | "
    "[LinkedIn](https://www.linkedin.com/in/kshitij-jaiswal-361460298/) | "
    "*Disclaimer: Valuations are ML-generated estimates based on benchmark MMR locality rates for portfolio demonstration and advisory reference.*"
)
