import pandas as pd
import plotly.express as px
import streamlit as st
from src.app_utils import calculate_emi, get_leaderboard_df, load_data_and_model

st.set_page_config(
    page_title="PropValuate MMR | AI Real Estate Intelligence",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #070d19; color: #f8fafc; }
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #172554 55%, #0c4a6e 100%);
        border: 1px solid #1e3a8a; border-radius: 16px; padding: 24px 28px; margin-bottom: 20px;
    }
    .hero-tag { color: #38bdf8; font-size: 0.78rem; font-weight: 700; letter-spacing: 0.09em; }
    .hero-title { font-size: 2rem; font-weight: 800; color: #ffffff; margin: 4px 0; }
    .hero-sub { color: #cbd5e1; font-size: 0.95rem; }
    .val-card {
        background: linear-gradient(180deg, #0f172a 0%, #111827 100%);
        border: 1px solid #1e3a8a; border-radius: 16px; padding: 24px; text-align: center;
    }
    .val-price { font-size: 2.7rem; font-weight: 800; color: #10b981; margin: 6px 0; }
    .val-range {
        display: inline-block; background: rgba(56, 189, 248, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.35); color: #7dd3fc;
        padding: 4px 14px; border-radius: 999px; font-size: 0.86rem; font-weight: 600;
    }
    .kpi-box { background-color: #0f172a; border: 1px solid #1e293b; border-radius: 12px; padding: 14px; text-align: center; }
    .kpi-label { color: #94a3b8; font-size: 0.78rem; }
    .kpi-value { color: #38bdf8; font-size: 1.15rem; font-weight: 700; margin-top: 2px; }
    </style>
    """,
    unsafe_allow_html=True,
)

df, preprocessor, model, feature_names, metrics = load_data_and_model()

with st.sidebar:
    st.markdown("### Quick Demo Presets")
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
    st.markdown("### Model Telemetry")
    st.metric("Algorithm", "Random Forest (100 Trees)")
    st.metric("Test R2 Accuracy", f"{metrics['r2']*100:.2f}%")
    st.metric("Test RMSE", f"± ₹{metrics['rmse']:.2f} L")
    st.divider()
    st.markdown("**[GitHub Repository](https://github.com)**")
    st.markdown("Built by **[Kshitij Jaiswal](https://github.com)**")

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
        <div class="hero-title">PropValuate MMR</div>
        <div class="hero-sub">Instant Machine Learning property pricing, EMI affordability, and locality benchmarks across Navi Mumbai & Mumbai Suburbs.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs(["Live Property Valuator", "MMR Market Analytics", "ML Architecture & Benchmarks"])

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

        with st.expander("Customize Home Loan EMI Parameters"):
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

    with right_col:
        st.subheader("Executive Valuation Output")
        st.markdown(
            f"""
            <div class="val-card">
                <div style="color:#94a3b8; font-size:0.92rem;">{bhk} BHK in <b>{locality}</b> | {carpet_area_sqft:,} sq. ft. | {furnishing}</div>
                <div class="val-price">₹ {pred_lakhs:,.2f} Lakhs</div>
                <div style="color:#cbd5e1; font-size:0.95rem; margin-bottom:10px;">≈ ₹ {pred_lakhs/100:.4f} Crores</div>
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
        loc_medians = df.groupby("locality")["price_lakhs"].median().reset_index().sort_values("price_lakhs")
        loc_medians["Highlight"] = loc_medians["locality"].apply(lambda x: "Selected" if x == locality else "Other")
        fig_bar = px.bar(
            loc_medians, x="price_lakhs", y="locality", orientation="h", color="Highlight",
            color_discrete_map={"Selected": "#10b981", "Other": "#0284c7"},
            labels={"price_lakhs": "Median Price (₹ Lakhs)", "locality": ""},
            title=f"How {locality} Compares Across MMR Nodes",
        )
        fig_bar.update_layout(paper_bgcolor="#0f172a", plot_bgcolor="#0f172a", font_color="#e2e8f0", height=280, margin=dict(l=10, r=10, t=40, b=10), showlegend=False)
        st.plotly_chart(fig_bar, use_container_width=True)

with tab2:
    st.subheader("MMR Residential Market Insights (5,000 Properties)")
    m1, m2 = st.columns(2)
    with m1:
        fig_scatter = px.scatter(
            df.sample(800, random_state=42), x="carpet_area_sqft", y="price_lakhs", color="locality",
            title="Carpet Area vs. Property Price by Locality",
            labels={"carpet_area_sqft": "Carpet Area (Sq. Ft.)", "price_lakhs": "Price (₹ Lakhs)"},
        )
        fig_scatter.update_layout(paper_bgcolor="#0f172a", plot_bgcolor="#0f172a", font_color="#e2e8f0")
        st.plotly_chart(fig_scatter, use_container_width=True)
    with m2:
        fig_box = px.box(
            df, x="bhk", y="price_lakhs", color="furnishing",
            title="Price Distribution by BHK & Furnishing Tier",
            labels={"bhk": "Configuration (BHK)", "price_lakhs": "Price (₹ Lakhs)"},
        )
        fig_box.update_layout(paper_bgcolor="#0f172a", plot_bgcolor="#0f172a", font_color="#e2e8f0")
        st.plotly_chart(fig_box, use_container_width=True)

with tab3:
    st.subheader("End-to-End ML Pipeline & Model Evaluation")
    st.markdown(
        """
        1. **Data Ingestion (`src/data_loader.py`):** 5,000 MMR property records across 7 key nodes with realistic price-per-sq-ft distributions and missing value injection.
        2. **Leak-Free Preprocessing (`src/preprocessing.py`):** 80/20 train-test split performed prior to fitting `SimpleImputer(median)`, `StandardScaler`, and `OneHotEncoder(drop='first')`.
        3. **Algorithm Benchmarking (`src/train.py` & `src/manual_linear_regression.py`):** Implemented Batch Gradient Descent from scratch in NumPy (`R2 = 0.9192`) and benchmarked against Ridge, Lasso, and Random Forest (`R2 = 0.9743`).
        """
    )
    st.dataframe(get_leaderboard_df(), use_container_width=True, hide_index=True)

st.divider()
