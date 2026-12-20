<div align="center">
  <h1>🏙️ PropValuate MMR — Navi Mumbai &amp; Mumbai House Price Predictor</h1>
  <p><b>AI-Powered Real Estate Valuation, Fair-Market Price Band &amp; Home Loan EMI Platform</b></p>

  <p>
    <a href="https://mlpredictionproject.streamlit.app/">
      <img src="https://shields.io🚀_Launch_Live_Web_App-10B981?style=for-the-badge&logo=streamlit&logoColor=white" alt="Launch Live Web App" />
    </a>
    <a href="https://github.com/Kjaiswal01">
      <img src="https://shields.io" alt="GitHub Source Code" />
    </a>
  </p>

  <p>
    <b>🌐 Live Website Link:</b> <a href="https://mlpredictionproject.streamlit.app/">https://streamlit.app</a>
  </p>
</div>

---

## 🖥️ Live Application Preview

<div align="center">
  <img src="docs/dashboard_preview.png" alt="PropValuate MMR Dashboard Preview" width="95%" />
  <br/>
  <i>Interactive Valuation Dashboard showing live property pricing, fair market negotiation range, monthly EMI estimate, and MMR locality benchmarks.</i>
</div>

---

## 💡 What Does This Project Do? (In Simple Words)

Buying or pricing a flat in **Navi Mumbai & Mumbai (MMR)** can be confusing because property rates change drastically depending on locality, carpet area, floor level, and furnishing. **PropValuate MMR** makes this effortless for home buyers, brokers, and analysts:

1. **Enter Simple Home Details:** Select a locality (*Panvel, Kharghar, CBD Belapur, Nerul, Thane West, Vashi, or Andheri West*), BHK configuration, carpet area (sq. ft.), floor, building age, parking, and furnishing status.
2. **Get an Instant AI Valuation:** Our Machine Learning model analyzes **5,000 MMR property records** to calculate the estimated price in **Lakhs & Crores (₹)** along with a safe negotiation price band (`± ₹9.27 Lakhs`).
3. **Plan Your Home Loan (EMI):** Automatically computes the rate per sq. ft., down payment amount, and estimated monthly home loan EMI so buyers know their exact monthly budget immediately.

---

## 🏗️ How It Works Under the Hood (System Architecture)

```mermaid
flowchart LR
    subgraph Step1["1. Data & Cleaning"]
        A[5,000 MMR Property Records] --> B[Clean Missing Data & Scale Features]
    end

    subgraph Step2["2. AI Model Training"]
        B --> C[Compare 5 ML Algorithms]
        C --> D[Winning Random Forest Model<br/>97.43% Accuracy]
    end

    subgraph Step3["3. Live User Experience"]
        D --> E[Streamlit Web Dashboard<br/>For Home Buyers & Clients]
        D --> F[Flask REST API<br/>For External Apps]
    end

    style Step1 fill:#0f172a,stroke:#38bdf8,color:#f8fafc
    style Step2 fill:#0f172a,stroke:#10b981,color:#f8fafc
    style Step3 fill:#0f172a,stroke:#3b82f6,color:#f8fafc
```

---

## ✨ Key Features Built Into the Platform

* **💰 Live Property Valuator:** Real-time price estimation with a **Fair Market Band** (`₹ Low – ₹ High`) based on model error bounds.
* **🏦 Interactive Home Loan EMI Calculator:** Customize down payment %, interest rate, and loan tenure to see instant monthly EMI obligations.
* **📊 MMR Market Analytics:** Interactive scatter and box plots comparing price-per-sq-ft and furnishing premiums across 7 MMR hubs.
* **⚡ Quick Demo Scenarios:** One-click presets in the sidebar (*2 BHK in Kharghar, 1 BHK in Panvel, 3 BHK in Vashi, 3 BHK in Andheri West*) for instant client demos.
* **🔌 Dual Deployment (Web App + REST API):** Includes both a user-friendly **Streamlit Dashboard** (`streamlit_app.py`) and a unit-tested **Flask JSON API** (`backend/app.py`).

---

## 📊 Model Accuracy & Benchmarking

We implemented **Linear Regression with Gradient Descent from scratch in NumPy** to verify the core mathematics, then benchmarked four production algorithms on unseen test data:

| Algorithm | Average Error (MAE) | Root Mean Squared Error (RMSE) | Accuracy (R² Score) | Status |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest Regressor** | **₹ 6.96 Lakhs** | **₹ 9.27 Lakhs** | **97.43%** | ✅ **Deployed in App** |
| Ridge Regression (`L2`) | ₹ 10.65 Lakhs | ₹ 16.17 Lakhs | 92.18% | Benchmarked |
| Linear Regression (`OLS`) | ₹ 10.68 Lakhs | ₹ 16.20 Lakhs | 92.16% | Benchmarked |
| Lasso Regression (`L1`) | ₹ 10.62 Lakhs | ₹ 16.23 Lakhs | 92.13% | Benchmarked |
| Manual Gradient Descent (`NumPy`) | — | ₹ 16.44 Lakhs | 91.92% | Built from Scratch |

---

## 📁 Project Folder Guide

```text
house-price-prediction-ml/
├── streamlit_app.py               # Main interactive web dashboard (deployed live)
├── src/
│   ├── app_utils.py               # Cached ML pipeline, EMI calculator & metrics
│   ├── data_loader.py             # Dataset generation & initial diagnostics
│   ├── preprocessing.py           # Leak-free missing value imputation & scaling
│   ├── manual_linear_regression.py # Gradient Descent implemented from scratch in NumPy
│   └── train.py                   # Multi-model training & evaluation leaderboard
├── backend/
│   ├── app.py                     # Production Flask REST API (/health & /predict)
│   ├── templates/index.html       # Standalone HTML/CSS dashboard UI
│   └── static/                    # Custom dark-navy styles & JS client
├── docs/
│   └── dashboard_preview.png      # Live application screenshot
├── notebooks/01_eda.ipynb         # Exploratory Data Analysis & correlation heatmaps
├── tests/test_api.py              # Automated API endpoint & validation tests
└── requirements.txt               # Python environment dependencies
```

---

## 🚀 How to Run Locally

```bash
# 1. Clone the repository
git clone https://github.com
cd house-price-prediction-ml

# 2. Create & activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies & launch dashboard
pip install -r requirements.txt
streamlit run streamlit_app.py
```

---

<div align="center">
  <b>Developed by <a href="https://github.com">Kshitij Jaiswal</a></b> •
  <a href="https://linkedin.com">LinkedIn</a> •
  <a href="mailto:kshitij42@gmail.com">Email</a>
  <br/><br/>
  <sub>*Disclaimer: Valuations are ML-generated estimates modeled on MMR locality benchmarks for advisory reference and portfolio demonstration.</sub>
</div>
