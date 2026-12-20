from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def train_and_evaluate(
    processed_dir: str = "data/processed",
    model_dir: str = "models",
):
    # 1. Load preprocessed train and test datasets
    X_train = pd.read_csv(Path(processed_dir) / "X_train.csv")
    X_test = pd.read_csv(Path(processed_dir) / "X_test.csv")
    y_train = pd.read_csv(Path(processed_dir) / "y_train.csv").values.ravel()
    y_test = pd.read_csv(Path(processed_dir) / "y_test.csv").values.ravel()

    # 2. Define candidate regression models
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression (alpha=1.0)": Ridge(alpha=1.0),
        "Lasso Regression (alpha=0.1)": Lasso(alpha=0.1),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=100, random_state=42),
    }

    results = []
    best_model = None
    best_model_name = ""
    best_r2 = -float("inf")

    # 3. Train and evaluate each model on unseen test data
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        results.append({"Model": name, "MAE (Lakhs)": mae, "RMSE (Lakhs)": rmse, "R2 Score": r2})

        if r2 > best_r2:
            best_r2 = r2
            best_model = model
            best_model_name = name

    # 4. Display leaderboard
    results_df = pd.DataFrame(results).sort_values(by="R2 Score", ascending=False)
    print("=== Model Evaluation Leaderboard (Test Set) ===")
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # 5. Persist the best model artifact for Flask API deployment
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    best_model_path = Path(model_dir) / "best_model.joblib"
    joblib.dump(best_model, best_model_path)
    print(f"\nSaved best model ({best_model_name}) to: {best_model_path}")

if __name__ == "__main__":
    train_and_evaluate()
