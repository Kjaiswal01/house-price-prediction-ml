import os
from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
PREPROCESSOR_PATH = BASE_DIR / "models" / "preprocessor.joblib"
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"

preprocessor = joblib.load(PREPROCESSOR_PATH)
model = joblib.load(MODEL_PATH)

REQUIRED_FIELDS = [
    "locality",
    "bhk",
    "carpet_area_sqft",
    "bathrooms",
    "floor_num",
    "age_years",
    "parking",
    "furnishing",
]

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

@app.route("/health", methods=["GET"])
def health_check():
    return jsonify({"status": "healthy", "model_loaded": True}), 200

@app.route("/predict", methods=["POST"])
def predict_price():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Request body must be valid JSON"}), 400

    missing_fields = [field for field in REQUIRED_FIELDS if field not in data]
    if missing_fields:
        return jsonify({"error": f"Missing required fields: {missing_fields}"}), 400

    try:
        if float(data["carpet_area_sqft"]) <= 0:
            return jsonify({"error": "Carpet area must be greater than 0 sq. ft."}), 400

        input_df = pd.DataFrame([data])[REQUIRED_FIELDS]
        transformed_features = preprocessor.transform(input_df)
        transformed_df = pd.DataFrame(
            transformed_features, columns=preprocessor.get_feature_names_out()
        )
        predicted_lakhs = float(model.predict(transformed_df)[0])

        return jsonify(
            {
                "locality": data["locality"],
                "bhk": int(data["bhk"]),
                "carpet_area_sqft": float(data["carpet_area_sqft"]),
                "predicted_price_lakhs": round(predicted_lakhs, 2),
                "predicted_price_crores": round(predicted_lakhs / 100.0, 4),
            }
        ), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
