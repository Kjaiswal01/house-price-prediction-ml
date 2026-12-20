from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, jsonify, request

app = Flask(__name__)

# Load fitted preprocessor and winning ML model once at server startup
PREPROCESSOR_PATH = Path("models/preprocessor.joblib")
MODEL_PATH = Path("models/best_model.joblib")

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
        input_df = pd.DataFrame([data])[REQUIRED_FIELDS]
        transformed_features = preprocessor.transform(input_df)
        predicted_lakhs = float(model.predict(transformed_features)[0])

        return jsonify(
            {
                "locality": data["locality"],
                "bhk": data["bhk"],
                "carpet_area_sqft": data["carpet_area_sqft"],
                "predicted_price_lakhs": round(predicted_lakhs, 2),
                "predicted_price_crores": round(predicted_lakhs / 100.0, 4),
            }
        ), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
