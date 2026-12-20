import sys
from pathlib import Path

# Allow importing backend/app.py from the project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.app import app


def test_health_endpoint():
    client = app.test_client()
    response = client.get("/health")
    assert response.status_code == 200
    assert response.get_json()["status"] == "healthy"


def test_predict_valid_input():
    client = app.test_client()
    payload = {
        "locality": "Kharghar",
        "bhk": 2,
        "carpet_area_sqft": 780,
        "bathrooms": 2,
        "floor_num": 8,
        "age_years": 4,
        "parking": 1,
        "furnishing": "Semi-Furnished",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.get_json()
    assert "predicted_price_lakhs" in data
    assert data["predicted_price_lakhs"] > 20.0


def test_predict_missing_field():
    client = app.test_client()
    response = client.post("/predict", json={"locality": "Kharghar", "bhk": 2})
    assert response.status_code == 400
    assert "error" in response.get_json()


if __name__ == "__main__":
    test_health_endpoint()
    test_predict_valid_input()
    test_predict_missing_field()
    print("All API unit tests passed successfully!")
