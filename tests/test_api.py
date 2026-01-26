from fastapi.testclient import TestClient

from src.api.app import app
from src.config.settings import MODEL_METADATA_PATH


client = TestClient(app)


SAMPLE_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 79.85,
    "TotalCharges": 958.20,
}


def test_home_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert "Welcome to CloudPilot" in response.json()["message"]


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_predict_endpoint_returns_valid_prediction():
    response = client.post("/predict", json=SAMPLE_CUSTOMER)

    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in {"Yes", "No"}
    assert 0 <= body["probability"] <= 1
    assert body["model_name"]


def test_predict_rejects_invalid_customer_input():
    invalid_customer = {**SAMPLE_CUSTOMER, "tenure": -1}

    response = client.post("/predict", json=invalid_customer)

    assert response.status_code == 422


def test_saved_model_metadata_identifies_selection_metric():
    import json

    with MODEL_METADATA_PATH.open(encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)

    import sklearn

    assert metadata["best_model"] == "Random Forest"
    assert metadata["selection_metric"] == "f1_score"
    assert metadata["scikit_learn_version"] == sklearn.__version__
    assert metadata["python_version"]
    assert metadata["metrics"]["f1_score"] > 0
