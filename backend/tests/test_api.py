from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_health():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_overview():
    response = client.get("/api/overview")
    assert response.status_code == 200
    body = response.json()
    assert body["dataset_records"] == 10429
    assert len(body["model_summary"]) == 5


def test_predict_and_history():
    payload = {
        "temperature": 31.5,
        "humidity": 35,
        "conductivity": 585,
        "ph": 7.4,
        "nitrogen": 83,
        "phosphorus": 220,
        "potassium": 213,
    }
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["predicted_class"] in {"Excellent", "Good", "Moderate", "Poor", "Marginal"}
    assert 0 <= body["confidence"] <= 1

    history = client.get("/api/predictions")
    assert history.status_code == 200
    assert len(history.json()) >= 1


def test_invalid_prediction_input():
    response = client.post("/api/predict", json={
        "temperature": 31.5,
        "humidity": 35,
        "conductivity": 585,
        "ph": 20,
        "nitrogen": 83,
        "phosphorus": 220,
        "potassium": 213,
    })
    assert response.status_code == 422
