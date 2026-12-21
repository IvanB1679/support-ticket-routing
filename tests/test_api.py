import importlib

import pytest
from fastapi.testclient import TestClient

import app.routing_service as routing_module


class MockProvider:
    model = "test-model"

    def classify(self, text, prompt):
        return {
            "category": "billing",
            "confidence": 0.95,
            "explanation": "Обращение связано с оплатой.",
        }


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(
        routing_module,
        "APIProvider",
        MockProvider,
    )

    import app.main as main_module
    main_module = importlib.reload(main_module)

    return TestClient(main_module.app)


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_version_endpoint(client):
    response = client.get("/version")

    assert response.status_code == 200
    assert response.json()["model_version"] == "test-model"
    assert response.json()["prompt_version"] == "baseline_v1"


def test_predict_endpoint(client):
    response = client.post(
        "/predict",
        json={"text": "Не прошла оплата заказа"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["category"] == "billing"
    assert data["confidence"] == 0.95
    assert data["model_version"] == "test-model"
    assert data["prompt_version"] == "baseline_v1"
    assert data["request_id"]


def test_predict_rejects_empty_text(client):
    response = client.post(
        "/predict",
        json={"text": "   "},
    )

    assert response.status_code == 422


def test_predict_rejects_missing_text(client):
    response = client.post(
        "/predict",
        json={},
    )

    assert response.status_code == 422
