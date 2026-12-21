import pytest

from app.routing_service import RoutingService


class MockProvider:
    model = "test-model"

    def classify(self, text, prompt):
        return {
            "category": "billing",
            "confidence": 0.95,
            "explanation": "Тестовая классификация обращения.",
        }


@pytest.fixture
def service():
    return RoutingService(
        provider=MockProvider(),
        prompt_version="candidate_v2",
    )


def test_classify_returns_correct_category(service):
    result = service.classify("Не прошла оплата заказа")

    assert result.category == "billing"
    assert result.confidence == 0.95


def test_response_contains_required_fields(service):
    result = service.classify("Не прошла оплата заказа")

    assert result.model_version == "test-model"
    assert result.prompt_version == "candidate_v2"
    assert result.request_id
    assert result.explanation


def test_empty_text_is_rejected(service):
    with pytest.raises(ValueError):
        service.classify("   ")


def test_too_long_text_is_rejected(service, monkeypatch):
    monkeypatch.setenv("MAX_TEXT_LENGTH", "10")

    with pytest.raises(ValueError):
        service.classify("Очень длинное тестовое обращение")
