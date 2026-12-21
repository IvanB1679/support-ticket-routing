
from app.routing_service import RoutingService
from app.providers.mock_provider import MockProvider

service = RoutingService(
    provider=MockProvider(),
    prompt_version="baseline_v1",
)

examples = [
    "Не могу восстановить пароль от личного кабинета",
    "С карты дважды списали деньги",
    "Моя посылка задерживается",
    "Хочу вернуть неисправный товар",
    "Приложение постоянно вылетает",
    "Какой график работы поддержки?",
]

for text in examples:
    result = service.classify(text)

    print(f"\nОбращение: {text}")
    print(f"Категория: {result.category}")
    print(f"Уверенность: {result.confidence}")
    print(f"Request ID: {result.request_id}")
