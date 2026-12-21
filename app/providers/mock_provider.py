class MockProvider:
    """Deterministic provider for automated tests only."""

    def classify(self, text: str, prompt: str) -> dict:
        text_lower = text.lower()

        rules = [
            (["парол", "войти", "вход", "аккаунт", "личный кабинет"],
             "account_access"),
            (["оплат", "списал", "платеж", "деньги", "счет"],
             "billing"),
            (["достав", "посылк", "трек", "курьер", "заказ не приехал"],
             "delivery"),
            (["возврат", "обмен", "поврежден", "неисправен", "неисправный"],
            "returns"),
            (["ошибка", "не загружается", "приложение", "сайт", "сервер"],
             "technical_support"),
        ]

        for keywords, category in rules:
            if any(word in text_lower for word in keywords):
                return {
                    "category": category,
                    "confidence": 0.90,
                    "explanation": "Категория определена тестовым правилом.",
                }

        return {
            "category": "other",
            "confidence": 0.80,
            "explanation": "Подходящее тестовое правило не найдено.",
        }
