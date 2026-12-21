import json
import os
import re

from dotenv import load_dotenv
from openai import OpenAI


ALLOWED_CATEGORIES = {
    "account_access",
    "billing",
    "delivery",
    "returns",
    "technical_support",
    "other",
}


class APIProvider:
    def __init__(self):
        load_dotenv()

        api_key = os.getenv("API_KEY")
        base_url = os.getenv("API_BASE_URL")
        self.model = os.getenv("MODEL_NAME")

        if not api_key:
            raise ValueError("API_KEY не найден в .env")
        if not base_url or not self.model:
            raise ValueError("Не заданы API_BASE_URL или MODEL_NAME")

        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=60,
            max_retries=2,
        )

    def classify(self, text: str, prompt: str) -> dict:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": text},
            ],
            temperature=0,
        )

        content = response.choices[0].message.content

        if not content:
            raise ValueError("Модель вернула пустой ответ")

        content = content.strip()
        content = re.sub(r"^```(?:json)?\s*", "", content)
        content = re.sub(r"\s*```$", "", content)

        try:
            result = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ValueError("Модель вернула некорректный JSON") from exc

        category = result.get("category")
        confidence = result.get("confidence")
        explanation = result.get("explanation")

        if category not in ALLOWED_CATEGORIES:
            raise ValueError(f"Недопустимая категория: {category}")

        if (
            not isinstance(confidence, (int, float))
            or isinstance(confidence, bool)
            or not 0 <= confidence <= 1
        ):
            raise ValueError("Некорректное значение confidence")

        if not isinstance(explanation, str):
            raise ValueError("Поле explanation должно быть строкой")

        return {
            "category": category,
            "confidence": float(confidence),
            "explanation": explanation,
        }
