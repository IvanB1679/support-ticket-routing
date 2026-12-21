import os
from pathlib import Path
from uuid import uuid4

from app.providers.api_provider import APIProvider
from app.providers.base import ModelProvider
from app.schemas import RoutingResponse


PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROMPT_FILES = {
    "baseline_v1": PROJECT_ROOT / "configs" / "prompts" / "baseline_v1.txt",
    "candidate_v2": PROJECT_ROOT / "configs" / "prompts" / "candidate_v2.txt",
}


class RoutingService:
    def __init__(
        self,
        provider: ModelProvider | None = None,
        prompt_version: str | None = None,
    ):
        self.provider = provider or APIProvider()

        self.prompt_version = (
            prompt_version
            or os.getenv("ACTIVE_PROMPT_VERSION", "baseline_v1")
        )

        if self.prompt_version not in PROMPT_FILES:
            raise ValueError(
                f"Неизвестная версия промпта: {self.prompt_version}"
            )

        prompt_path = PROMPT_FILES[self.prompt_version]

        if not prompt_path.exists():
            raise FileNotFoundError(
                f"Файл промпта не найден: {prompt_path}"
            )

        self.prompt = prompt_path.read_text(encoding="utf-8")

        self.model_version = getattr(
            self.provider,
            "model",
            "mock-v1",
        )

    def classify(self, text: str) -> RoutingResponse:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Текст обращения не может быть пустым")

        text = text.strip()

        max_length = int(os.getenv("MAX_TEXT_LENGTH", "3000"))

        if len(text) > max_length:
            raise ValueError(
                f"Текст превышает допустимую длину: {max_length} символов"
            )

        result = self.provider.classify(
            text=text,
            prompt=self.prompt,
        )

        return RoutingResponse(
            category=result["category"],
            confidence=result["confidence"],
            explanation=result["explanation"],
            model_version=self.model_version,
            prompt_version=self.prompt_version,
            request_id=str(uuid4()),
        )
