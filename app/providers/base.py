from typing import Protocol


class ModelProvider(Protocol):
    def classify(self, text: str, prompt: str) -> dict:
        """Classify a support ticket and return structured output."""
        ...
