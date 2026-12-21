from typing import Literal

from pydantic import BaseModel, Field, field_validator


Category = Literal[
    "account_access",
    "billing",
    "delivery",
    "returns",
    "technical_support",
    "other",
]


class TicketRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=3000,
        description="Текст обращения пользователя",
    )

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Текст обращения не может быть пустым")

        return value


class RoutingResponse(BaseModel):
    category: Category
    confidence: float = Field(ge=0, le=1)
    explanation: str
    model_version: str
    prompt_version: str
    request_id: str
