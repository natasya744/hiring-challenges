"""Configuration and token cost estimation helpers."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# USD per 1M tokens (approximate list pricing for cost logging)
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o-mini", alias="OPENAI_MODEL")
    max_retries: int = Field(default=2, alias="MAX_RETRIES")


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost for a single LLM call using per-1M token rates."""
    input_rate, output_rate = MODEL_PRICING_USD_PER_1M.get(model, (0.0, 0.0))
    return round((input_tokens * input_rate + output_tokens * output_rate) / 1_000_000, 8)
