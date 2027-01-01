"""Measurements for one provider call. Never retain the prompt or answer here."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from uuid import uuid4

from ai.constants.DInference import DInference


@dataclass
class Attempt:
    application: str
    prompt_bytes: int
    transaction_id: str = field(default_factory=lambda: str(uuid4()))
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    model: str = DInference.MODEL
    provider_id: str | None = None
    effective_model: str | None = None
    finished_at: datetime | None = None
    duration_ms: int | None = None
    first_text_ms: int | None = None
    response_bytes: int | None = None
    input_tokens: int | None = None
    cached_input_tokens: int | None = None
    cache_write_input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_output_tokens: int | None = None
    total_tokens: int | None = None
    status: str = "pending"
    error: str | None = None


class ProviderFailure(Exception):
    """Only a stable category may cross the provider boundary."""
