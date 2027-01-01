"""Measurements for one provider call. Never retain the prompt or answer here."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from uuid import uuid4


@dataclass
class Attempt:
    application: str
    model: str
    prompt_bytes: int
    transaction_id: str = field(default_factory=lambda: str(uuid4()))
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
