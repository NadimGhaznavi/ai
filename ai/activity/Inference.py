"""Private accounting. Only an authenticated owner may close a pending attempt."""
from datetime import datetime, timezone
from hmac import compare_digest
import re
from uuid import UUID

from ai.entity.Attempt import Attempt


def transaction_id(value):
    if not isinstance(value, str) or len(value) != 36 or str(UUID(value, version=4)) != value:
        raise ValueError("invalid_transaction_id")


def number(value, limit=2**32):
    if type(value) is not int or not 0 <= value < limit:
        raise ValueError("invalid_measurement")
    return value


def identifier(value, length):
    if not isinstance(value, str) or len(value) > length or not re.fullmatch(r"[A-Za-z0-9_.:-]+", value):
        raise ValueError("invalid_identifier")
    return value


class Inference:
    def __init__(self, journal, clients):
        self.journal = journal
        self.clients = clients

    def authenticate(self, authorization):
        if authorization.isascii():
            for name, key in self.clients.items():
                if compare_digest(authorization, "Bearer " + key):
                    return name
        return None

    def begin(self, application, data):
        if set(data) != {"model", "prompt_bytes"} or not number(data["prompt_bytes"]):
            raise ValueError("invalid_attempt")
        attempt = Attempt(application, identifier(data["model"], 100), data["prompt_bytes"])
        self.journal.begin(attempt)
        return {"transaction_id": attempt.transaction_id, "status": "pending"}

    def finish(self, application, data):
        required = {"transaction_id", "status", "duration_ms"}
        counts = {"input_tokens", "output_tokens", "cached_input_tokens",
                  "cache_write_input_tokens", "reasoning_output_tokens", "total_tokens"}
        optional = {"error", "response_bytes", "effective_model", "provider_id", "first_text_ms"}
        if not required <= data.keys() <= required | optional | counts:
            raise ValueError("invalid_outcome")
        transaction_id(data["transaction_id"])
        number(data["duration_ms"])
        if data["status"] == "failed":
            identifier(data.get("error"), 48)
        elif data["status"] != "succeeded" or data.get("error") is not None:
            raise ValueError("invalid_status")
        for key in counts | optional:
            data.setdefault(key, None)
        for key in counts:
            if data[key] is not None:
                number(data[key], 2**63)
        for key in ("response_bytes", "first_text_ms"):
            if data[key] is not None:
                number(data[key])
        for key, size in (("effective_model", 100), ("provider_id", 200)):
            if data[key] is not None:
                identifier(data[key], size)
        inputs, outputs = data["input_tokens"], data["output_tokens"]
        if inputs is not None and outputs is not None:
            total = inputs + outputs
            if data["total_tokens"] not in (None, total):
                raise ValueError("invalid_total")
            data["total_tokens"] = total
        for subset, whole in (("cached_input_tokens", inputs), ("reasoning_output_tokens", outputs)):
            if whole is not None and data[subset] is not None and data[subset] > whole:
                raise ValueError("invalid_subset")
        data.update(application=application, finished_at=datetime.now(timezone.utc))
        if not self.journal.finish(data):
            return None
        return {"transaction_id": data["transaction_id"], "status": data["status"]}

    def usage(self, application, key=None):
        if key is not None:
            transaction_id(key)
        return self.journal.usage(application, key)
