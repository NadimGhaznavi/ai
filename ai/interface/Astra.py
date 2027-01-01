"""Direct Responses API access using the calling application’s registration."""
from http.client import HTTPSConnection, HTTPException
import json
from time import monotonic

from ai.constants.DInference import DInference as D


class ProviderFailure(Exception):
    """Only a stable category may cross the provider boundary."""


def count(data, key):
    value = data.get(key) if isinstance(data, dict) else None
    return value if type(value) is int and 0 <= value < 2**63 else None


def measure(response, attempt):
    for key, attr, limit in (("model", "effective_model", 100), ("id", "provider_id", 200)):
        value = response.get(key)
        if isinstance(value, str) and value.isascii() and 0 < len(value) <= limit:
            setattr(attempt, attr, value)
    usage = response.get("usage")
    if not isinstance(usage, dict):
        return
    inputs = usage.get("input_tokens_details")
    outputs = usage.get("output_tokens_details")
    attempt.input_tokens = count(usage, "input_tokens")
    attempt.output_tokens = count(usage, "output_tokens")
    attempt.cached_input_tokens = count(inputs, "cached_tokens")
    attempt.cache_write_input_tokens = count(inputs, "cache_write_tokens")
    attempt.reasoning_output_tokens = count(outputs, "reasoning_tokens")
    if attempt.input_tokens is not None and attempt.output_tokens is not None:
        attempt.total_tokens = attempt.input_tokens + attempt.output_tokens
    else:
        attempt.total_tokens = count(usage, "total_tokens")


def read_answer(stream, attempt, started):
    remaining = D.MAX_STREAM
    while remaining > 0:
        line = stream.readline(remaining + 1)
        if not line:
            break
        remaining -= len(line)
        if remaining < 0 or monotonic() - started > attempt.timeout_seconds:
            raise ProviderFailure("stream_limit")
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        event = json.loads(data)
        if not isinstance(event, dict):
            raise ProviderFailure("invalid_event")
        kind = event.get("type")
        if kind == "response.output_text.delta" and event.get("delta") and attempt.first_text_ms is None:
            attempt.first_text_ms = round((monotonic() - started) * 1000)
        if kind == "error":
            raise ProviderFailure("provider_error")
        if kind not in ("response.completed", "response.failed", "response.incomplete"):
            continue
        response = event.get("response")
        if not isinstance(response, dict):
            raise ProviderFailure("invalid_response")
        measure(response, attempt)
        if kind != "response.completed" or response.get("status", "completed") != "completed":
            raise ProviderFailure("provider_incomplete")
        text = "".join(part["text"] for item in response.get("output", [])
                       if item.get("type") == "message" for part in item.get("content", [])
                       if part.get("type") == "output_text")
        if not text.strip():
            raise ProviderFailure("empty_response")
        text.encode()
        return text
    raise ProviderFailure("missing_completion")


class Astra:
    def __init__(self, token_file):
        self.token_file = token_file

    def _request(self, prompt, attempt, started):
        try:
            token = self.token_file.read_text().strip()
        except (OSError, UnicodeError):
            raise ProviderFailure("registration_unavailable") from None
        if not token or not token.isascii() or not token.isprintable() or " " in token:
            raise ProviderFailure("registration_unavailable")
        body = {"model": attempt.model, "input": [{"role": "user", "content": prompt}],
                "stream": True, "store": False}
        conn = HTTPSConnection(D.HOST, timeout=attempt.timeout_seconds)
        try:
            conn.request("POST", "/v1/responses", json.dumps(body).encode(),
                         {"Authorization": "Bearer " + token, "Content-Type": "application/json",
                          "Accept": "text/event-stream"})
            with conn.getresponse() as stream:
                if stream.status != 200:
                    raise ProviderFailure(f"provider_http_{stream.status}")
                return read_answer(stream, attempt, started)
        except TimeoutError:
            raise ProviderFailure("provider_timeout") from None
        except (OSError, HTTPException):
            raise ProviderFailure("provider_connection") from None
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
            raise ProviderFailure("invalid_response") from None
        finally:
            conn.close()
