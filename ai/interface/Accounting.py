"""Per-application client for the private accounting service. No retries."""
from http.client import HTTPConnection, HTTPSConnection, HTTPException
import json
from pathlib import Path
import re
from urllib.parse import urlsplit
from uuid import UUID

from ai.constants.DInference import DInference as D


class AccountingError(Exception):
    """The service did not confirm the requested write."""


class Accounting:
    def __init__(self, config_file):
        try:
            config = json.loads(Path(config_file).read_text())
            url = urlsplit(config["endpoint"])
            key_file = Path(config["key_file"])
            if (not url.hostname or url.username is not None or url.path not in ("", "/")
                    or url.query or url.fragment or url.port == 0 or not key_file.is_absolute()):
                raise ValueError
            if url.scheme == "https":
                self.connection = HTTPSConnection
            elif url.scheme == "http" and url.hostname == "127.0.0.1":
                self.connection = HTTPConnection
            else:
                raise ValueError
            self.host, self.port = url.hostname, url.port
            self.key = key_file.read_text().strip()
            if not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", self.key):
                raise ValueError
        except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
            raise AccountingError("Check accounting configuration and caller key") from None

    def _post(self, path, fields, status):
        try:
            conn = self.connection(self.host, self.port, timeout=D.READ_TIMEOUT)
            try:
                conn.request("POST", path, json.dumps(fields, allow_nan=False).encode(),
                             {"Content-Type": "application/json", "Authorization": "Bearer " + self.key})
                with conn.getresponse() as reply:
                    if reply.status != status or reply.headers.get_content_type() != "application/json":
                        raise AccountingError("Check accounting service and application enrollment")
                    raw = reply.read(1025)
                    if len(raw) > 1024:
                        raise ValueError
                    return json.loads(raw)
            finally:
                conn.close()
        except (OSError, HTTPException, ValueError, RecursionError):
            raise AccountingError("No valid accounting acknowledgement") from None

    def begin(self, metrics):
        reply = self._post(D.BEGIN, {"model": metrics.model, "prompt_bytes": metrics.prompt_bytes}, 201)
        try:
            key = reply["transaction_id"]
            if (not isinstance(key, str) or str(UUID(key, version=4)) != key
                    or reply != {"transaction_id": key, "status": "pending"}):
                raise ValueError
        except (TypeError, KeyError, ValueError):
            raise AccountingError("Invalid accounting receipt") from None
        metrics.transaction_id = key

    def finish(self, metrics):
        status = "succeeded" if metrics.success else "failed"
        receipt = {"transaction_id": metrics.transaction_id, "status": status}
        fields = {name: getattr(metrics, name) for name in (
            "effective_model", "provider_id", "first_text_ms", "response_bytes",
            "input_tokens", "cached_input_tokens", "cache_write_input_tokens",
            "output_tokens", "reasoning_output_tokens", "total_tokens")}
        fields.update(receipt, error=metrics.error_type, duration_ms=round(metrics.duration_ms))
        if self._post(D.FINISH, fields, 200) != receipt:
            raise AccountingError("Invalid accounting completion")
