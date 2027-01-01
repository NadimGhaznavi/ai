"""Authenticate before selecting the caller's provider registration or reading history."""
from datetime import datetime, timezone
from hmac import compare_digest
from time import monotonic

from ai.entity.Attempt import Attempt, ProviderFailure
from ai.interface.UsageDb import UsageUnavailable


class Inference:
    def __init__(self, journal, clients):
        self.journal = journal
        self.clients = clients

    def authenticate(self, authorization):
        if authorization.isascii():
            for name, (key, _) in self.clients.items():
                if compare_digest(authorization, "Bearer " + key):
                    return name
        return None

    def ask(self, application, prompt):
        attempt = Attempt(application, len(prompt.encode()))
        self.journal.begin(attempt)
        started = monotonic()
        result = {"transaction_id": attempt.transaction_id}
        try:
            result["answer"] = self.clients[application][1].ask(prompt, attempt, started)
            attempt.response_bytes = len(result["answer"].encode())
            attempt.status = "succeeded"
        except ProviderFailure as exc:
            attempt.status = "failed"
            attempt.error = result["error"] = str(exc)
        attempt.duration_ms = round((monotonic() - started) * 1000)
        attempt.finished_at = datetime.now(timezone.utc)
        try:
            self.journal.finish(attempt)
        except UsageUnavailable:
            return {"transaction_id": attempt.transaction_id, "error": "accounting_unconfirmed"}
        return result

    def usage(self, application, transaction_id=None):
        return self.journal.usage(application, transaction_id)
