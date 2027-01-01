"""Account for one application-local Codex or registered Astra request."""
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic

from ai.constants.DInference import DInference as D
from ai.interface.Accounting import Accounting, AccountingError
from ai.interface.Astra import Astra, ProviderFailure


TOKEN_FIELDS = ("input_tokens", "cached_input_tokens", "cache_write_input_tokens",
                "output_tokens", "reasoning_output_tokens")


@dataclass
class CodexMetrics:
    timestamp_utc: str
    model: str
    effort: str | None
    verbosity: str | None
    context_window: int | None
    timeout_seconds: float
    structured: bool
    prompt_chars: int
    transaction_id: str | None = None
    provider_id: str | None = None
    effective_model: str | None = None
    first_text_ms: int | None = None
    prompt_bytes: int | None = None
    response_chars: int | None = None
    response_bytes: int | None = None
    auth_duration_ms: float | None = None
    exec_duration_ms: float | None = None
    duration_ms: float = 0
    auth_exit_code: int | None = None
    exit_code: int | None = None
    timed_out: bool = False
    thread_id: str | None = None
    success: bool = False
    error_type: str | None = None
    json_decoded: bool | None = None
    malformed_events: int = 0
    input_tokens: int | None = None
    cached_input_tokens: int | None = None
    cache_write_input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_output_tokens: int | None = None
    usage_complete: bool = False
    total_tokens: int | None = None
    uncached_input_tokens: int | None = None
    cache_hit_percent: float | None = None
    reasoning_percent: float | None = None
    output_tokens_per_second: float | None = None
    log_failed: bool = False

    def read_events(self, stream):
        """One exec asks for one turn. Read usage snapshots, never sum events."""
        failed = False
        for line in stream.splitlines():
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except (ValueError, RecursionError):
                event = None
            if not isinstance(event, dict) or not isinstance(event.get("type"), str):
                self.malformed_events += 1
                continue
            kind = event["type"]
            if kind == "thread.started":
                ident = event.get("thread_id")
                if isinstance(ident, str) and re.fullmatch(r"[\w-]{1,128}", ident):
                    self.thread_id = ident
            if kind not in ("turn.completed", "turn.failed", "error"):
                continue
            failed = kind != "turn.completed"
            usage = event.get("usage")
            if isinstance(usage, dict):
                for key in TOKEN_FIELDS:
                    count = usage.get(key)
                    if type(count) is int and 0 <= count < 2**63:
                        setattr(self, key, count)
        return failed

    def finish(self, start):
        self.duration_ms = (monotonic() - start) * 1000
        inputs, outputs = self.input_tokens, self.output_tokens
        cached, reasoning = self.cached_input_tokens, self.reasoning_output_tokens
        if inputs is not None and outputs is not None:
            self.total_tokens = inputs + outputs
        if inputs is not None and cached is not None:
            if cached <= inputs:
                self.uncached_input_tokens = inputs - cached
                if inputs:
                    self.cache_hit_percent = 100 * cached / inputs
            else:
                self.cached_input_tokens = None
        if outputs is not None:
            if self.exec_duration_ms:
                self.output_tokens_per_second = 1000 * outputs / self.exec_duration_ms
            if reasoning is not None and reasoning > outputs:
                self.reasoning_output_tokens = None
            elif outputs and reasoning is not None:
                self.reasoning_percent = 100 * reasoning / outputs
        self.usage_complete = all(getattr(self, key) is not None for key in TOKEN_FIELDS)

    def log(self, log_path):
        if log_path is not None:
            try:
                with Path(log_path).open("a", encoding="utf-8") as log:
                    log.write(json.dumps(asdict(self), allow_nan=False) + "\n")
            except (OSError, TypeError, ValueError):
                # An optional sink must never turn a completed call into a retry.
                self.log_failed = True


@dataclass(frozen=True)
class CodexResult:
    response: object
    metrics: CodexMetrics

    @property
    def transaction_id(self):
        return self.metrics.transaction_id


class CodexError(RuntimeError):
    def __init__(self, message, metrics, error_type):
        super().__init__(message)
        self.metrics = metrics
        metrics.error_type = error_type


@dataclass(frozen=True)
class Codex:
    accounting_file: Path
    access_token_file: Path | None = None
    model: str = D.MODEL
    effort: str = "low"
    verbosity: str = "low"
    context_window: int | None = None
    timeout: float = D.PROVIDER_TIMEOUT
    executable: str = "codex"
    log_path: str | Path | None = None

    def ask(self, prompt: str, *, schema: dict | None = None, **overrides) -> CodexResult:
        """Return the reply and one attempt's metrics. Failures carry the same metrics."""
        cfg = replace(self, **overrides)
        registered = cfg.access_token_file is not None
        metrics = CodexMetrics(
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            model=cfg.model, effort=None if registered else cfg.effort,
            verbosity=None if registered else cfg.verbosity,
            context_window=None if registered else cfg.context_window, timeout_seconds=cfg.timeout,
            structured=schema is not None, prompt_chars=len(prompt),
        )
        try:
            if not prompt.strip() or (registered and schema is not None):
                raise CodexError("Expected a prompt and supported response format", metrics, "invalid_data")
            try:
                metrics.prompt_bytes = len(prompt.encode("utf-8"))
            except UnicodeError:
                raise CodexError("Invalid prompt encoding", metrics, "invalid_data") from None
            journal = Accounting(cfg.accounting_file)
            journal.begin(metrics)
            start = monotonic()
            try:
                if not registered:
                    response = cfg._request(prompt, schema, metrics)
                else:
                    response = Astra(cfg.access_token_file)._request(prompt, metrics, start)
                    metrics.response_chars = len(response)
                    metrics.response_bytes = len(response.encode())
                metrics.success = True
                return CodexResult(response, metrics)
            except ProviderFailure as exc:
                raise CodexError(str(exc), metrics, str(exc)) from None
            except OSError:
                raise CodexError("Cannot access Codex CLI or its files", metrics, "io") from None
            except (ValueError, TypeError, RecursionError):
                raise CodexError("Invalid Codex input or output", metrics, "invalid_data") from None
            finally:
                metrics.finish(start)
                if metrics.success or metrics.error_type:
                    journal.finish(metrics)
        except AccountingError as exc:
            if metrics.transaction_id:
                metrics.success = False
                raise CodexError(f"Unconfirmed accounting for {metrics.transaction_id}. "
                                 "Check usage before retrying.", metrics, "accounting_unconfirmed") from None
            raise CodexError(str(exc), metrics, "accounting_unavailable") from None
        finally:
            metrics.log(cfg.log_path)

    def _request(self, prompt, schema, metrics):
        # Do not inherit API keys, endpoint overrides or a parent Codex session.
        env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG") if k in os.environ}
        with TemporaryDirectory(prefix="codex-call-") as directory:
            def run(args, stdin=""):
                auth = args[0] == "login"
                started = monotonic()
                try:
                    result = subprocess.run(
                        [self.executable, *args], cwd=directory, env=env,
                        input=stdin, capture_output=True, encoding="utf-8",
                        errors="replace", timeout=self.timeout,
                    )
                except subprocess.TimeoutExpired as exc:
                    metrics.timed_out = True
                    if not auth and exc.stdout:
                        metrics.read_events(exc.stdout)
                    raise CodexError(f"Codex timed out after {self.timeout}s",
                                     metrics, "timeout") from None
                finally:
                    elapsed = (monotonic() - started) * 1000
                    if auth:
                        metrics.auth_duration_ms = elapsed
                    else:
                        metrics.exec_duration_ms = elapsed
                return result

            status = run(["login", "status"])
            metrics.auth_exit_code = status.returncode
            lines = (status.stdout + "\n" + status.stderr).splitlines()
            if status.returncode or "Logged in using ChatGPT" not in lines:
                raise CodexError("ChatGPT sign-in required. Check 'codex login status'.",
                                 metrics, "auth")

            output = Path(directory) / "answer"
            args = [
                "exec", "--json", "--ignore-user-config", "--ephemeral", "--skip-git-repo-check",
                "--sandbox", "read-only", "--model", self.model,
                "--output-last-message", str(output), "--color", "never",
                "--disable", "shell_tool", "--disable", "apps", "--disable", "hooks",
                "--disable", "multi_agent",
            ]
            options = {
                "forced_login_method": "chatgpt",
                "model_provider": "openai",
                "approval_policy": "never",
                "web_search": "disabled",
                "project_doc_max_bytes": 0,
                "model_reasoning_effort": self.effort,
                "model_verbosity": self.verbosity,
                "model_context_window": self.context_window,
            }
            for key, value in options.items():
                if value is not None:
                    args.extend(["-c", f"{key}={json.dumps(value)}"])
            if schema is not None:
                path = Path(directory) / "schema.json"
                path.write_text(json.dumps(schema), encoding="utf-8")
                args.extend(["--output-schema", str(path)])
            result = run([*args, "-"], prompt)
            metrics.exit_code = result.returncode
            failed = metrics.read_events(result.stdout)
            answer = output.read_text(encoding="utf-8").strip() if output.is_file() else None
            if answer is not None:
                metrics.response_chars = len(answer)
                metrics.response_bytes = len(answer.encode("utf-8"))
            if result.returncode:
                raise CodexError(f"codex exec exited {result.returncode}. Check model, login and usage limits.",
                                 metrics, "exit")
            if failed:
                raise CodexError("Codex reported a failed turn", metrics, "turn_failed")
            if not answer:
                raise CodexError("Codex returned no final message", metrics, "missing_response")
            if schema is None:
                return answer
            try:
                response = json.loads(answer)
            except (ValueError, RecursionError):
                metrics.json_decoded = False
                raise CodexError("Codex returned invalid JSON", metrics, "invalid_json") from None
            metrics.json_decoded = True
            return response
