"""UC-03 / UC-04. Never send a prompt to a remote model."""
from http.client import HTTPConnection
from io import BytesIO
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from ai.interface.codex import Codex, CodexError
from ai.interface.Astra import ProviderFailure, read_answer
from ai.interface.Pilot import load
from ai.interface.UsageDb import UsageDb, UsageUnavailable
from ai.server.InferenceServer import Server
from tests.accounting import listener, configure


def stream(kind="response.completed", usage=None):
    response = {"id": "resp_fixture", "model": "astra-test",
                "usage": usage, "output": [{"type": "message", "content": [
                    {"type": "output_text", "text": "First light"}]}]}
    events = [{"type": "response.output_text.delta", "delta": "First"},
              {"type": kind, "response": response}]
    return BytesIO(b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events))


USAGE = {"input_tokens": 13465, "output_tokens": 44,
         "input_tokens_details": {"cached_tokens": 8576, "cache_write_tokens": 0},
         "output_tokens_details": {"reasoning_tokens": 21}}


def call(address, path="/v1/attempts", method="POST", body=b'{"model":"astra","prompt_bytes":3}',
         key="a"*40, mime="application/json"):
    conn = HTTPConnection(*address, timeout=5)
    try:
        conn.request(method, path, body if method == "POST" else None,
                     {"Content-Type": mime, "Authorization": "Bearer " + key})
        reply = conn.getresponse()
        data = reply.read()
        assert reply.getheader("Cache-Control") == "no-store"
        assert method == "HEAD" or len(data) == int(reply.getheader("Content-Length"))
        return reply.status, json.loads(data) if data else None
    finally:
        conn.close()


class InferenceTests(unittest.TestCase):
    def test_completion_and_missing_counts(self):
        a = SimpleNamespace(first_text_ms=None, timeout_seconds=120)
        self.assertEqual(read_answer(stream(usage=USAGE), a, monotonic()), "First light")
        self.assertEqual((a.total_tokens, a.cached_input_tokens, a.cache_write_input_tokens,
                          a.reasoning_output_tokens), (13509, 8576, 0, 21))
        self.assertIsNotNone(a.first_text_ms)
        b = SimpleNamespace(first_text_ms=None, timeout_seconds=120)
        read_answer(stream(usage={"input_tokens": False, "output_tokens": 0}), b, monotonic())
        self.assertIsNone(b.total_tokens)
        self.assertEqual(b.output_tokens, 0)
        self.assertIsNone(b.cached_input_tokens)

    def test_interrupted_stream_is_not_a_success(self):
        with self.assertRaisesRegex(ProviderFailure, "missing_completion"):
            partial = BytesIO(b'data: {"type":"response.created"}\n')
            read_answer(partial, SimpleNamespace(first_text_ms=None, timeout_seconds=120), monotonic())

    @patch("ai.interface.Astra.HTTPSConnection")
    def test_request_uses_registered_token_and_no_storage(self, connect):
        journal = Mock()
        conn = connect.return_value
        reply = stream(usage=USAGE)
        reply.status = 200
        conn.getresponse.return_value = reply
        with listener(journal) as address:
            result = self.client(address).ask("private input")
        self.assertEqual(result.response, "First light")
        row = journal.finish.call_args.args[0]
        self.assertEqual(row["transaction_id"], result.transaction_id)
        self.assertEqual(row["total_tokens"], 13509)
        for private in ("private input", "First light", "fixture-token"):
            self.assertNotIn(private, str(journal.mock_calls))
        method, endpoint, body, headers = conn.request.call_args.args
        self.assertEqual((method, endpoint), ("POST", "/v1/responses"))
        self.assertEqual(headers["Authorization"], "Bearer fixture-token")
        self.assertEqual(json.loads(body), {"model": "gpt-6.3-astra", "stream": True,
                                         "store": False, "input": [{"role": "user", "content": "private input"}]})
        conn.close.assert_called_once()

    def test_http_and_refusals(self):
        journal = Mock()
        with listener(journal) as address:
            self.assertEqual(call(address, "/health", "HEAD"), (200, None))
            self.assertEqual(call(address, "/missing", "GET")[0], 404)
            self.assertEqual(call(address, "/v1/inference")[0], 404)
            self.assertEqual(call(address, "/v1/attempts", "GET")[0], 405)
            self.assertEqual(call(address, key="bad")[0], 401)
            self.assertEqual(call(address, mime="text/plain")[0], 415)
            self.assertEqual(call(address, body=b"x"*65537)[0], 413)
            for body in (b'{"prompt":"x","application":"second"}', b'{"prompt":" "}', b'{', b'[]'):
                self.assertEqual(call(address, body=body)[0], 400)
            self.assertEqual(call(address, "/v1/usage?application=second", "GET")[0], 400)
            journal.begin.assert_not_called()
            with self.assertRaises(OSError):
                Server(address, None)
            journal.health.side_effect = UsageUnavailable()
            with self.assertLogs(level="ERROR"):
                self.assertEqual(call(address, "/health", "GET")[0], 503)
            journal.health.side_effect = None
            self.assertEqual(call(address, "/health", "GET")[0], 200)

    def client(self, address):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name)
        token = home / "token"
        token.write_text("fixture-token")
        return Codex(configure(home, address), access_token_file=token)

    @patch("ai.interface.Astra.HTTPSConnection")
    def test_database_failures_never_replay(self, connect):
        journal = Mock()
        with listener(journal) as address:
            client = self.client(address)
            journal.begin.side_effect = UsageUnavailable()
            with self.assertLogs(level="ERROR"), self.assertRaises(CodexError) as failure:
                client.ask("hi")
            self.assertEqual(failure.exception.metrics.error_type, "accounting_unavailable")
            connect.assert_not_called()
            journal.begin.side_effect = None
            journal.finish.side_effect = UsageUnavailable()
            reply = stream(usage=USAGE)
            reply.status = 200
            connect.return_value.getresponse.return_value = reply
            with self.assertLogs(level="ERROR"), self.assertRaises(CodexError) as failure:
                client.ask("hi")
            error = failure.exception
            self.assertEqual(error.metrics.error_type, "accounting_unconfirmed")
            self.assertIn(journal.begin.call_args.args[0].transaction_id, str(error))
            self.assertNotIn("First light", str(error))
            connect.return_value.request.assert_called_once()

    @patch("ai.interface.Astra.HTTPSConnection")
    def test_failed_turn_retains_partial_usage(self, connect):
        journal = Mock()
        reply = stream("response.failed", {"input_tokens": 42})
        reply.status = 200
        connect.return_value.getresponse.return_value = reply
        with listener(journal) as address, self.assertRaisesRegex(CodexError, "provider_incomplete"):
            self.client(address).ask("hi")
        row = journal.finish.call_args.args[0]
        self.assertEqual((row["status"], row["input_tokens"], row["total_tokens"]), ("failed", 42, None))

    def test_bad_credentials_and_cleartext_remote_block_cli(self):
        with listener(Mock()) as address:
            client = self.client(address)
            config = json.loads(client.accounting_file.read_text())
            Path(config["key_file"]).write_text("c"*40)
            with patch("ai.interface.codex.subprocess.run") as run:
                with self.assertRaisesRegex(CodexError, "enrollment"):
                    Codex(client.accounting_file).ask("hi")
                config["endpoint"] = "http://example.invalid"
                client.accounting_file.write_text(json.dumps(config))
                with self.assertRaisesRegex(CodexError, "configuration"):
                    Codex(client.accounting_file).ask("hi")
                run.assert_not_called()

    def test_outcome_boundary(self):
        journal = Mock()
        with listener(journal) as address:
            status, receipt = call(address)
            self.assertEqual(status, 201)
            fields = dict(receipt, status="succeeded", duration_ms=0)
            for extra in ({"prompt": "secret"}, {"application": "other"}, {"status": "pending"},
                          {"duration_ms": -1}, {"input_tokens": True}, {"error": "unknown"},
                          {"transaction_id": "bad"}, {"input_tokens": 2, "cached_input_tokens": 3},
                          {"input_tokens": 1, "output_tokens": 2, "total_tokens": 9}):
                self.assertEqual(call(address, "/v1/attempts/finish",
                                      body=json.dumps(fields | extra))[0], 400)
            journal.finish.assert_not_called()

    def test_config_and_shutdown(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            key = path / "key"
            key.write_text("k"*40)
            files = {"key_file": str(key)}
            config = {"database": {"unix_socket": str(path / "absent"), "user": "pilot",
                      "password_file": str(key), "database": "ai_test"},
                      "applications": {"ai": files, "duplicate": files}}
            cfg = path / "config.json"
            cfg.write_text(json.dumps(config))
            with self.assertRaises(ValueError):
                load(cfg)
            del config["applications"]["duplicate"]
            files["access_token_file"] = str(key)
            cfg.write_text(json.dumps(config))
            with self.assertRaises(ValueError):
                load(cfg)
            del files["access_token_file"]
            cfg.write_text(json.dumps(config))
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                address = sock.getsockname()
            cmd = [sys.executable, "-B", "-m", "ai.server.InferenceServer", "--config", str(cfg), "--port"]
            self.assertNotEqual(subprocess.run(cmd+["65536"], capture_output=True).returncode, 0)
            with subprocess.Popen(cmd+[str(address[1])], stderr=subprocess.PIPE) as proc:
                try:
                    for _ in range(100):
                        try:
                            self.assertEqual(call(address, "/health", "GET")[0], 503)
                            break
                        except ConnectionRefusedError:
                            sleep(0.03)
                    else:
                        self.fail("listener unavailable")
                finally:
                    proc.terminate()
                    proc.wait(timeout=4)
                self.assertEqual(proc.returncode, 0, proc.stderr.read())


@unittest.skipUnless(os.getenv("AI_TEST_DB_SOCKET"), "requires disposable ai_test with migration 001")
class JournalTests(unittest.TestCase):
    def journal(self):
        return UsageDb(dict(host="localhost", port=3306, unix_socket=os.environ["AI_TEST_DB_SOCKET"],
                            database="ai_test", user="pilot", password=""))

    @patch("ai.interface.Astra.HTTPSConnection")
    def test_application_receipt_survives_listener_replacement(self, connect):
        reply = stream(usage=USAGE)
        reply.status = 200
        connect.return_value.getresponse.return_value = reply
        with tempfile.TemporaryDirectory() as directory, listener(self.journal()) as address:
            home = Path(directory)
            token = home / "access"
            token.write_text("fixture-token")
            client = Codex(configure(home, address), access_token_file=token)
            result = client.ask("private input")
        with listener(self.journal()) as address:
            path = "/v1/usage?transaction_id=" + result.transaction_id
            row, = call(address, path, "GET")[1]["transactions"]
            self.assertEqual((row["prompt_bytes"], row["response_bytes"], row["total_tokens"]),
                             (13, 11, 13509))
            self.assertEqual(row["provider_id"], "resp_fixture")
            self.assertEqual(row["effective_model"], "astra-test")
            for private in ("private input", "First light", "fixture-token"):
                self.assertNotIn(private, repr(row))
        connect.return_value.request.assert_called_once()

    def test_usage_after_restart_and_isolation(self):
        with listener(self.journal()) as address:
            self.assertEqual(call(address, "/health", "GET")[0], 200)
            status, receipt = call(address)
            self.assertEqual(status, 201)
            path = "/v1/usage?transaction_id=" + receipt["transaction_id"]
            self.assertEqual(call(address, path, "GET")[1]["transactions"][0]["status"], "pending")
            finish = "/v1/attempts/finish"
            body = json.dumps(dict(receipt, status="succeeded", duration_ms=0,
                                   input_tokens=13465, output_tokens=44))
            self.assertEqual(call(address, finish, body=body, key="b"*40)[0], 404)
            self.assertEqual(call(address, finish, body=body)[0], 200)
            self.assertEqual(call(address, finish, body=body)[0], 404)
            _, failed = call(address)
            failure = dict(failed, status="failed", error="provider_timeout", duration_ms=1)
            self.assertEqual(call(address, finish, body=json.dumps(failure))[0], 200)
        with listener(self.journal()) as address:
            self.assertEqual(call(address, path, "GET", key="b"*40)[0], 404)
            self.assertEqual(call(address, "/v1/usage", "GET", key="b"*40)[1]["transactions"], [])
            row, = call(address, path, "GET")[1]["transactions"]
            self.assertEqual((row["application"], row["total_tokens"], row["status"]),
                             ("ai", 13509, "succeeded"))
            latest = call(address, "/v1/usage", "GET")[1]["transactions"][0]
            self.assertEqual(latest["transaction_id"], failed["transaction_id"])
            self.assertEqual(latest["error"], "provider_timeout")
            self.assertIsNone(latest["total_tokens"])
