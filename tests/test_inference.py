"""UC-03 / UC-04. Never send a prompt to a remote model."""
from contextlib import contextmanager
from http.client import HTTPConnection
from io import BytesIO
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
from threading import Thread
from time import monotonic, sleep
import unittest
from unittest.mock import Mock, patch

from ai.activity.Inference import Inference
from ai.entity.Attempt import Attempt, ProviderFailure
from ai.interface.Astra import Astra, read_answer
from ai.interface.Pilot import load
from ai.interface.UsageDb import UsageDb, UsageUnavailable
from ai.server.InferenceServer import Server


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


@contextmanager
def listener(journal, provider):
    clients = {"ai": ("a"*40, provider), "second": ("b"*40, Mock())}
    with Server(("127.0.0.1", 0), Inference(journal, clients)) as server:
        thread = Thread(target=server.serve_forever, args=(0.02,))
        thread.start()
        try:
            yield server.server_address
        finally:
            server.shutdown()
            thread.join(3)


def call(address, path="/v1/inference", method="POST", body=b'{"prompt":"private input"}',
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
        a = Attempt("ai", 2)
        self.assertEqual(read_answer(stream(usage=USAGE), a, monotonic()), "First light")
        self.assertEqual((a.total_tokens, a.cached_input_tokens, a.cache_write_input_tokens,
                          a.reasoning_output_tokens), (13509, 8576, 0, 21))
        self.assertIsNotNone(a.first_text_ms)
        b = Attempt("ai", 2)
        read_answer(stream(usage={"input_tokens": False, "output_tokens": 0}), b, monotonic())
        self.assertIsNone(b.total_tokens)
        self.assertEqual(b.output_tokens, 0)
        self.assertIsNone(b.cached_input_tokens)

    def test_interrupted_stream_is_not_a_success(self):
        with self.assertRaisesRegex(ProviderFailure, "missing_completion"):
            read_answer(BytesIO(b'data: {"type":"response.created"}\n'), Attempt("ai", 2), monotonic())

    @patch("ai.interface.Astra.HTTPSConnection")
    def test_request_uses_registered_token_and_no_storage(self, connect):
        token = Mock()
        token.read_text.return_value = "fixture-token"
        conn = connect.return_value
        reply = stream(usage=USAGE)
        reply.status = 200
        conn.getresponse.return_value = reply
        a = Attempt("ai", 2)
        self.assertEqual(Astra(token).ask("hi", a, monotonic()), "First light")
        method, endpoint, body, headers = conn.request.call_args.args
        self.assertEqual((method, endpoint), ("POST", "/v1/responses"))
        self.assertEqual(headers["Authorization"], "Bearer fixture-token")
        self.assertEqual(json.loads(body), {"model": "gpt-6.3-astra", "stream": True,
                                         "store": False, "input": [{"role": "user", "content": "hi"}]})
        conn.close.assert_called_once()

    def test_http_and_refusals(self):
        journal, provider = Mock(), Mock()
        with listener(journal, provider) as address:
            self.assertEqual(call(address, "/health", "HEAD"), (200, None))
            self.assertEqual(call(address, "/missing", "GET")[0], 404)
            self.assertEqual(call(address, "/v1/inference", "GET")[0], 405)
            self.assertEqual(call(address, key="bad")[0], 401)
            self.assertEqual(call(address, mime="text/plain")[0], 415)
            self.assertEqual(call(address, body=b"x"*65537)[0], 413)
            for body in (b'{"prompt":"x","application":"second"}', b'{"prompt":" "}', b'{', b'[]'):
                self.assertEqual(call(address, body=body)[0], 400)
            self.assertEqual(call(address, "/v1/usage?application=second", "GET")[0], 400)
            journal.begin.assert_not_called()
            provider.ask.assert_not_called()
            with self.assertRaises(OSError):
                Server(address, None)
            journal.health.side_effect = UsageUnavailable()
            with self.assertLogs(level="ERROR"):
                self.assertEqual(call(address, "/health", "GET")[0], 503)
            journal.health.side_effect = None
            self.assertEqual(call(address, "/health", "GET")[0], 200)

    def test_database_failures_never_replay(self):
        journal, provider = Mock(), Mock()
        provider.ask.return_value = "reply"
        with listener(journal, provider) as address:
            journal.begin.side_effect = UsageUnavailable()
            with self.assertLogs(level="ERROR"):
                self.assertEqual(call(address)[0], 503)
            provider.ask.assert_not_called()
            journal.begin.side_effect = None
            journal.finish.side_effect = UsageUnavailable()
            status, result = call(address)
            self.assertEqual((status, result["error"]), (503, "accounting_unconfirmed"))
            self.assertIn("transaction_id", result)
            self.assertNotIn("answer", result)
            provider.ask.assert_called_once()

    def test_failed_turn_retains_partial_usage(self):
        journal, provider = Mock(), Mock()
        provider.ask.side_effect = lambda _, a, start: read_answer(
            stream("response.failed", {"input_tokens": 42}), a, start)
        with listener(journal, provider) as address:
            status, body = call(address)
            self.assertEqual((status, body["error"]), (502, "provider_incomplete"))
        a = journal.finish.call_args.args[0]
        self.assertEqual((a.status, a.input_tokens, a.total_tokens), ("failed", 42, None))
        self.assertNotIn("private input", repr(a))

    def test_config_and_shutdown(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            key = path / "key"
            key.write_text("k"*40)
            token = path / "token"
            token.write_text("dummy")
            files = {"key_file": str(key), "access_token_file": str(token)}
            config = {"database": {"unix_socket": str(path / "absent"), "user": "pilot",
                      "password_file": str(key), "database": "ai_test"},
                      "applications": {"ai": files, "duplicate": files}}
            cfg = path / "config.json"
            cfg.write_text(json.dumps(config))
            with self.assertRaises(ValueError):
                load(cfg)
            del config["applications"]["duplicate"]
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
    def test_usage_after_restart_and_isolation(self):
        settings = dict(host="localhost", port=3306, unix_socket=os.environ["AI_TEST_DB_SOCKET"],
                        database="ai_test", user="pilot", password="")
        provider = Mock()
        provider.ask.side_effect = lambda _, a, start: read_answer(stream(usage=USAGE), a, start)
        with listener(UsageDb(settings), provider) as address:
            self.assertEqual(call(address, "/health", "GET")[0], 200)
            status, response = call(address)
            self.assertEqual(status, 200, response)
            self.assertEqual(response["answer"], "First light")
            path = "/v1/usage?transaction_id=" + response["transaction_id"]
            provider.ask.side_effect = ProviderFailure("provider_timeout")
            status, failed = call(address)
            self.assertEqual(status, 502)
        with listener(UsageDb(settings), provider) as address:
            self.assertEqual(call(address, path, "GET", key="b"*40)[0], 404)
            self.assertEqual(call(address, "/v1/usage", "GET", key="b"*40)[1]["transactions"], [])
            row, = call(address, path, "GET")[1]["transactions"]
            self.assertEqual((row["application"], row["total_tokens"], row["status"]),
                             ("ai", 13509, "succeeded"))
            self.assertNotIn("private input", repr(row))
            self.assertNotIn("First light", repr(row))
            latest = call(address, "/v1/usage", "GET")[1]["transactions"][0]
            self.assertEqual(latest["transaction_id"], failed["transaction_id"])
            self.assertEqual(latest["error"], "provider_timeout")
            self.assertIsNone(latest["total_tokens"])
