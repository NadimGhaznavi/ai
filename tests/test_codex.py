"""The shared adapter contract is independent of any mini-app."""
from datetime import datetime, timedelta
import json
import os
import unittest
from unittest.mock import patch

from ai.interface.codex import Codex, CodexError
from tests.codex_stub import CodexStubTestCase


class CodexTests(CodexStubTestCase):
    def test_missing_or_invalid_receipt_blocks_execution(self):
        with patch("ai.interface.Accounting.Accounting._post") as post:
            for response in (None, {}, {"transaction_id": "invalid", "status": "pending"},
                             {"transaction_id": "019b2b65-90b9-4146-aa08-800000000001",
                              "status": "succeeded"}):
                post.return_value = response
                with self.assertRaises(CodexError) as failed:
                    self.ask()
                self.assertEqual(failed.exception.metrics.error_type, "accounting_unavailable")
        self.assertFalse(self.call.exists())

    def test_wrong_completion_suppresses_reply_and_never_replays(self):
        with patch("ai.interface.Accounting.Accounting._post", side_effect=[
                {"transaction_id": "019b2b65-90b9-4146-aa08-800000000001", "status": "pending"},
                {"transaction_id": "019b2b65-90b9-4146-aa08-800000000002", "status": "succeeded"}]):
            with self.assertRaises(CodexError) as failed:
                self.ask()
        self.assertIn("019b2b65-90b9-4146-aa08-800000000001", str(failed.exception))
        self.assertEqual(failed.exception.metrics.error_type, "accounting_unconfirmed")
        self.assertEqual((self.home / "calls").read_text(), "exec\n")

    def test_overrides_and_timeout(self):
        self.answer.write_text("reply")
        client = Codex(self.accounting)
        with patch.dict(os.environ, self.env):
            result = client.ask("hello", model="other", effort="high",
                                verbosity="medium", context_window=32000)
            self.assertEqual(result.response, "reply")
            m = result.metrics
            self.assertEqual((m.model, m.effort, m.verbosity, m.context_window),
                             ("other", "high", "medium", 32000))
            self.assertIsNone(m.json_decoded)
            self.assertFalse(self.log.exists())
            args, prompt, _ = json.loads(self.call.read_text())
            self.assertEqual(prompt, "hello")
            for value in ("other", 'model_reasoning_effort="high"', 'model_verbosity="medium"',
                          "model_context_window=32000"):
                self.assertIn(value, args)
            self.assertIsNone(client.context_window)
            self.answer.write_text("wait")
            with self.assertRaisesRegex(CodexError, "timed out") as error:
                client.ask("hello", timeout=1, log_path=self.log)
            m = error.exception.metrics
            self.assertTrue(m.timed_out)
            self.assertIsNone(m.exit_code)
            self.assertEqual(m.total_tokens, 120)
            self.assertEqual(json.loads(self.log.read_text())["error_type"], "timeout")

    def ask(self, **overrides):
        with patch.dict(os.environ, self.env):
            return Codex(self.accounting).ask("private prompt 🌊", **overrides)

    def test_structured_metrics_and_repeat_events(self):
        answer = '{"text":"Montréal"}'
        self.answer.write_text(answer + "\n")
        with self.events.open("a") as stream:
            stream.write("\n" + json.dumps({"type": "turn.completed", "usage": self.usage}))
        result = self.ask(schema={"type": "object"}, log_path=self.log)
        self.assertEqual(result.response, {"text": "Montréal"})
        m = result.metrics
        self.assertTrue(m.success and m.structured and m.json_decoded and m.usage_complete)
        self.assertEqual((m.auth_exit_code, m.exit_code, m.error_type), (0, 0, None))
        self.assertEqual(datetime.fromisoformat(m.timestamp_utc).utcoffset(), timedelta(0))
        self.assertEqual(m.thread_id, "019b2b65-90b9-7146-aa08-800000000001")
        self.assertEqual((m.prompt_chars, m.prompt_bytes), (16, 19))
        self.assertEqual((m.response_chars, m.response_bytes), (len(answer), len(answer) + 1))
        self.assertEqual((m.total_tokens, m.uncached_input_tokens, m.cache_write_input_tokens),
                         (120, 40, 8))
        self.assertEqual((m.cache_hit_percent, m.reasoning_percent, m.reasoning_output_tokens),
                         (60, 25, 5))
        self.assertGreater(m.auth_duration_ms, 0)
        self.assertGreater(m.exec_duration_ms, 0)
        self.assertGreaterEqual(m.duration_ms, m.auth_duration_ms + m.exec_duration_ms)
        self.assertAlmostEqual(m.output_tokens_per_second, 20000 / m.exec_duration_ms)
        row = self.journal.finish.call_args.args[0]
        self.assertEqual((row["transaction_id"], row["total_tokens"]), (result.transaction_id, 120))
        self.assertNotIn("private", repr(row))
        record = self.log.read_text()
        self.assertEqual(json.loads(record), vars(m))
        for private in ("private", "dummy", "Montr", "agent_message", "turn.completed"):
            self.assertNotIn(private, record)

    def test_unknown_partial_invalid_and_zero_usage(self):
        self.answer.write_text("ok")
        self.events.write_text("bad-json\nnull\n")
        m = self.ask().metrics
        self.assertEqual(m.malformed_events, 2)
        self.assertIsNone(m.total_tokens)
        self.assertIsNone(m.output_tokens_per_second)
        self.assertFalse(m.usage_complete)
        for usage, expected_total in [
                ({"input_tokens": 14, "output_tokens": False}, None),
                ({"input_tokens": 14, "output_tokens": -2}, None),
                ({"input_tokens": 14, "output_tokens": 2, "cached_input_tokens": 15,
                  "reasoning_output_tokens": 3}, 16)]:
            self.events.write_text(json.dumps({"type": "turn.completed", "usage": usage}))
            m = self.ask().metrics
            self.assertEqual(m.input_tokens, 14)
            self.assertEqual(m.total_tokens, expected_total)
            self.assertFalse(m.usage_complete)
            self.assertIsNone(m.cache_hit_percent)
            self.assertIsNone(m.reasoning_percent)
        zero = dict.fromkeys(self.usage, 0)
        self.events.write_text(json.dumps({"type": "turn.completed", "usage": zero}))
        m = self.ask().metrics
        self.assertTrue(m.usage_complete)
        self.assertEqual((m.total_tokens, m.uncached_input_tokens, m.output_tokens_per_second),
                         (0, 0, 0))
        self.assertIsNone(m.cache_hit_percent)
        self.assertIsNone(m.reasoning_percent)

    def test_failures_preserve_usage_and_log_only_metadata(self):
        events = self.events.read_text()
        for answer, event, kind in [
                ("private reply", "turn.failed", "turn_failed"),
                ("private reply", "error", "turn_failed"),
                ("fail", None, "exit"),
                ("no-file", None, "missing_response"),
                ("private invalid JSON", None, "invalid_json")]:
            with self.subTest(kind=kind):
                self.answer.write_text(answer)
                suffix = json.dumps({"type": event, "error": "private failure"}) if event else ""
                self.events.write_text(events + "\n" + suffix)
                with self.assertRaises(CodexError) as error:
                    self.ask(schema={"type": "object"}, log_path=self.log)
                m = error.exception.metrics
                self.assertEqual(m.error_type, kind)
                self.assertFalse(m.success)
                self.assertEqual(m.total_tokens, 120)
                self.assertEqual(m.exit_code, 7 if kind == "exit" else 0)
                self.assertIs(m.json_decoded, False if kind == "invalid_json" else None)
                self.assertNotIn("private", str(error.exception))
        self.status.write_text("Logged in using an API key")
        with self.assertRaises(CodexError) as error:
            self.ask(log_path=self.log)
        m = error.exception.metrics
        self.assertEqual(m.error_type, "auth")
        self.assertIsNone(m.exec_duration_ms)
        self.assertIsNone(m.total_tokens)
        records = self.log.read_text()
        self.assertNotIn("private", records)
        self.assertEqual(len(records.splitlines()), 6)
        self.assertTrue(all(not json.loads(line)["success"] for line in records.splitlines()))

    def test_unwritable_log_never_retries_or_masks_result(self):
        self.answer.write_text("ok")
        result = self.ask(log_path=self.home)
        self.assertEqual(result.response, "ok")
        self.assertTrue(result.metrics.log_failed)
        self.answer.write_text("fail")
        with self.assertRaises(CodexError) as error:
            self.ask(log_path=self.home)
        self.assertTrue(error.exception.metrics.log_failed)
        self.assertEqual(error.exception.metrics.error_type, "exit")
        self.assertEqual((self.home / "calls").read_text().splitlines(), ["exec", "exec"])


if __name__ == "__main__":
    unittest.main()
