"""Run from the repository root with the test environment. Never calls real Codex."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from dataclasses import fields
from io import StringIO
import json
from pathlib import Path
import string
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai.interface.codex import CodexMetrics
from nextrel import nextrel
from tests.codex_stub import CodexStubTestCase


BATCH = [c + "leaf" for c in string.ascii_uppercase]
HEADER = "\n# Release names\n" + "-" * 58 + "\n"


class NextRelTests(CodexStubTestCase):
    def setUp(self):
        super().setUp()
        self.queue = self.home / "rels.md"
        self.history = self.home / ".local/state/ai/nextrel/release-codenames.txt"
        self.history.parent.mkdir(parents=True)
        self.history.write_text("Alder\n")
        self.answer.write_text(json.dumps({"names": BATCH}))

    def command(self, *args):
        return subprocess.run([str(Path(nextrel.__file__).resolve()), *args], cwd=self.home, env=self.env,
                              text=True, capture_output=True, timeout=10)

    def test_metrics_local_read_and_bad_arguments(self):
        original = HEADER + "| Y | Yew |\n| Z | Zebra |\n"
        self.queue.write_text(original)
        for args in [("--unknown",), ("--metrics", "extra"), ("--metrics", "--metrics")]:
            run = self.command(*args)
            self.assertEqual((run.returncode, run.stdout), (2, ""))
            self.assertIn("Usage:", run.stderr)
            self.assertEqual(self.queue.read_text(), original)
            self.assertEqual(self.history.read_text(), "Alder\n")
        run = self.command("--metrics")
        self.assertEqual((run.returncode, run.stdout, run.stderr), (0, "Yew\n", ""))
        self.assertFalse(self.call.exists())

    def read_metrics(self, stream):
        record, end = json.JSONDecoder().raw_decode(stream)
        self.assertEqual(stream[:end], json.dumps(record, indent=2))
        self.assertEqual(set(record), {f.name for f in fields(CodexMetrics)})
        self.assertEqual(record["total_tokens"], 120)
        for private in ("private", "dummy", "Choose distinctive", "Aleaf", "Zleaf"):
            self.assertNotIn(private, stream)
        return record, stream[end:].lstrip()

    def test_missing_accounting_blocks_refill_but_keeps_issued_z(self):
        (self.home / ".config/ai/nextrel/accounting.json").unlink(missing_ok=True)
        before = self.command()
        self.assertEqual((before.returncode, before.stdout), (1, ""))
        self.assertIn("accounting", before.stderr)
        self.assertEqual(self.history.read_text(), "Alder\n")
        self.assertFalse(self.queue.exists())
        self.queue.write_text(HEADER + "| Z | Zebra |\n")
        after = self.command()
        self.assertEqual((after.returncode, after.stdout), (0, "Zebra\n"))
        self.assertIn("Z issued. Refill failed", after.stderr)
        self.assertEqual(self.history.read_text(), "Alder\nZebra\n")
        self.assertFalse(self.call.exists())

    def test_metrics_on_empty_refill(self):
        run = self.command("--metrics")
        self.assertEqual((run.returncode, run.stdout), (0, "Aleaf\n"))
        record, rest = self.read_metrics(run.stderr)
        self.assertTrue(record["success"])
        self.assertEqual(rest, "")
        self.assertEqual((self.home / "calls").read_text(), "exec\n")

    def test_no_accounting_for_second_attempt_keeps_z(self):
        from ai.interface.UsageDb import UsageUnavailable
        self.journal.begin.side_effect = [None, UsageUnavailable()]
        self.queue.write_text(HEADER + "| Z | Zleaf |\n")
        with self.assertLogs(level="ERROR"):
            run = self.command()
        self.assertEqual((run.returncode, run.stdout), (0, "Zleaf\n"))
        self.assertIn("accounting", run.stderr)
        self.assertEqual(self.history.read_text(), "Alder\nZleaf\n")
        self.assertEqual(self.queue.read_text(), HEADER)
        self.assertEqual((self.home / "calls").read_text(), "exec\n")
        self.assertEqual(self.journal.finish.call_count, 1)

    def test_metrics_on_z_and_replacement(self):
        self.queue.write_text(HEADER + "| Z | Zleaf |\n")
        (self.home / "replacement").write_text(json.dumps({"names": ["Zebra"]}))
        run = self.command("--metrics")
        self.assertEqual((run.returncode, run.stdout), (0, "Zleaf\n"))
        first, rest = self.read_metrics(run.stderr)
        second, rest = self.read_metrics(rest)
        self.assertTrue(first["success"] and second["success"])
        self.assertNotEqual(first["transaction_id"], second["transaction_id"])
        self.assertEqual(self.journal.finish.call_count, 2)
        self.assertNotEqual(first["response_chars"], second["response_chars"])
        self.assertEqual(rest, "")
        self.assertEqual((self.home / "calls").read_text(), "exec\nexec\n")
        self.assertTrue(self.queue.read_text().endswith("| Z | Zebra |\n"))

    def test_metrics_on_failure_before_and_after_issue(self):
        self.answer.write_text("fail")
        self.queue.write_text(HEADER + "| Z | Zebra |\n")
        after = self.command("--metrics")
        self.assertEqual((after.returncode, after.stdout), (0, "Zebra\n"))
        before = self.command("--metrics")
        self.assertEqual((before.returncode, before.stdout), (1, ""))
        for run, diagnostic in [(after, "Z issued. Refill failed"), (before, "nextrel: codex exec")]:
            record, rest = self.read_metrics(run.stderr)
            self.assertFalse(record["success"])
            self.assertEqual((record["error_type"], record["exit_code"]), ("exit", 7))
            self.assertIn(diagnostic, rest)
        self.assertEqual(self.history.read_text(), "Alder\nZebra\n")

    def test_concurrent_issuance_without_codex(self):
        self.queue.write_text(HEADER + "| X | Xenon |\n| Y | Yew |\n| Z | Zelkova |\n")
        with ThreadPoolExecutor(2) as pool:
            runs = list(pool.map(lambda _: self.command(), range(2)))
        self.assertCountEqual([r.stdout for r in runs], ["Xenon\n", "Yew\n"])
        self.assertTrue(all(r.returncode == 0 and not r.stderr for r in runs))
        self.assertEqual(self.history.read_text(), "Alder\nXenon\nYew\n")
        self.assertEqual(self.queue.read_text(), HEADER + "| Z | Zelkova |\n")
        self.assertFalse(self.call.exists())

    def test_invalid_queue_never_replaced(self):
        for text in ("bad header", HEADER + "| X | Xenon |\n", HEADER + "| Z | Yew |\n",
                     HEADER + "| Z | Z123 |\n", HEADER + "| Z | Zlongggggg |\n",
                     HEADER + "| Y | Yew |\n| Z | Zelkova |\n"):
            with self.subTest(text=text):
                self.history.write_text(" zeLKova \n")
                self.queue.write_text(text)
                run = self.command()
                self.assertNotEqual(run.returncode, 0)
                self.assertEqual(run.stdout, "")
                self.assertEqual(self.queue.read_text(), text)
                self.assertEqual(self.history.read_text(), " zeLKova \n")
                self.assertFalse(self.call.exists())

    def test_queue_write_failure_restores_history(self):
        original = HEADER + "| Z | Zebra |\n"
        self.queue.write_text(original)
        save = nextrel.save

        def fail_queue(path, text):
            if path == self.queue:
                raise OSError("disk full")
            save(path, text)

        with patch.object(nextrel, "save", fail_queue), redirect_stdout(StringIO()) as out:
            with self.assertRaises(OSError):
                nextrel.issue(self.queue, self.history, Mock())
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(self.history.read_text(), "Alder\n")
        self.assertEqual(self.queue.read_text(), original)

    def test_failed_output_keeps_the_issued_name_recoverable(self):
        self.queue.write_text(HEADER + "| Y | Yew |\n| Z | Zebra |\n")
        with patch("builtins.print", side_effect=BrokenPipeError()):
            with self.assertRaisesRegex(OSError, "Yew recorded"):
                nextrel.issue(self.queue, self.history, Mock())
        self.assertEqual(self.history.read_text(), "Alder\nYew\n")
        self.assertEqual(self.queue.read_text(), HEADER + "| Z | Zebra |\n")

    def test_empty_queue_and_missing_history(self):
        self.queue.write_text("")
        self.history.unlink()
        run = self.command()
        self.assertNotEqual(run.returncode, 0)
        self.assertFalse(self.call.exists())
        self.history.write_text("Alder")
        run = self.command()
        self.assertEqual((run.returncode, run.stdout), (0, "Aleaf\n"))
        self.assertEqual(self.history.read_text(), "Alder\nAleaf\n")
        self.assertEqual(len(self.queue.read_text().splitlines()), 28)

    def test_rollover_and_cli_isolation(self):
        self.queue.write_text(HEADER + "| Z | Zelkova |\n")
        run = self.command()
        self.assertEqual((run.returncode, run.stdout, run.stderr), (0, "Zelkova\n", ""))
        self.assertEqual(self.history.read_text(), "Alder\nZelkova\n")
        self.assertEqual(self.queue.read_text(), HEADER + "".join(f"| {s[0]} | {s} |\n" for s in BATCH))
        args, prompt, cwd = json.loads(self.call.read_text())
        for flag in ("--ignore-user-config", "--ephemeral", "--skip-git-repo-check",
                     "--output-schema", "read-only", 'forced_login_method="chatgpt"',
                     'model_provider="openai"', "gpt-6.3-astra", 'model_reasoning_effort="low"'):
            self.assertIn(flag, args)
        self.assertNotIn("model_context_window", str(args))
        self.assertNotIn("alder", prompt.lower())
        self.assertNotIn("zelkova", prompt.lower())
        self.assertFalse(Path(cwd).exists())

    def test_failed_refill_retains_z_and_next_run_retries(self):
        self.queue.write_text(HEADER + "| Z | Zebra |\n")
        self.answer.write_text("fail")
        run = self.command()
        self.assertEqual((run.returncode, run.stdout), (0, "Zebra\n"))
        self.assertIn("Refill failed", run.stderr)
        self.assertNotIn("private transcript", run.stderr)
        self.assertEqual(self.history.read_text(), "Alder\nZebra\n")
        self.assertEqual(self.queue.read_text(), HEADER)
        self.answer.write_text(json.dumps({"names": BATCH}))
        retry = self.command()
        self.assertEqual(retry.stdout, "Aleaf\n")
        self.assertEqual(self.history.read_text(), "Alder\nZebra\nAleaf\n")
        self.assertTrue(self.queue.read_text().startswith(HEADER + "| B | Bleaf |\n"))

    def test_refuses_other_logins_and_api_keys(self):
        for status in ("Logged in using an API key", "Not logged in"):
            self.status.write_text(status)
            run = self.command()
            self.assertIn("ChatGPT sign-in required", run.stderr)
            self.assertEqual(run.stdout, "")
            self.assertFalse(self.call.exists())
            self.assertFalse(self.queue.exists())

    def test_invalid_or_reused_output_does_not_create_queue(self):
        for answer in ("oops", "{}", '{"names":[]}', *(
                json.dumps({"names": [bad] + BATCH[1:]})
                for bad in ("BleAf", "A way", "Alongggggg", "ALDER", 42))):
            with self.subTest(answer=answer):
                self.answer.write_text(answer)
                run = self.command()
                self.assertNotEqual(run.returncode, 0)
                self.assertEqual(run.stdout, "")
                self.assertFalse(self.queue.exists())
                self.assertEqual(self.history.read_text(), "Alder\n")

    def test_repair_only_colliding_initials_including_just_issued_z(self):
        self.queue.write_text(HEADER + "| Z | Zleaf |\n")
        client = Mock()
        client.ask.side_effect = [Mock(response={"names": BATCH}), Mock(response={"names": ["Zebra"]})]
        with redirect_stdout(StringIO()) as out:
            nextrel.issue(self.queue, self.history, client)
        self.assertEqual(out.getvalue(), "Zleaf\n")
        self.assertTrue(self.queue.read_text().endswith("| Z | Zebra |\n"))
        repair = client.ask.call_args.args[0]
        self.assertIn("zleaf", repair)
        self.assertNotIn("alder", repair)

if __name__ == "__main__":
    unittest.main()
