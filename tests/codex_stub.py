"""Temporary home and recording Codex executable shared by offline tests."""
import json
import os
from pathlib import Path
import tempfile
import unittest

from tests.accounting import serve_accounting


STUB = r'''#!/usr/bin/env python3
import json, os, sys, time
from pathlib import Path
home = Path.home()
args = sys.argv[1:]
assert not any(k.startswith(("OPENAI_", "CODEX_", "AZURE_")) for k in os.environ)
if args == ["login", "status"]:
    print((home / "status").read_text(), file=sys.stderr)
    sys.exit(0)
assert args[0] == "exec" and args[-1] == "-" and "--json" in args
assert Path.cwd() != home and not (Path.cwd() / "release-codenames.txt").exists()
(home / "call").write_text(json.dumps([args, sys.stdin.read(), str(Path.cwd())]))
with (home / "calls").open("a") as calls:
    calls.write("exec\n")
print((home / "events").read_text(), flush=True)
answer = (home / "answer").read_text()
if (home / "replacement").exists() and (home / "calls").read_text().count("exec") == 2:
    answer = (home / "replacement").read_text()
if answer == "wait":
    time.sleep(4)
if answer == "fail":
    print("private transcript", file=sys.stderr)
    sys.exit(7)
if "--output-schema" in args:
    json.loads(Path(args[args.index("--output-schema")+1]).read_text())
if answer == "no-file":
    sys.exit(0)
Path(args[args.index("--output-last-message")+1]).write_text(answer)
'''


class CodexStubTestCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        serve_accounting(self)
        self.answer = self.home / "answer"
        self.answer.write_text("reply")
        self.events = self.home / "events"
        self.log = self.home / "metrics.jsonl"
        self.usage = dict(input_tokens=100, cached_input_tokens=60, cache_write_input_tokens=8,
                          output_tokens=20, reasoning_output_tokens=5)
        self.events.write_text("\n".join(map(json.dumps, [
            {"type": "thread.started", "thread_id": "019b2b65-90b9-7146-aa08-800000000001"},
            {"type": "turn.started"},
            {"type": "item.completed", "item": {"type": "agent_message", "text": "private item"}},
            {"type": "turn.completed", "usage": self.usage},
        ])))
        self.status = self.home / "status"
        self.status.write_text("Logged in using ChatGPT")
        self.call = self.home / "call"
        stub = self.home / "codex"
        stub.write_text(STUB)
        stub.chmod(0o700)
        self.env = dict(HOME=str(self.home), PATH=f"{self.home}:{os.environ['PATH']}",
                        CODEX_API_KEY="dummy", OPENAI_API_KEY="dummy",
                        OPENAI_BASE_URL="dummy", CODEX_HOME="dummy", AZURE_OPENAI_API_KEY="dummy")
