"""Exercise the installed CLI in a disposable home, without a real Codex call."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from tests.accounting import serve_accounting
from scripts.install import Installation, MANIFEST, VERSION_MARKER


ROOT = Path(__file__).resolve().parents[1]
QUEUE = "\n# Release names\n----\n| X | Xyzz |\n| Y | Yzzz |\n| Z | Zzzz |\n"


class InstallationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.home = root / "home"
        self.home.mkdir()
        self.dest = root / "installed tools"
        self.checkout = root / "source"
        self.checkout.mkdir()
        for name in ("bin", "ai", "nextrel", "scripts"):
            shutil.copytree(ROOT / name, self.checkout / name)
        self.queue = self.home / "rels.md"
        self.queue.write_text(QUEUE)
        self.history = self.home / ".local/state/ai/nextrel/release-codenames.txt"
        self.old = self.home / "previous.txt"
        self.old.write_text("Birch\nUniquexyz\n")
        self.marker = self.dest / VERSION_MARKER
        self.cli = self.dest / "bin/nextrel"

    def apply(self, action, check=False):
        with redirect_stdout(StringIO()):
            Installation(self.checkout, destination=self.dest).apply(action, check=check)

    def command(self, *args, success=True):
        result = subprocess.run([self.cli, *args], cwd=self.home, text=True, capture_output=True,
                                env=dict(HOME=str(self.home), PATH=f"{self.home}:/usr/bin:/bin",
                                         PYTHONPATH="/missing", PYTHONHOME="/missing"), timeout=10)
        self.assertEqual(result.returncode == 0, success, result.stderr)
        return result

    def test_full_lifecycle(self):
        version = Installation(self.checkout, destination=self.dest).metadata["VERSION"]
        self.apply("install", check=True)
        self.assertFalse(self.dest.exists())
        with self.assertRaisesRegex(ValueError, "No installation"):
            self.apply("upgrade")
        self.apply("install")
        self.assertEqual(self.marker.read_text(), version + "\n")
        self.assertTrue(json.loads((self.dest / MANIFEST).read_text())["venv_owned"])
        self.assertFalse((self.dest / "nextrel/test_nextrel.py").exists())
        self.assertFalse(self.history.exists())
        seed = self.dest / "nextrel/release-codenames.txt"
        original = seed.read_bytes()
        hidden = self.checkout.rename(self.checkout.with_name("offline"))
        self.assertIn("--init-history", self.command(success=False).stderr)
        self.assertEqual(self.command("--init-history", self.old.name).stdout, "")
        self.assertEqual(self.history.stat().st_mode & 0o777, 0o600)
        names = self.history.read_text().splitlines()
        self.assertEqual(names.count("Birch"), 1)
        self.assertIn("Uniquexyz", names)
        self.assertEqual(self.queue.read_text(), QUEUE)
        first = self.command("--metrics")
        self.assertEqual((first.stdout, first.stderr), ("Xyzz\n", ""))
        self.assertEqual(seed.read_bytes(), original)
        self.assertIn("refusing", self.command("--init-history", success=False).stderr)
        hidden.rename(self.checkout)
        self.apply("install")
        constants = self.checkout / "ai/constants/DAI.py"
        constants.write_text(constants.read_text().replace(f'"{version}"', '"9.8.7-test"'))
        self.apply("upgrade", check=True)
        self.assertEqual(self.marker.read_text(), version + "\n")
        self.apply("upgrade")
        self.assertEqual(self.marker.read_text(), "9.8.7-test\n")
        self.assertEqual(self.command().stdout, "Yzzz\n")
        saved = self.history.read_bytes(), self.queue.read_bytes()
        self.apply("uninstall", check=True)
        self.assertTrue(self.cli.exists())
        self.apply("uninstall")
        self.apply("uninstall")
        self.assertFalse(self.dest.exists())
        self.apply("install")
        self.assertEqual((self.history.read_bytes(), self.queue.read_bytes()), saved)
        self.assertEqual(self.old.read_text(), "Birch\nUniquexyz\n")

    def install_stub(self):
        serve_accounting(self)
        stub = self.home / "codex"
        stub.write_text("""#!/usr/bin/python3
import json, pathlib, string, sys
if sys.argv[1:] == ["login", "status"]:
    print("Logged in using ChatGPT")
else:
    assert sys.argv[1] == "exec" and sys.stdin.read()
    output = pathlib.Path(sys.argv[sys.argv.index("--output-last-message") + 1])
    answer = json.dumps({"names": [c + "testxyz" for c in string.ascii_uppercase]})
    output.write_text(answer if "--output-schema" in sys.argv else "plain text")
""")
        stub.chmod(0o700)

    def test_shared_adapter_without_nextrel(self):
        self.install_stub()
        (self.checkout / "nextrel").rename(self.home / "unused")
        (self.checkout / "sample.py").write_text(
            "import sys\nfrom pathlib import Path\nfrom ai.interface.codex import Codex\n"
            "if '--help' not in sys.argv: print(Codex(Path.home()/'.config/ai/nextrel/accounting.json').ask('test').response)\n")
        launcher = self.checkout / "bin/sample"
        launcher.write_text('#!/bin/bash\ncd "$(dirname "$0")/.." || exit 1\n'
                            'exec .venv/bin/python -EsB -m sample "$@"\n')
        launcher.chmod(0o755)
        with patch("scripts.install.APPS", {"sample": ("sample.py",)}):
            self.apply("install")
        self.checkout.rename(self.checkout.with_name("offline"))
        self.assertFalse((self.dest / "nextrel").exists())
        self.cli = self.dest / "bin/sample"
        self.assertEqual(self.command().stdout, "plain text\n")
        self.assertFalse(self.history.exists())
        self.assertEqual(self.queue.read_text(), QUEUE)

    def test_upgrade_replaces_owned_private_adapter(self):
        self.apply("install")
        legacy = self.dest / "nextrel/codex_call.py"
        shared = self.dest / "ai/interface/codex.py"
        shared.rename(legacy)
        manifest = self.dest / MANIFEST
        record = json.loads(manifest.read_text())
        record["files"].remove("ai/interface/codex.py")
        record["files"].append("nextrel/codex_call.py")
        manifest.write_text(json.dumps(record))
        self.apply("upgrade")
        self.assertFalse(legacy.exists())
        self.assertTrue(shared.is_file())
        self.assertIn("--metrics", self.command("--help").stdout)

    def test_installed_refill_without_checkout(self):
        self.apply("install")
        self.checkout.rename(self.checkout.with_name("offline"))
        self.queue.unlink()
        self.install_stub()
        self.command("--init-history")
        run = self.command("--metrics")
        self.assertEqual(run.stdout, "Atestxyz\n")
        self.assertTrue(json.loads(run.stderr)["success"])
        self.assertEqual(json.loads(run.stderr)["transaction_id"],
                         self.journal.finish.call_args.args[0]["transaction_id"])
        self.assertFalse((self.dest / "ai/interface/UsageDb.py").exists())
        self.assertEqual(self.history.read_text().splitlines()[-1], "Atestxyz")
        self.assertEqual(self.queue.read_text().splitlines()[3], "| B | Btestxyz |")

    def test_invalid_import_does_not_consume_a_name(self):
        self.apply("install")
        for invalid in ("", "abc\nABC\n", "two words\n", "Yzzz\n"):
            self.old.write_text(invalid)
            self.command("--init-history", str(self.old), success=False)
            self.assertFalse(self.history.exists())
            self.assertEqual(self.queue.read_text(), QUEUE)
        self.command("--init-history")
        self.assertEqual(self.history.read_bytes(), (self.dest / "nextrel/release-codenames.txt").read_bytes())

    def test_failed_launcher_keeps_previous_version_and_preserves_foreign_files(self):
        self.apply("install")
        other = self.dest / "notes"
        other.write_text("keep")
        self.marker.write_text("previous\n")
        (self.checkout / "bin/nextrel").write_text("#!/bin/bash\nexit 1\n")
        with self.assertRaises(subprocess.CalledProcessError):
            self.apply("upgrade")
        self.assertEqual(self.marker.read_text(), "previous\n")
        self.apply("uninstall")
        self.assertEqual(other.read_text(), "keep")
        self.assertFalse(self.cli.exists())

    def test_ownership_refusals(self):
        self.dest.mkdir()
        with self.assertRaisesRegex(ValueError, "without an ownership"):
            self.apply("install")
        self.dest.rmdir()
        self.apply("install")
        self.cli.unlink()
        self.cli.symlink_to(self.old)
        for action in ("upgrade", "uninstall"):
            with self.assertRaisesRegex(ValueError, "symbolic link"):
                self.apply(action)
        self.assertTrue(self.marker.exists())
        self.assertEqual(self.old.read_text(), "Birch\nUniquexyz\n")
