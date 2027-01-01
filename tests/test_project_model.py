"""Check the project's BMUml integration with the optional docs environment."""

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest
from urllib.parse import unquote


ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / ".venv-model"
REVISION = "1234567890abcdef" * 2 + "12345678"


def model(directory):
    script = (directory / "model.js").read_text()
    return json.loads(script.removeprefix("window.bmumlModel=").strip().removesuffix(";"))


@unittest.skipUnless((ENV / "bin/python").is_file(), "see docs/up for BMUml setup")
class ProjectModelTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="ai model ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / ".venv-model").symlink_to(ENV)
        for path in ("scripts/build-model", "pages/images/ai.png"):
            (self.root / path).parent.mkdir(parents=True)
            shutil.copy2(ROOT / path, self.root / path)
        shutil.copytree(ROOT / "docs/up", self.root / "docs/up")
        (self.root / "docs/up/draft.md").write_text("```json bmuml\ninvalid draft\n```\n")
        self.env = dict(os.environ, TMPDIR=tmp.name, GITHUB_REPOSITORY="example/ai",
                        GITHUB_SHA=REVISION, PATH=tmp.name + os.pathsep + os.environ["PATH"])

    def build(self, *args):
        return subprocess.check_output([self.root / "scripts/build-model", *args],
                                       cwd=self.root, env=self.env, text=True)

    def test_local_chrome_and_scenario_traces(self):
        chrome = self.root / "google-chrome"
        chrome.write_text('#!/bin/sh\necho "$1" > opened\n')
        chrome.chmod(0o755)
        self.build("--open")
        page = Path((self.root / "opened").read_text().strip())
        self.assertIn("data-bmuml-browser", page.read_text())
        entries = model(page.parent)["entries"]
        self.assertEqual(entries[0]["view"]["type"], "use-case")
        traces = {}
        for entry in entries:
            source = (page.parent / unquote(entry["url"])).resolve()
            self.assertEqual(source, self.root / entry["path"])
            lines = source.read_text().splitlines()[entry["line"] - 1:entry["end"]]
            self.assertEqual(json.loads("\n".join(lines[1:-1])), entry["view"])
            for items in entry["view"].values():
                if isinstance(items, list):
                    for item in items:
                        if "modelId" in item:
                            traces.setdefault(item["modelId"], set()).add(source.stem)
        for goal in ("UC-01", "UC-02", "UC-03", "UC-04"):
            self.assertTrue({"use-cases", goal, "analysis", "design"} <= traces[goal])
        self.assertTrue({"UC-03", "design"} <= traces["outcome/blocked"])
        self.assertTrue({"analysis", "design", "local-apps"} <= traces["service/inference"])
        self.assertTrue({"codex-adapter", "analysis", "design"} <= traces["interface/codex"])
        for state in ("state/history", "state/queue"):
            self.assertTrue({"analysis", "local-apps"} <= traces[state])
        for result in ("outcome/issued", "outcome/empty"):
            self.assertTrue({"UC-02", "design"} <= traces[result])

    def test_pages_matches_local_views_at_build_revision(self):
        self.build()
        local = model(next(self.root.glob("ai-model.*")))
        self.build("--site")
        assets = self.root / "pages/model"
        site = model(assets)
        self.assertEqual(site["revision"], REVISION)
        self.assertFalse(list(assets.rglob("*.md")))
        self.assertEqual(len(site["entries"]), len(local["entries"]))
        for public, preview in zip(site["entries"], local["entries"]):
            self.assertEqual(public["view"], preview["view"])
            self.assertEqual(public["url"], f"https://github.com/example/ai/blob/{REVISION}/"
                             f"{preview['path']}?plain=1#L{preview['line']}-L{preview['end']}")
        page = (ROOT / "pages/project-model.md").read_text()
        self.assertIn("data-bmuml-browser", page)
        files = re.findall(r"'/pages/model/([^']+)'", page)
        self.assertIn("model.js", files)
        for name in [*files, "bmuml-LICENSE.txt", "cytoscape-LICENSE"]:
            self.assertTrue((assets / name).is_file(), name)
