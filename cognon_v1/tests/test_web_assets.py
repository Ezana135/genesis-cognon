"""Startup and boundary checks for the dependency-free browser workspace.

These do not replace browser interaction or live microphone/camera acceptance.
"""

from html.parser import HTMLParser
from pathlib import Path
import re
import shutil
import subprocess
import unittest


STATIC = Path(__file__).resolve().parents[1] / "static"


class _Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.label_targets = []
        self.scripts = []
        self.styles = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.append(attrs["id"])
        if tag == "label" and "for" in attrs:
            self.label_targets.append(attrs["for"])
        if tag == "script":
            self.scripts.append(attrs.get("src"))
        if tag == "link" and attrs.get("rel") == "stylesheet":
            self.styles.append(attrs.get("href"))


class WebAssetsTest(unittest.TestCase):
    def test_pages_have_valid_bindings_and_only_local_dependencies(self):
        for html, script in (("index.html", "conversation.js"),
                             ("inspect.html", "inspector.js")):
            with self.subTest(page=html):
                parsed = _Page()
                parsed.feed((STATIC / html).read_text())
                ids = set(parsed.ids)
                self.assertEqual(len(parsed.ids), len(ids), "Duplicate element IDs")
                bindings = set(re.findall(r"\$\('([^']+)'\)", (STATIC / script).read_text()))
                self.assertFalse(bindings - ids, f"Unbound controls: {bindings - ids}")
                self.assertFalse(set(parsed.label_targets) - ids)
                for dependency in parsed.scripts + parsed.styles:
                    self.assertIsNotNone(dependency, "No inline scripts")
                    self.assertTrue(dependency.startswith("/static/"))
                    self.assertTrue((STATIC / dependency.removeprefix("/static/")).is_file())

    def test_untrusted_messages_are_not_html_or_executable_code(self):
        for script in ("conversation.js", "inspector.js"):
            source = (STATIC / script).read_text()
            self.assertNotRegex(source, r"\.innerHTML\s*=|\.outerHTML\s*=|insertAdjacentHTML\s*\(")
            self.assertNotRegex(source, r"\beval\s*\(|new\s+Function\s*\(")
        source = (STATIC / "conversation.js").read_text()
        # Read-only and direct interaction surfaces must not trigger development workflows.
        for endpoint in ("/run_experiment", "/api/mind/develop", "/restart_candidate", "/pause"):
            self.assertNotIn(endpoint, source)
        # Local dictation is feature-detected; remote recognition is never the fallback.
        self.assertIn("recognition.processLocally = true", source)
        self.assertIn("No frames are sent automatically", source)

    @unittest.skipUnless(shutil.which("node"), "Node.js unavailable for syntax validation")
    def test_javascript_parses(self):
        for script in ("conversation.js", "inspector.js"):
            subprocess.run(["node", "--check", str(STATIC / script)],
                           check=True, capture_output=True, timeout=10)


if __name__ == "__main__":
    unittest.main()
