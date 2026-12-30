import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import agent, config, repo_tools as tools


class RepoTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name, "repo")
        self.root.mkdir()
        self.enterContext(patch.object(config, "WORKSPACE_DIR", self.root))

    def write(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def git(self, *args):
        subprocess.run(["git", *args], cwd=self.root, capture_output=True, check=True)

    def edit(self, op, path, *hunks):
        return json.loads(tools.apply_patch({"op": op, "path": path, "hunks": [
            {"line": n, "old": old, "new": new} for n, old, new in hunks
        ]}))

    @unittest.skipUnless(shutil.which("git"), "requires git")
    def test_discovery_ignore_order_and_caps(self):
        self.git("init")
        self.write(".gitignore", "*.tmp\n")
        for name in ("z.py", "a.py", "ignore.tmp", "build/out.py"):
            self.write(name, "NEEDLE\n")
        self.assertEqual(tools.glob("**/*.py"), "a.py\nz.py")
        self.assertEqual(tools.grep("needle", case_sensitive=False), "a.py:1:NEEDLE\nz.py:1:NEEDLE")
        self.assertIn("1 more", tools.glob("*.py", max_results=1))
        self.assertIn("1 more", tools.grep("NEEDLE", max_results=1))
        with patch.object(config, "TOOL_OUTPUT_MAX_CHARS", 8):
            limited = tools.glob("*.py")
        self.assertIn("a.py", limited)
        self.assertIn("truncated", limited)
        self.assertNotIn("z.py", limited)

    @unittest.skipUnless(shutil.which("git"), "requires git")
    def test_include_ignored_and_empty_path_normalization(self):
        self.git("init")
        self.write(".gitignore", "ignored.log\nbuild/\nnode_modules/\n")
        exclude = self.root / ".git" / "info" / "exclude"
        exclude.parent.mkdir(parents=True, exist_ok=True)
        exclude.write_text("excluded.md\n", encoding="utf-8")
        for name in ("normal.py", "ignored.log", "excluded.md", "build/out.py",
                     "node_modules/pkg/no.py", "ignored.bin"):
            content = "NEEDLE\0" if name.endswith(".bin") else "NEEDLE\n"
            if content.endswith("\0"):
                self.write(name, content[:-1])
                (self.root / name).write_bytes(b"NEEDLE\0")
            else:
                self.write(name, content)
        self.write(".git/secret.txt", "NEEDLE\n")
        (self.root.parent / "outside.txt").write_text("NEEDLE\n", encoding="utf-8")
        (self.root / "escape").symlink_to(self.root.parent, target_is_directory=True)
        try:
            os.mkfifo(self.root / "named.pipe")
        except (AttributeError, OSError):
            pass

        default = tools.glob("**/*")
        self.assertIn("normal.py", default)
        for hidden in ("ignored.log", "excluded.md", "build/out.py",
                       "node_modules/pkg/no.py", "secret.txt", "outside.txt"):
            self.assertNotIn(hidden, default)

        included = tools.glob("**/*", include_ignored=True)
        for visible in ("normal.py", "ignored.log", "excluded.md", "build/out.py",
                        "node_modules/pkg/no.py"):
            self.assertIn(visible, included)
        self.assertNotIn("secret.txt", included)
        self.assertNotIn("outside.txt", included)
        self.assertNotIn("named.pipe", included)

        self.assertEqual(tools.glob("*", path=""), tools.glob("*"))
        self.assertEqual(tools.glob("*", path="   "), tools.glob("*"))
        self.assertEqual(tools.grep("NEEDLE", path=""), tools.grep("NEEDLE"))
        self.assertEqual(tools.grep("NEEDLE", path=" \t "), tools.grep("NEEDLE"))
        ignored_search = tools.grep("NEEDLE", include_ignored=True)
        self.assertIn("excluded.md", ignored_search)
        self.assertIn("ignored.log", ignored_search)
        self.assertIn("build/out.py", ignored_search)
        self.assertIn("node_modules/pkg/no.py", ignored_search)
        self.assertNotIn("ignored.bin", ignored_search)
        self.assertNotIn("secret.txt", ignored_search)
        self.assertNotIn("outside.txt", ignored_search)

        self.assertIn("more results", tools.glob("**/*", include_ignored=True, max_results=1))
        with patch("src.repo_tools.shutil.which", return_value=None), \
             patch.object(tools, "MAX_PATHS", 2):
            with self.assertRaisesRegex(ValueError, "inventory truncated"):
                tools.glob("**/*", include_ignored=True)

    def test_search_fallback_and_clipped_line(self):
        self.write("a.py", "needle" * 70)
        self.write("b.bin", "needle\0")
        self.write("node_modules/no.py", "needle")
        with patch("src.repo_tools.shutil.which", return_value=None):
            result = tools.grep("needle")
            self.assertIn("chars omitted", result)
            self.assertNotIn("b.bin", result)
            self.assertNotIn("no.py", tools.glob("*.py"))

    def test_rg_over_limit_falls_back_to_python_and_invalid_regex_is_clear(self):
        target = self.write("a.py", "needle\n")
        with patch("src.repo_tools.shutil.which", return_value="/usr/bin/rg"), \
             patch.object(tools, "_files", return_value=[target]), \
             patch.object(tools, "_command", return_value=(0, b"x" * (tools.MAX_FILE + 1), "")):
            self.assertEqual(tools.grep("needle"), "a.py:1:needle")
        with self.assertRaisesRegex(ValueError, "invalid regex"):
            tools.grep("[")

    def test_subprocess_timeout_becomes_structured_git_error(self):
        with patch("src.repo_tools.shutil.which", return_value="/usr/bin/git"), \
             patch.object(tools.subprocess, "run", side_effect=subprocess.TimeoutExpired(["git"], 10)):
            result = json.loads(tools.git_status())
        self.assertIn("timed out", result["error"])

    def test_native_tools_work_without_server_and_workspace_is_literal(self):
        self.write("workspace/data.txt", "one\ntwo\nthree")
        with patch("src.mcp_client.get_bridge", side_effect=RuntimeError("unavailable")):
            schemas, dispatch = agent.get_tooling()
            self.assertEqual([s["function"]["name"] for s in schemas].count("read_file"), 1)
            result = dispatch("read_file", {"file_path": "workspace/data.txt", "start_line": 2, "end_line": 2})
        self.assertIn("3 total lines", result)
        self.assertIn("2: two", result)
        self.assertNotIn("three", result)
        self.assertIn("next start_line=3", result)

    def test_read_limits_and_encodings(self):
        self.write("x", "abc\n" * 50)
        with patch.object(config, "TOOL_OUTPUT_MAX_CHARS", 15):
            self.assertIn("truncated=True; next start_line=3", tools.read_file("x"))
        with self.assertRaises(ValueError):
            tools.read_file("x", start_line=0)
        with self.assertRaises(ValueError):
            tools.read_file("x", start_line=3, end_line=2)
        for data in (b"bad\xff", b"\0bad"):
            (self.root / "x").write_bytes(data)
            with self.assertRaises(ValueError):
                tools.read_file("x")

    def test_input_containment(self):
        (self.root / "escape").symlink_to(self.root.parent, target_is_directory=True)
        for path in ("../x", "escape/x", "/etc/passwd", "-x"):
            for call in (lambda: tools.glob("*", path), lambda: tools.grep(".", path),
                         lambda: tools.read_file(path), lambda: tools.git_diff(path)):
                with self.assertRaises(ValueError):
                    call()
            self.assertIn("error", self.edit("create", path, (1, "", "x")))

    def test_create_update_delete_and_stats(self):
        result = self.edit("create", "a", (1, "", "a\nb\nc\n"))
        self.assertEqual(result["added"], 3)
        self.assertIn("exists", self.edit("create", "a", (1, "", "x"))["error"])
        result = self.edit("update", "a", (1, "a\n", "A\n"), (3, "c\n", "C\n"))
        self.assertEqual((result["added"], result["removed"]), (2, 2))
        self.assertEqual((self.root / "a").read_text(), "A\nb\nC\n")
        self.assertIn("error", self.edit("delete", "a", (1, "A\n", "")))
        self.assertEqual(self.edit("delete", "a", (1, "A\nb\nC\n", ""))["removed"], 3)
        self.assertFalse((self.root / "a").exists())

    def test_failed_hunk_and_replace_preserve_original(self):
        path = self.write("a", "a\nb\n")
        result = self.edit("update", "a", (1, "a", "X"), (2, "stale", "Y"))
        self.assertIn("preimage mismatch", result["error"])
        with patch("src.repo_tools.os.replace", side_effect=OSError("read only")):
            self.assertIn("error", self.edit("update", "a", (1, "a", "X")))
        self.assertEqual(path.read_text(), "a\nb\n")
        self.assertEqual(list(self.root.iterdir()), [path])
        self.assertIn("missing", json.loads(tools.apply_patch({}))["error"])
        self.assertIn("needs line", json.loads(tools.apply_patch(
            {"op": "update", "path": "a", "hunks": [{"line": 1}]}
        ))["error"])

    def test_patch_refuses_to_replace_a_symlink_even_inside_workspace(self):
        target = self.write("real", "old\n")
        link = self.root / "link"
        try:
            link.symlink_to(target)
        except OSError as exc:
            self.skipTest(f"symlink creation unavailable: {exc}")
        result = self.edit("update", "link", (1, "old\n", "new\n"))
        self.assertIn("symlink", result["error"])
        self.assertEqual(target.read_text(), "old\n")
        self.assertTrue(link.is_symlink())

    @unittest.skipUnless(shutil.which("git"), "requires git")
    def test_git_status_and_diff(self):
        self.git("init")
        self.write("f", "staged\n")
        self.git("add", "--", "f")
        self.write("f", "working\n")
        self.assertIn("AM f", tools.git_status())
        self.assertIn("+staged", tools.git_diff("f", staged=True))
        self.assertIn("+working", tools.git_diff("f"))
        self.assertNotIn("working", tools.git_diff("other"))
        with patch.object(config, "TOOL_OUTPUT_MAX_CHARS", 5):
            self.assertIn("narrow by path", tools.git_diff())

    def test_git_failures_and_literal_pathspec(self):
        self.assertIn("error", json.loads(tools.git_status()))
        with patch("src.repo_tools.shutil.which", return_value=None):
            self.assertIn("not installed", tools.git_diff())
        with patch("src.repo_tools._git", return_value=b"") as git:
            tools.git_diff(":*.txt")
            self.assertEqual(git.call_args.args[-2:], ("--", ":*.txt"))
