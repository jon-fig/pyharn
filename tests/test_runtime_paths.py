"""Startup path selection and persistence must not modify the target repository."""

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src import agent, config, main, memory, models, session, tokenization, usage
from src.paths import resolve_paths


class RuntimePathsTestCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.state = self.root / "state"
        env = mock.patch.dict(os.environ, {"PYHARN_STATE_DIR": str(self.state)})
        env.start()
        self.addCleanup(env.stop)
        # Restore every runtime setting after initialization tests.
        for name in ("WORKSPACE_DIR", "STATE_DIR", "SESSION_FILE", "MEMORY_FILE",
                     "MEMORY_BACKUP", "USAGE_FILE", "MODEL_STATE_FILE",
                     "CALIBRATION_FILE", "MCP_SERVER_ARGS", "ROOT_DIR"):
            patcher = mock.patch.object(config, name, getattr(config, name))
            patcher.start()
            self.addCleanup(patcher.stop)
        tokenization.clear_cache()
        self.addCleanup(tokenization.clear_cache)

    def test_config_import_does_not_write_files(self):
        # Execute a fresh copy as if installed in an empty source directory.
        code = """
import pathlib, sys
from unittest import mock
source, root = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
namespace = {"__file__": str(root / "src" / "config.py")}
with mock.patch.object(pathlib.Path, "mkdir", side_effect=AssertionError("mkdir on import")), \\
     mock.patch.object(pathlib.Path, "write_text", side_effect=AssertionError("write on import")):
    exec(compile(source.read_text(), str(source), "exec"), namespace)
assert not (root / "workspace").exists()
assert not (root / ".agent").exists()
"""
        subprocess.run(
            [sys.executable, "-B", "-c", code, str(Path(config.__file__)), str(self.repo)],
            check=True, cwd=config.ROOT_DIR, capture_output=True, text=True,
        )
        self.assertEqual(list(self.repo.iterdir()), [])
        self.assertFalse(self.state.exists())

    def test_external_cwd_is_default_workspace(self):
        paths = resolve_paths(cwd=self.repo, source_root=config.ROOT_DIR)
        self.assertEqual(paths.workspace, self.repo)
        self.assertFalse(paths.create_workspace)

    def test_dev_checkout_fallback_is_lazy_and_explicit_path_wins(self):
        (self.repo / ".git").mkdir()
        (self.repo / "pyproject.toml").touch()
        nested = self.repo / "src"
        nested.mkdir()
        paths = resolve_paths(cwd=nested, source_root=self.repo)
        self.assertEqual(paths.workspace, self.repo / "workspace")
        self.assertFalse(paths.workspace.exists())
        self.assertEqual(
            resolve_paths(".", cwd=nested, source_root=self.repo).workspace, nested,
        )
        with mock.patch.object(config, "ROOT_DIR", self.repo), mock.patch.object(Path, "cwd", return_value=nested):
            config.initialize_runtime()
        self.assertTrue(paths.workspace.is_dir())
        self.assertFalse(self.state.exists())

    def test_installed_source_directory_is_not_a_dev_checkout(self):
        (self.repo / "pyproject.toml").touch()
        self.assertEqual(resolve_paths(cwd=self.repo, source_root=self.repo).workspace, self.repo)

    def test_invalid_explicit_workspace_is_rejected(self):
        file = self.repo / "file"
        file.touch()
        for target in (file, self.repo / "missing"):
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "existing directory"):
                resolve_paths(target)

    def test_cli_workspace_flags_and_invalid_path(self):
        for flag in ("--workspace", "-C"):
            # --provider ollama keeps startup independent of a local .env that
            # selects a remote provider without an API key.
            with self.subTest(flag=flag), mock.patch.object(
                sys, "argv", ["pyharn", "--provider", "ollama", flag, str(self.repo)]
            ), mock.patch("builtins.input", side_effect=EOFError), \
                 mock.patch.object(main, "save_session"), contextlib.redirect_stdout(io.StringIO()) as output:
                main.main()
            self.assertEqual(config.WORKSPACE_DIR, self.repo)
            self.assertIn(f"Workspace: {self.repo}", output.getvalue())
        with mock.patch.object(sys, "argv", ["pyharn", "-C", str(self.repo / "missing")]):
            with self.assertRaisesRegex(SystemExit, "existing directory"):
                main.main()

    def test_cli_validates_state_against_explicit_workspace_not_import_cwd(self):
        result = subprocess.run(
            [
                sys.executable, "-B", "-m", "src.main",
                "--provider", "ollama", "-C", str(self.repo), "--no-session",
            ],
            cwd=self.root,
            env={**os.environ, "PYTHONPATH": str(config.ROOT_DIR)},
            input="", capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"Workspace: {self.repo}", result.stdout)
        self.assertFalse(self.state.exists())

    def test_state_is_external_and_all_writers_use_runtime_paths(self):
        config.initialize_runtime(self.repo)
        session.set_session_enabled(True)
        self.addCleanup(session.set_session_enabled, True)
        session.save_session([{"role": "user", "content": "test"}, {"role": "assistant", "content": "ok"}])
        memory.save_memory("first")
        memory.save_memory("second")
        models._write_state({"test": "model"})
        usage.record("model", provider="test", estimated_tokens=1)
        tokenization.record_calibration("unrecognized-model", "test", 400, 100)
        self.assertEqual(session.load_session()[0]["content"], "test")
        self.assertIn("second", memory.load_memory())
        self.assertTrue(list((config.STATE_DIR / "sessions").glob("*.json")))
        for name in ("memory.md", "memory.bak", "models.json", "usage.json", "tokenizer.json"):
            self.assertTrue((self.state / name).is_file(), name)
        self.assertEqual(list(self.repo.iterdir()), [])
        self.assertIn(str(self.repo), config.MCP_SERVER_ARGS)

    def test_xdg_paths_are_stable_and_distinguish_same_named_workspaces(self):
        with mock.patch.dict(os.environ, {"PYHARN_STATE_DIR": "", "XDG_DATA_HOME": str(self.root / "data")}):
            a = resolve_paths(self.repo)
            b = resolve_paths(self.repo / ".")
            other = self.root / "other" / "repo"
            other.mkdir(parents=True)
            c = resolve_paths(other)
        self.assertEqual(a.state, b.state)
        self.assertNotEqual(a.state, c.state)
        self.assertEqual(a.state.parent, self.root / "data" / "pyharn")
        self.assertFalse(a.state.exists())

    def test_state_override_inside_workspace_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "outside the workspace"):
            resolve_paths(self.repo, state_dir=self.repo / "state")

    def test_home_default_and_relative_symlink_identity(self):
        alias = self.root / "alias"
        alias.symlink_to(self.repo, target_is_directory=True)
        with mock.patch.dict(os.environ, {"PYHARN_STATE_DIR": "", "XDG_DATA_HOME": ""}), \
             mock.patch.object(Path, "home", return_value=self.root / "home"):
            direct = resolve_paths("repo", cwd=self.root)
            linked = resolve_paths("alias", cwd=self.root)
        self.assertEqual(direct.workspace, self.repo)
        self.assertEqual(direct.state, linked.state)
        self.assertEqual(direct.state.parent, self.root / "home" / ".local" / "share" / "pyharn")
        self.assertFalse(direct.state.exists())

    def test_path_guards_use_selected_workspace_including_symlinks(self):
        config.initialize_runtime(self.repo)
        (self.repo / "escape").symlink_to(self.root, target_is_directory=True)
        for name in ("../outside.txt", "escape/outside.txt"):
            self.assertIn("outside the workspace", agent._workspace_path_error("write_file", {"file_path": name}))
        self.assertIsNone(agent._workspace_path_error("write_file", {"file_path": "inside.txt"}))
