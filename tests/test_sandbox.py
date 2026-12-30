"""bwrap argument construction, fail-closed probes and labels."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from src import agent, approval, command_runner, config, sandbox


class SandboxArgumentsTestCase(unittest.TestCase):
    def setUp(self):
        sandbox.reset_probe_cache()
        self.addCleanup(sandbox.reset_probe_cache)
        self.addCleanup(mock.patch.stopall)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.workspace = self.base / "ws"
        self.workspace.mkdir()
        self.cwd = self.workspace / "sub"
        self.cwd.mkdir()

    def test_labels_and_modes(self):
        with mock.patch.object(config, "EXEC_SANDBOX_MODE", "trusted"):
            self.assertFalse(sandbox.is_restricted())
            self.assertEqual(sandbox.sandbox_label(), "sandbox: off (trusted)")
        with mock.patch.object(config, "EXEC_SANDBOX_MODE", "restricted"):
            self.assertTrue(sandbox.is_restricted())
            self.assertEqual(sandbox.sandbox_label(), "sandbox: bwrap (restricted)")

    def test_bwrap_args_include_expected_mounts_isolation_and_env(self):
        venv_inside = self.workspace / ".venv"
        env = {
            "PATH": "/usr/bin:/bin",
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "TERM": "xterm",
            "HOME": "/home/secret",
            "VIRTUAL_ENV": str(venv_inside),
        }
        with mock.patch.dict(os.environ, env, clear=True):
            args = sandbox.build_bwrap_args(
                ["echo", "hi"], workspace=self.workspace, cwd=self.cwd, network=False
            )
        self.assertEqual(
            args[:10],
            [
                "--ro-bind", "/", "/",
                "--bind", str(self.workspace.resolve()), str(self.workspace.resolve()),
                "--dev", "/dev",
                "--proc", "/proc",
            ],
        )
        self.assertIn("--tmpfs", args)
        self.assertIn("/tmp", args)
        self.assertIn("--clearenv", args)
        self.assertIn("--unshare-pid", args)
        self.assertIn("--unshare-ipc", args)
        self.assertIn("--die-with-parent", args)
        self.assertIn("--unshare-net", args)
        self.assertEqual(args[args.index("--chdir") + 1], str(self.cwd.resolve()))
        self.assertIn("--setenv", args)
        self.assertEqual(args[args.index("PATH", args.index("--clearenv")) + 1], "/usr/bin:/bin")
        self.assertIn("HOME", args)
        self.assertIn("/tmp", args)
        self.assertIn("VIRTUAL_ENV", args)
        self.assertNotIn("/home/secret", args)
        self.assertEqual(args[-3:], ["--", "echo", "hi"])

    def test_bwrap_args_allow_network_and_exclude_virtualenv_outside_workspace(self):
        with mock.patch.dict(
            os.environ, {"VIRTUAL_ENV": "/outside/venv", "PATH": "/bin"}, clear=True
        ):
            args = sandbox.build_bwrap_args(
                ["true"], workspace=self.workspace, cwd=self.workspace, network=True
            )
        self.assertNotIn("--unshare-net", args)
        self.assertNotIn("VIRTUAL_ENV", args)

    def test_build_command_trusted_and_restricted(self):
        with mock.patch.object(config, "EXEC_SANDBOX_MODE", "trusted"):
            self.assertEqual(sandbox.build_command(["echo", "x"]), ["echo", "x"])
        with mock.patch.object(config, "EXEC_SANDBOX_MODE", "restricted"), mock.patch.object(
            sandbox, "ensure_available", return_value="/usr/bin/bwrap"
        ), mock.patch.object(config, "EXEC_SANDBOX_NET", False):
            command = sandbox.build_command(
                ["echo", "x"], workspace=self.workspace, cwd=self.workspace
            )
        self.assertEqual(command[0], "/usr/bin/bwrap")
        self.assertIn("--unshare-net", command)
        self.assertEqual(command[-3:], ["--", "echo", "x"])

    def test_probe_fails_closed_when_bwrap_is_missing(self):
        with mock.patch.object(sandbox.shutil, "which", return_value=None):
            with mock.patch.object(config, "EXEC_SANDBOX_MODE", "restricted"):
                with self.assertRaisesRegex(RuntimeError, "bubblewrap"):
                    sandbox.build_command(["true"], workspace=self.workspace, cwd=self.workspace)
        self.assertIn("bwrap", sandbox.probe_bwrap()[1])

    def test_probe_fails_closed_on_namespace_error_and_caches_result(self):
        result = SimpleNamespace(returncode=1, stdout="", stderr="No permissions to create user namespace")
        with mock.patch.object(sandbox.shutil, "which", return_value="/usr/bin/bwrap"), mock.patch.object(
            sandbox.subprocess, "run", return_value=result
        ) as run:
            first = sandbox.probe_bwrap()
            second = sandbox.probe_bwrap()
        self.assertFalse(first[0])
        self.assertFalse(second[0])
        self.assertEqual(run.call_count, 1)
        self.assertIn("user namespace", first[1])
        self.assertIn("linux-hardened", first[1])

    def test_probe_failure_closes_restricted_command_dispatch(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        workspace = Path(temporary.name) / "ws"
        state = Path(temporary.name) / "state"
        workspace.mkdir()
        for name, value in (
            ("WORKSPACE_DIR", workspace),
            ("STATE_DIR", state),
            ("EXEC_SANDBOX_MODE", "restricted"),
            ("APPROVAL_SHELL", "allow"),
            ("APPROVAL_EXTERNAL_MCP", "allow"),
        ):
            patcher = mock.patch.object(config, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        approval.clear_session_allows()
        self.addCleanup(approval.clear_session_allows)
        with mock.patch.object(sandbox.shutil, "which", return_value=None), mock.patch(
            "src.mcp_client.get_bridge", side_effect=RuntimeError("offline")
        ):
            _schemas, dispatch = agent.get_tooling()
            result = dispatch("run_command", {"argv": ["/bin/echo", "hi"]})
        self.assertIn("Error: run_command", result)
        self.assertIn("bwrap", result)

    def test_live_bwrap_smoke_check_when_available(self):
        ok, detail = sandbox.probe_bwrap()
        if not ok:
            self.skipTest(f"bwrap unavailable in this environment: {detail}")
        self.assertTrue(ok)


if __name__ == "__main__":
    unittest.main()
