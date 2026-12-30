"""Workspace-scoped run_command execution, gating, truncation and cleanup."""

import json
import os
import stat
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from src import agent, approval, command_runner, config


class CommandRunnerTestCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.workspace = self.base / "ws"
        self.state = self.base / "state"
        self.workspace.mkdir()
        for name, value in (
            ("WORKSPACE_DIR", self.workspace),
            ("STATE_DIR", self.state),
            ("APPROVAL_SHELL", "allow"),
            ("APPROVAL_NETWORK", "allow"),
            ("APPROVAL_EXTERNAL_MCP", "allow"),
        ):
            patcher = mock.patch.object(config, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        approval.set_approver(None)
        approval.clear_session_allows()
        self.addCleanup(approval.set_approver, None)
        self.addCleanup(approval.clear_session_allows)
        bridge = mock.patch("src.mcp_client.get_bridge", side_effect=RuntimeError("offline"))
        bridge.start()
        self.addCleanup(bridge.stop)
        self.schemas, self.dispatch = agent.get_tooling()
        self.schema = next(
            item for item in self.schemas if item["function"]["name"] == "run_command"
        )["function"]

    def run_result(self, arguments):
        text = self.dispatch("run_command", arguments)
        return json.loads(text)

    def test_schema_is_advertised(self):
        properties = self.schema["parameters"]["properties"]
        for key in ("command", "argv", "cwd", "timeout"):
            self.assertIn(key, properties)

    def test_command_uses_shell_and_returns_structured_fields(self):
        result = self.run_result({"command": "printf 'a;b'"})
        self.assertEqual(result["stdout"], "a;b")
        self.assertEqual(result["stderr"], "")
        self.assertEqual(result["exit_code"], 0)
        self.assertEqual(result["cwd"], str(self.workspace.resolve()))
        self.assertFalse(result["timed_out"])
        self.assertFalse(result["truncated"])
        for key in ("duration_ms",):
            self.assertIn(key, result)
            self.assertGreaterEqual(result[key], 0)

    def test_argv_runs_directly_without_shell_expansion(self):
        result = self.run_result({"argv": ["/bin/echo", "$HOME"]})
        self.assertEqual(result["stdout"], "$HOME\n")
        self.assertEqual(result["exit_code"], 0)

    def test_cwd_is_workspace_relative_and_resolved(self):
        nested = self.workspace / "sub"
        nested.mkdir()
        result = self.run_result({"command": "pwd", "cwd": "sub"})
        self.assertEqual(result["cwd"], str(nested.resolve()))
        self.assertEqual(result["stdout"].strip(), str(nested.resolve()))

    def test_cwd_escape_and_symlink_escape_are_rejected_before_execution(self):
        outside = self.base / "outside"
        outside.mkdir()
        (self.workspace / "link").symlink_to(outside, target_is_directory=True)
        for cwd in ("..", "../outside", "link"):
            with self.subTest(cwd=cwd):
                asked: list[str] = []
                approval.set_approver(lambda prompt: asked.append(prompt) or True)
                result = self.dispatch(
                    "run_command", {"command": "touch escaped", "cwd": cwd}
                )
                self.assertIn("Error: run_command", result)
                self.assertEqual(asked, [])
        self.assertFalse((outside / "escaped").exists())

    def test_invalid_arguments_are_rejected_before_approval(self):
        asked: list[str] = []
        approval.set_approver(lambda prompt: asked.append(prompt) or True)
        for args in (
            {},
            {"command": "echo x", "argv": ["echo", "x"]},
            {"command": "   "},
            {"argv": []},
            {"argv": ["echo", 1]},
            {"command": "true", "timeout": 0},
        ):
            with self.subTest(args=args):
                result = self.dispatch("run_command", args)
                self.assertIn("Error: run_command", result)
        self.assertEqual(asked, [])

    def test_approval_prompt_has_exact_command_cwd_and_sandbox_label(self):
        approval.set_approver(None)
        with mock.patch.object(config, "APPROVAL_SHELL", "ask"), mock.patch.object(
            config, "APPROVAL_NETWORK", "ask"
        ):
            asked: list[str] = []
            approval.set_approver(lambda prompt: asked.append(prompt) or False)
            result = self.dispatch(
                "run_command", {"command": "touch denied-marker", "cwd": "."}
            )
        self.assertIn("not approved", result)
        self.assertEqual(len(asked), 1)
        self.assertIn("touch denied-marker", asked[0])
        self.assertIn(str(self.workspace.resolve()), asked[0])
        self.assertIn("sandbox: off (trusted)", asked[0])
        self.assertFalse((self.workspace / "denied-marker").exists())

    def test_headless_ask_denies_by_default(self):
        approval.set_approver(None)
        out = __import__("io").StringIO()
        stdin = SimpleNamespace(isatty=lambda: False)
        with mock.patch.object(config, "APPROVAL_SHELL", "ask"), mock.patch.object(
            approval.sys, "stdin", stdin
        ), mock.patch("sys.stdout", out):
            result = self.dispatch("run_command", {"command": "echo should-not-run"})
        self.assertIn("not approved", result)

    def test_output_is_truncated_within_character_limit(self):
        with mock.patch.object(config, "TOOL_OUTPUT_MAX_CHARS", 20):
            result = self.run_result({"command": "printf '%100s' x"})
        self.assertTrue(result["truncated"])
        self.assertLessEqual(len(result["stdout"]), 20)
        self.assertLessEqual(len(result["stderr"]), 20)
        self.assertIn("truncated", result["stdout"])

    def test_timeout_kills_spawned_child_process_group(self):
        started = time.monotonic()
        result = self.dispatch(
            "run_command", {"command": "sleep 30 & echo $!; wait", "timeout": 0.3}
        )
        elapsed = time.monotonic() - started
        payload = json.loads(result)
        self.assertTrue(payload["timed_out"])
        self.assertLess(elapsed, 5)
        pid = int(payload["stdout"].split()[0])
        deadline = time.monotonic() + 2
        alive = True
        while time.monotonic() < deadline:
            try:
                stat_text = Path(f"/proc/{pid}/stat").read_text()
            except OSError:
                alive = False
                break
            # A zombie is no longer running; the process group was terminated.
            if stat_text.rsplit(")", 1)[1].split()[0] == "Z":
                alive = False
                break
            time.sleep(0.05)
        self.assertFalse(alive, f"child process {pid} is still running after timeout")

    def test_keyboard_interrupt_cleans_up_process_group(self):
        fake = SimpleNamespace(
            pid=12345,
            returncode=None,
            communicate=mock.Mock(side_effect=[KeyboardInterrupt, (b"", b"")]),
        )
        with mock.patch.object(
            command_runner.subprocess, "Popen", return_value=fake
        ), mock.patch.object(
            command_runner, "_terminate_process_group"
        ) as terminate:
            with self.assertRaises(KeyboardInterrupt):
                command_runner.run_command({"argv": ["/bin/true"]})
        terminate.assert_called_once_with(fake)

    def test_timeout_is_clamped_to_configured_maximum(self):
        with mock.patch.object(config, "RUN_COMMAND_TIMEOUT", 60.0), mock.patch.object(
            config, "RUN_COMMAND_MAX_TIMEOUT", 5.0
        ):
            details = command_runner.describe_action({"command": "true", "timeout": 999})
        self.assertIn("timeout=5s", details)

    def test_nonfinite_timeouts_rejected_before_spawn(self):
        with mock.patch.object(command_runner.subprocess, "Popen") as spawn:
            for timeout in (float("nan"), float("inf"), float("-inf")):
                with self.subTest(timeout=timeout):
                    result = self.dispatch("run_command", {"command": "true", "timeout": timeout})
                    self.assertIn("timeout must be finite and positive", result)
            spawn.assert_not_called()


if __name__ == "__main__":
    unittest.main()
