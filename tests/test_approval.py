"""Unified approval modes, prompts, session scope and readline retirement."""

import contextlib
import io
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

from src import agent, approval, config, environment


class ApprovalPolicyTestCase(unittest.TestCase):
    def setUp(self):
        approval.set_approver(None)
        approval.clear_session_allows()
        self.addCleanup(approval.set_approver, None)
        self.addCleanup(approval.clear_session_allows)

    def test_allow_and_deny_modes_are_enforced_per_category(self):
        with mock.patch.object(config, "APPROVAL_SHELL", "allow"):
            self.assertTrue(approval.check("shell", "echo ok"))
        with mock.patch.object(config, "APPROVAL_SHELL", "deny"):
            out = io.StringIO()
            self.assertFalse(approval.check("shell", "echo no", stream=out))
            self.assertIn("deny", out.getvalue())
        with mock.patch.object(config, "APPROVAL_FILE_WRITE", "deny"):
            self.assertFalse(approval.check("file_write", "target=x"))

    def test_legacy_mcp_install_approval_still_denies_package_installs(self):
        with mock.patch.object(config, "APPROVAL_PACKAGE_INSTALL", "ask"), mock.patch.object(
            config, "MCP_INSTALL_APPROVAL", "deny"
        ):
            self.assertEqual(approval.mode("package_install"), "deny")
            self.assertTrue(approval.denied_by_config("package_install"))
            out = io.StringIO()
            self.assertFalse(
                approval.check("package_install", "package=pandas; environment=.venv", stream=out)
            )
            self.assertIn("Denied", out.getvalue())

    def test_prompt_shows_category_and_exact_details(self):
        prompts: list[str] = []
        approval.set_approver(lambda prompt: prompts.append(prompt) or False)
        details = "target=notes.txt (/tmp/ws/notes.txt); action=overwrite existing file; preview='hello'"
        self.assertFalse(approval.check("file_write", details))
        self.assertEqual(len(prompts), 1)
        self.assertIn("file_write", prompts[0])
        self.assertIn("notes.txt", prompts[0])
        self.assertIn("overwrite existing file", prompts[0])
        self.assertIn("[y]es once / [s]ession allow / [n]o (deny)", prompts[0])

    def test_headless_ask_denies_without_prompting(self):
        approval.set_approver(None)
        out = io.StringIO()
        stdin = SimpleNamespace(isatty=lambda: False)
        with mock.patch.object(approval.sys, "stdin", stdin):
            self.assertFalse(approval.check("shell", "command='echo hi'", stream=out))
        self.assertIn("No interactive terminal", out.getvalue())

    def test_session_allow_is_scoped_and_resettable(self):
        prompts: list[str] = []
        approval.set_approver(lambda prompt: prompts.append(prompt) or "session")
        self.assertTrue(approval.check("file_write", "target=a"))
        self.assertEqual(len(prompts), 1)
        self.assertIn("file_write", approval.session_allows())
        # A second request in the same session is allowed without a new prompt.
        self.assertTrue(approval.check("file_write", "target=b"))
        self.assertEqual(len(prompts), 1)
        approval.clear_session_allows()
        self.assertEqual(approval.session_allows(), set())
        approval.set_approver(lambda prompt: False)
        self.assertFalse(approval.check("file_write", "target=c"))

    def test_interactive_prompt_accepts_yes_once_session_and_empty_deny(self):
        stdin = SimpleNamespace(isatty=lambda: True)
        out = io.StringIO()
        with mock.patch.object(approval.sys, "stdin", stdin), mock.patch.object(
            approval.prompt_input, "read_input", return_value="y"
        ) as read:
            self.assertTrue(approval.check("shell", "command='true'", stream=out))
            read.assert_called_once()
        approval.clear_session_allows()
        with mock.patch.object(approval.sys, "stdin", stdin), mock.patch.object(
            approval.prompt_input, "read_input", return_value="s"
        ):
            self.assertTrue(approval.check("shell", "command='true'", stream=out))
            self.assertIn("shell", approval.session_allows())
        approval.clear_session_allows()
        with mock.patch.object(approval.sys, "stdin", stdin), mock.patch.object(
            approval.prompt_input, "read_input", return_value=""
        ):
            self.assertFalse(approval.check("shell", "command='true'", stream=out))
        with mock.patch.object(approval.sys, "stdin", stdin), mock.patch.object(
            approval.prompt_input, "read_input", side_effect=EOFError
        ):
            self.assertFalse(approval.check("shell", "command='true'", stream=out))

    def test_package_install_prompt_has_package_environment_and_outside_uv_lock(self):
        prompts: list[str] = []
        approval.set_approver(lambda prompt: prompts.append(prompt) or False)
        with mock.patch.object(environment.shutil, "which", return_value="/tmp/uv"):
            result = environment.install_package({"package_name": "pandas==2.2.0"})
        self.assertIn("not approved", result)
        self.assertIn("pandas==2.2.0", prompts[0])
        self.assertIn(config.MCP_PYTHON, prompts[0])
        self.assertIn("outside uv.lock", prompts[0])


if __name__ == "__main__":
    unittest.main()
