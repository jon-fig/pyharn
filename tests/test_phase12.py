"""Focused Phase 1.2 coverage: input navigation, MCP pruning, fallback, paths, pacing."""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from src import agent, config, main as main_module, native_tools, prompt_input
from src.usage_report import TokenUsage


class PromptInputNavigationTestCase(unittest.TestCase):
    def _binding(self, key):
        for binding in prompt_input._build_key_bindings().bindings:
            if binding.keys == (key,):
                return binding
        raise AssertionError(f"missing binding for {key}")

    def _buffer(self, text, cursor):
        return SimpleNamespace(
            text=text,
            cursor_position=cursor,
            auto_up=mock.Mock(),
            auto_down=mock.Mock(),
            insert_text=mock.Mock(),
        )

    def _event(self, buffer):
        return SimpleNamespace(current_buffer=buffer)

    def test_first_up_moves_to_start_then_up_uses_history(self):
        buffer = self._buffer("abc\ndef", 5)
        binding = self._binding("up")
        binding.handler(self._event(buffer))
        self.assertEqual(buffer.cursor_position, 0)
        buffer.auto_up.assert_not_called()
        binding.handler(self._event(buffer))
        buffer.auto_up.assert_called_once()

    def test_first_down_moves_to_end_then_down_uses_history(self):
        buffer = self._buffer("abc\ndef", 2)
        binding = self._binding("down")
        binding.handler(self._event(buffer))
        self.assertEqual(buffer.cursor_position, 7)
        buffer.auto_down.assert_not_called()
        binding.handler(self._event(buffer))
        buffer.auto_down.assert_called_once()

    def test_up_and_down_on_empty_input_use_history(self):
        buffer = self._buffer("", 0)
        self._binding("up").handler(self._event(buffer))
        self._binding("down").handler(self._event(buffer))
        buffer.auto_up.assert_called_once()
        buffer.auto_down.assert_called_once()

    def test_shift_enter_inserts_newline_and_ctrl_j_binding_is_gone(self):
        buffer = self._buffer("abc", 3)
        self._binding(prompt_input.SHIFT_ENTER_KEY).handler(self._event(buffer))
        buffer.insert_text.assert_called_once_with("\n")
        keys = [binding.keys for binding in prompt_input._build_key_bindings().bindings]
        self.assertNotIn(("escape", "enter"), keys)
        self.assertNotIn(("c-j",), keys)
        for sequence in prompt_input.SHIFT_ENTER_SEQUENCES:
            self.assertEqual(
                prompt_input.ANSI_SEQUENCES[sequence], prompt_input.SHIFT_ENTER_KEY
            )

    def test_non_tty_falls_back_to_standard_input(self):
        stdin = SimpleNamespace(isatty=lambda: False)
        with mock.patch.object(sys, "stdin", stdin), mock.patch(
            "builtins.input", return_value="piped"
        ) as fake_input:
            self.assertEqual(prompt_input.read_input("You: "), "piped")
        fake_input.assert_called_once_with("You: ")

    def test_history_file_is_per_state_dir_and_rebuilt_on_switch(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name)
        reader = prompt_input.InteractiveInput()
        first = base / "state-a"
        second = base / "state-b"
        with mock.patch("src.prompt_input.PromptSession") as session_class:
            session_class.side_effect = [object(), object()]
            self.assertIs(reader._ensure_session(first), reader._ensure_session(first))
            self.assertTrue(first.is_dir())
            self.assertIs(reader._ensure_session(second), reader._ensure_session(second))
        self.assertEqual(session_class.call_count, 2)
        self.assertEqual(prompt_input.history_path(first).name, "history.txt")
        self.assertEqual(prompt_input.history_path(first).parent, first)


class MCPPruningTestCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.workspace = Path(temporary.name)
        patcher = mock.patch.object(config, "WORKSPACE_DIR", self.workspace)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _bridge(self):
        names = [
            "list_python_environments",
            "list_installed_packages",
            "run_python_code",
            "run_python_file",
            "install_package",
            "read_file",
            "write_file",
            "list_directory",
            "clear_session",
            "list_sessions",
        ]

        class FakeBridge:
            def openai_schemas(self):
                return [
                    {
                        "type": "function",
                        "function": {
                            "name": name,
                            "description": name,
                            "parameters": {"type": "object", "properties": {}, "required": []},
                        },
                    }
                    for name in names
                ]

            def call(self, name, arguments):
                raise AssertionError(f"unexpected MCP call: {name}")

        return FakeBridge()

    def test_legacy_mcp_filesystem_duplicates_are_pruned(self):
        with mock.patch("src.mcp_client.get_bridge", return_value=self._bridge()):
            schemas, dispatch = agent.get_tooling()
        names = [schema["function"]["name"] for schema in schemas]
        self.assertNotIn("list_directory", names)
        self.assertEqual(names.count("read_file"), 1)
        self.assertEqual(names.count("write_file"), 1)
        for expected in (
            "install_package",
            "run_python_code",
            "python_environment_info",
            "glob",
            "grep",
            "read_file",
            "write_file",
            "apply_patch",
            "git_status",
            "git_diff",
            "memory_read",
            "memory_save",
        ):
            self.assertIn(expected, names)
        self.assertIn("not enabled", dispatch("list_directory", {}))

    def test_read_and_write_file_use_path_and_keep_file_path_alias(self):
        schemas = {
            item["function"]["name"]: item["function"]["parameters"]
            for item in native_tools.SCHEMAS
        }
        for name in ("read_file", "write_file"):
            self.assertIn("path", schemas[name]["properties"])
            self.assertNotIn("file_path", schemas[name]["properties"])
            self.assertIn("path", schemas[name]["required"])

        (self.workspace / "note.txt").write_text("hello", encoding="utf-8")
        with mock.patch("src.mcp_client.get_bridge", return_value=self._bridge()):
            _, dispatch = agent.get_tooling()
        self.assertIn("1: hello", dispatch("read_file", {"path": "note.txt"}))
        self.assertIn("1: hello", dispatch("read_file", {"file_path": "note.txt"}))
        self.assertIn(
            "Successfully wrote", dispatch("write_file", {"path": "new.txt", "content": "x"})
        )
        self.assertIn("file exists", dispatch("write_file", {"path": "new.txt", "content": "y"}))
        self.assertIn(
            "Successfully wrote",
            dispatch("write_file", {"path": "new.txt", "content": "y", "overwrite": True}),
        )
        self.assertEqual((self.workspace / "new.txt").read_text(), "y")
        self.assertIn(
            "outside the workspace",
            agent._workspace_path_error("read_file", {"path": "../outside.txt"}),
        )
        self.assertIn(
            "outside the workspace",
            agent._workspace_path_error("write_file", {"file_path": "../outside.txt"}),
        )


class NoToolsFallbackTestCase(unittest.TestCase):
    def _tool_history(self):
        return [
            {"role": "user", "content": "inspect it"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "result " * 300},
        ]

    def test_fallback_payload_flattens_tools_without_mutating_history(self):
        messages = self._tool_history()
        original = json.loads(json.dumps(messages))
        huge_schema = {
            "type": "function",
            "function": {"name": "x", "description": "y" * 4000, "parameters": {}},
        }
        payload, _approx, fits, use_tools = agent._prepare_payload(
            "system", messages, [huge_schema], 400, True
        )
        self.assertTrue(fits)
        self.assertFalse(use_tools)
        self.assertEqual(messages, original)
        self.assertEqual(payload[0]["role"], "system")
        self.assertIn("respond directly in plain text", payload[0]["content"])
        for message in payload[1:]:
            self.assertNotIn("tool_calls", message)
            self.assertNotIn("tool_call_id", message)
            self.assertIn(message["role"], ("user", "assistant"))
        tool_text = "\n".join(str(m.get("content", "")) for m in payload)
        self.assertIn("[Tool call: read_file(", tool_text)
        self.assertIn("[Tool result call_1]:", tool_text)
        # Flattening itself clips long raw results when compaction left them.
        clipped = agent._flatten_messages([
            {"role": "tool", "tool_call_id": "c", "content": "x" * 1000}
        ])[0]["content"]
        self.assertIn("truncated", clipped)

    def test_final_iteration_without_tools_also_flattens_tool_history(self):
        messages = self._tool_history()
        payload, _approx, _fits, use_tools = agent._prepare_payload(
            "system", messages, [], 10_000, False
        )
        self.assertFalse(use_tools)
        self.assertTrue(all(message.get("role") != "tool" for message in payload))
        self.assertTrue(all("tool_calls" not in message for message in payload))

    def test_provider_400_tool_failure_raises_clear_diagnostic_without_retrying(self):
        class FakeHTTPError(Exception):
            status_code = 400

            def __init__(self):
                super().__init__("tool_use_failed: Tool choice is none, but model called a tool")
                self.response = SimpleNamespace(headers={})

        class FakeClient:
            def __init__(self):
                self.calls = 0
                create = SimpleNamespace(with_raw_response=SimpleNamespace(create=self._create))
                self.chat = SimpleNamespace(completions=SimpleNamespace(with_raw_response=create.with_raw_response))
                # Keep the same shape as the real client: chat.completions.with_raw_response.create
                self.chat = SimpleNamespace(
                    completions=SimpleNamespace(with_raw_response=SimpleNamespace(create=self._create))
                )

            def _create(self, **kwargs):
                self.calls += 1
                raise FakeHTTPError()

        client = FakeClient()
        budget = SimpleNamespace(
            max_input_tokens=10_000,
            max_output_tokens=1_000,
            context_window=20_000,
        )
        compaction = SimpleNamespace(changed=False, eligible=False, before_tokens=0, threshold_tokens=0)
        with mock.patch.object(agent, "maybe_auto_compact", return_value=compaction), mock.patch.object(
            agent,
            "_prepare_payload",
            return_value=([{"role": "user", "content": "hi"}], 10, True, False),
        ), mock.patch.object(agent.usage, "guard", return_value=""), mock.patch.object(
            agent.usage, "record"
        ), mock.patch.object(agent.time, "sleep"):
            with self.assertRaises(agent.ToolFallbackError) as ctx:
                agent._request_completion(
                    client, "test", "test-model", "system", [{"role": "user", "content": "hi"}], [], budget
                )
        self.assertEqual(client.calls, 1)
        self.assertIn("plain-text fallback", str(ctx.exception))
        self.assertIn("400", str(ctx.exception))

    def test_stale_tool_history_recovers_on_next_user_turn(self):
        def final_response():
            message = SimpleNamespace(content="ok", tool_calls=None)
            return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])

        messages = self._tool_history()

        def dispatch(name, arguments):
            return "session cleared"

        with mock.patch.object(
            agent, "get_llm_client", return_value=(object(), "test-model")
        ), mock.patch.object(agent, "get_tooling", return_value=([], dispatch)), mock.patch.object(
            agent, "build_system_prompt", return_value="system"
        ), mock.patch.object(
            agent,
            "_request_completion",
            side_effect=[agent.ToolFallbackError("provider rejected"), final_response()],
        ):
            with self.assertRaises(agent.AgentError):
                agent.run_agent("first prompt", messages, provider="test")
            self.assertTrue(all(message.get("role") != "tool" for message in messages))
            self.assertTrue(all("tool_calls" not in message for message in messages))
            self.assertEqual(agent.run_agent("second prompt", messages, provider="test"), "ok")


class TPMPacingTestCase(unittest.TestCase):
    def setUp(self):
        agent._RATE.clear()
        self.addCleanup(agent._RATE.clear)

    def test_tight_window_clamps_output_instead_of_sleeping(self):
        agent._note_rate_limit(
            "groq:test",
            {"x-ratelimit-remaining-tokens": "6000", "x-ratelimit-reset-tokens": "20s"},
        )
        with mock.patch.object(agent.time, "sleep") as sleep:
            reservation = agent._pace_before_request("groq:test", 3000, 4000)
        self.assertEqual(reservation, 3000)
        sleep.assert_not_called()

    def test_input_that_cannot_fit_waits_for_reset(self):
        agent._note_rate_limit(
            "groq:test",
            {"x-ratelimit-remaining-tokens": "1000", "x-ratelimit-reset-tokens": "2s"},
        )
        with mock.patch.object(agent.time, "sleep") as sleep:
            reservation = agent._pace_before_request("groq:test", 2000, 500)
        self.assertEqual(reservation, 500)
        sleep.assert_called_once()
        self.assertGreaterEqual(sleep.call_args.args[0], 1.0)

    def test_cached_tokens_reduce_billable_input_for_pacing(self):
        agent._note_rate_limit(
            "groq:test",
            {"x-ratelimit-remaining-tokens": "1500", "x-ratelimit-reset-tokens": "20s"},
            TokenUsage(input=2000, cached=1000),
        )
        with mock.patch.object(agent.time, "sleep") as sleep:
            reservation = agent._pace_before_request("groq:test", 2000, 500)
        self.assertEqual(reservation, 500)
        sleep.assert_not_called()
        self.assertEqual(agent._rate_state("groq:test")["cached_tokens"], 1000)

    def test_request_window_and_retry_after_headers_are_recorded(self):
        agent._note_rate_limit(
            "groq:test",
            {
                "x-ratelimit-remaining-requests": "0",
                "x-ratelimit-reset-requests": "3s",
                "retry-after": "7",
            },
        )
        state = agent._rate_state("groq:test")
        self.assertEqual(state["remaining_requests"], 0)
        self.assertEqual(state["retry_after"], 7.0)
        with mock.patch.object(agent.time, "sleep") as sleep:
            agent._pace_before_request("groq:test", 100, 100)
        sleep.assert_called_once()
        self.assertGreaterEqual(sleep.call_args.args[0], 7.0)

    def test_headerless_provider_never_sleeps_and_records_cache(self):
        agent._note_rate_limit("custom:test", None, TokenUsage(cached=42))
        self.assertEqual(agent._rate_state("custom:test")["cached_tokens"], 42)
        with mock.patch.object(agent.time, "sleep") as sleep:
            self.assertEqual(agent._pace_before_request("custom:test", 5000, 4000), 4000)
        sleep.assert_not_called()


class CliDotEnvIsolationTestCase(unittest.TestCase):
    def test_explicit_local_provider_starts_even_when_env_selects_unkeyed_remote(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary) / "repo"
            workspace.mkdir()
            state = Path(temporary) / "state"
            output = io.StringIO()
            with mock.patch.object(sys, "argv", [
                "pyharn", "--provider", "ollama",
                "-C", str(workspace), "--no-session",
            ]), mock.patch.object(main_module.config, "LLM_PROVIDER", "groq"), \
                 mock.patch.dict(os.environ, {"PYHARN_STATE_DIR": str(state)}), \
                 mock.patch("builtins.input", side_effect=EOFError), \
                 contextlib.redirect_stdout(output):
                # Restore runtime paths changed by initialize_runtime().
                names = ("WORKSPACE_DIR", "STATE_DIR", "SESSION_FILE", "MEMORY_FILE",
                         "MEMORY_BACKUP", "USAGE_FILE", "MODEL_STATE_FILE",
                         "CALIBRATION_FILE", "MCP_SERVER_ARGS")
                with contextlib.ExitStack() as stack:
                    for name in names:
                        stack.enter_context(mock.patch.object(config, name, getattr(config, name)))
                    main_module.main()
            self.assertIn(f"Workspace: {workspace}", output.getvalue())
            self.assertIn("Provider: Ollama", output.getvalue())


if __name__ == "__main__":
    unittest.main()
