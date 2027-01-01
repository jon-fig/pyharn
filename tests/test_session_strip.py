"""Workspace recent sessions, sanitized replay and active/inactive delete semantics."""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from unittest.mock import patch

from src import config, models, session, stdio_server
from src.events import TurnStarted
from src.main import _handle_slash_command
from src.main import main as main_entry
from src.runtime import BUSY_MESSAGE
from src.stdio_server import run
from src.workspace import WorkspaceSwitcher


class SessionStripTestCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.workspace = self.base / "workspace"
        self.other = self.base / "other"
        self.workspace.mkdir()
        self.other.mkdir()
        self.enterContext(
            patch.dict(
                os.environ,
                {"XDG_DATA_HOME": str(self.base / "xdg"), "PYHARN_STATE_DIR": ""},
            )
        )
        for name in (
            "WORKSPACE_DIR",
            "STATE_DIR",
            "SESSION_FILE",
            "MEMORY_FILE",
            "MEMORY_BACKUP",
            "USAGE_FILE",
            "MODEL_STATE_FILE",
            "CALIBRATION_FILE",
            "MCP_SERVER_ARGS",
        ):
            self.enterContext(patch.object(config, name, getattr(config, name)))
        self.enterContext(patch.object(models, "_override", {}))
        self.enterContext(patch.object(session, "_enabled", True))
        self.enterContext(patch("src.workspace.mcp_client.restart_bridge"))
        self.enterContext(patch.object(config, "LLM_PROVIDER", "openai"))
        config.initialize_runtime(self.workspace, state_dir=self.base / "state")
        session.fresh()
        self.addCleanup(session.fresh)

    # ------------------------------------------------------------- helpers
    def _write_chat(
        self,
        chat_id: str,
        title: str,
        updated_at: float,
        messages: list | None = None,
        workspace: Path | None = None,
    ) -> None:
        directory = config.SESSION_FILE.parent / "sessions"
        directory.mkdir(parents=True, exist_ok=True)
        record = {
            "id": chat_id,
            "workspace": str(workspace or config.WORKSPACE_DIR),
            "created_at": updated_at,
            "updated_at": updated_at,
            "title": title,
            "messages": messages
            if messages is not None
            else [
                {"role": "user", "content": title},
                {"role": "assistant", "content": "ok"},
            ],
        }
        (directory / f"{chat_id}.json").write_text(
            json.dumps(record, ensure_ascii=False), encoding="utf-8"
        )

    def _router(self, messages: list, switcher=None):
        switcher = switcher or WorkspaceSwitcher()

        def route(text):
            return _handle_slash_command(text, "openai", messages, switcher)

        return route

    def _run_stdio(
        self,
        incoming: str,
        *,
        router=None,
        run_agent_fn=None,
        save_session_fn=lambda messages: None,
        messages: list | None = None,
    ):
        output = io.StringIO()
        stderr = io.StringIO()
        with patch("sys.stderr", stderr), patch(
            "src.stdio_server.providers.resolve"
        ) as resolve, patch(
            "src.stdio_server.models.active", return_value="test-model"
        ), patch("src.stdio_server.models.request_budget") as budget, patch(
            "src.stdio_server.sandbox.is_restricted", return_value=False
        ):
            resolve.return_value.api_key_source = "TEST_API_KEY"
            resolve.return_value.local = False
            budget.return_value.context_window = 8192
            budget.return_value.max_output_tokens = 1024
            run(
                messages=messages if messages is not None else [],
                provider="openai",
                input_stream=io.StringIO(incoming),
                output_stream=output,
                command_router=router,
                run_agent_fn=run_agent_fn,
                save_session_fn=save_session_fn,
            )
        return [json.loads(line) for line in output.getvalue().splitlines()]

    # --------------------------------------------------------------- tests
    def test_rename_persists_sanitized_title_across_turns_and_resume(self):
        messages = [{"role": "user", "content": "original"}, {"role": "assistant", "content": "ok"}]
        session.save_session(messages)
        chat_id = session._active["id"]
        session.rename("  My\nnew\r\nchat\x00\x07  ")
        self.assertEqual(session.current_title(), "My new chat")
        messages.extend([{"role": "user", "content": "next"}, {"role": "assistant", "content": "yes"}])
        session.save_session(messages)
        self.assertEqual(session.recent_sessions()[0]["title"], "My new chat")
        session.fresh()
        session.load_session(chat_id)
        self.assertEqual(session.current_title(), "My new chat")
        self.assertIn("My new chat", session.history_command([], messages))
        session.rename("é" * 150)
        self.assertEqual(session.current_title(), "é" * 100)
        record = json.loads((session._directory() / f"{chat_id}.json").read_text())
        self.assertEqual(record["title"], "é" * 100)

    def test_rename_pending_title_and_empty_rejection(self):
        session.rename("Future chat")
        self.assertEqual(session.current_title(), "Future chat")
        self.assertEqual(session.recent_sessions(), [])
        with self.assertRaises(ValueError):
            session.rename("\x00\n\t ")
        self.assertEqual(session.current_title(), "Future chat")
        messages = [{"role": "user", "content": "first"}, {"role": "assistant", "content": "ok"}]
        session.save_session(messages)
        self.assertEqual(session.recent_sessions()[0]["title"], "Future chat")
        session.fresh()
        self.assertEqual(session.current_title(), "Untitled")

    def test_rename_jsonl_updates_state_and_bare_command_reports_title(self):
        messages = [{"role": "user", "content": "first"}, {"role": "assistant", "content": "ok"}]
        session.save_session(messages)
        events = self._run_stdio(
            '{"type":"command","id":"r1","text":"/rename Custom title"}\n'
            '{"type":"command","id":"r2","text":"/rename"}\n'
            '{"type":"command","id":"r3","text":"/rename \\u0000"}\n'
            '{"type":"shutdown"}\n', messages=messages, router=self._router(messages),
        )
        results = [e for e in events if e["type"] == "command_result"]
        self.assertTrue(results[0]["ok"])
        self.assertEqual(results[0]["state"]["recent_sessions"][0]["title"], "Custom title")
        self.assertEqual(results[1]["output"], "Current title: Custom title. Usage: /rename <new title>")
        self.assertFalse(results[2]["ok"])

    def test_rename_is_busy_guarded(self):
        from src.runtime import Runtime
        output = []
        runtime = Runtime([], "openai", command_router=self._router([]), output=output.append)
        runtime._active = True
        runtime.process_line("/rename changed")
        self.assertEqual(output, [BUSY_MESSAGE])
        self.assertEqual(session.current_title(), "Untitled")
        runtime._pending_approval = {"request_id": "still-waiting"}
        runtime.process_line("/rename changed")
        self.assertEqual(output, [BUSY_MESSAGE, BUSY_MESSAGE])
        self.assertIsNotNone(runtime._pending_approval)

    def test_recent_sessions_scoped_sorted_capped_and_sanitized(self):
        self._write_chat("chat-0", "oldest", 100.0)
        self._write_chat("chat-1", "one", 101.0)
        self._write_chat("chat-2", "two", 102.0)
        self._write_chat("chat-3", "three", 103.0)
        self._write_chat("chat-4", "four", 104.0)
        self._write_chat("chat-5", "Line one\nLine\x07 two", 105.0)
        self._write_chat("empty", "ignored", 106.0, messages=[])
        self._write_chat("elsewhere", "other ws", 107.0, workspace=self.other)

        recent = session.recent_sessions()
        self.assertEqual(
            [item["id"] for item in recent],
            ["chat-5", "chat-4", "chat-3", "chat-2", "chat-1"],
        )
        self.assertEqual(recent[0]["title"], "Line one Line two")
        self.assertNotIn("\n", recent[0]["title"])
        self.assertEqual(recent[0]["message_count"], 2)
        self.assertEqual(
            set(recent[0]),
            {"id", "title", "updated_at", "message_count"},
        )

    def test_hello_and_command_result_include_recent_sessions(self):
        self._write_chat("chat-a", "alpha", 100.0)
        self._write_chat("chat-b", "beta", 200.0)

        def router(text):
            print("ok output")
            return "openai", False

        events = self._run_stdio(
            '{"type":"command","id":"c1","text":"/provider"}\n{"type":"shutdown"}\n',
            router=router,
        )
        hello = next(event for event in events if event["type"] == "hello")
        self.assertEqual(
            [item["id"] for item in hello["recent_sessions"]], ["chat-b", "chat-a"]
        )
        result = next(event for event in events if event["type"] == "command_result")
        self.assertEqual(
            [item["id"] for item in result["state"]["recent_sessions"]],
            ["chat-b", "chat-a"],
        )
        self.assertEqual(result["state"]["recent_sessions"][0]["title"], "beta")

    def test_default_startup_is_fresh_even_with_saved_workspace_chats(self):
        self._write_chat("chat-a", "saved earlier", 100.0)
        output = io.StringIO()
        endpoint = SimpleNamespace(
            label="Test endpoint",
            name="openai",
            base_url="http://localhost:11434/v1",
            api_key_source="env",
            local=True,
            describe=lambda: "openai",
        )
        with patch.object(sys, "argv", ["agent"]), patch.object(
            config, "validate_config"
        ), patch.object(config, "initialize_runtime"), patch.object(
            config, "require_supported_interpreter"
        ), patch(
            "src.main.providers.resolve", return_value=endpoint
        ), patch(
            "src.main.models.active", return_value="test-model"
        ), patch(
            "src.main._budget_line", return_value="test budget"
        ), patch("builtins.input", side_effect=[EOFError()]), contextlib.redirect_stdout(
            output
        ):
            main_entry()
        self.assertIn("history: empty", output.getvalue())

    def test_history_open_returns_sanitized_replay_transcript(self):
        self._write_chat(
            "chat-replay",
            "image chat",
            100.0,
            messages=[
                {"role": "system", "content": "SECRET SYSTEM PROMPT"},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "look at this"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                    ],
                },
                {"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "function": {"name": "read_file"}}]},
                {"role": "tool", "tool_call_id": "t1", "content": "raw tool JSON blob"},
                {"role": "assistant", "content": "final readable answer"},
            ],
        )
        self._write_chat("chat-other", "other", 90.0)
        messages = []
        events = self._run_stdio(
            '{"type":"command","id":"c1","text":"/history open chat-replay"}\n'
            '{"type":"shutdown"}\n',
            router=self._router(messages),
            messages=messages,
        )
        result = next(event for event in events if event["type"] == "command_result")
        self.assertTrue(result["ok"])
        self.assertIn("transcript", result)
        transcript = result["transcript"]
        self.assertEqual(
            [turn["role"] for turn in transcript], ["user", "assistant"]
        )
        self.assertIn("[attached image:", transcript[0]["content"])
        self.assertNotIn("base64,", transcript[0]["content"])
        self.assertNotIn("SECRET SYSTEM PROMPT", json.dumps(transcript))
        self.assertNotIn("raw tool JSON blob", json.dumps(transcript))
        self.assertEqual(transcript[1]["content"], "final readable answer")
        self.assertEqual(result["state"]["session_id"], "chat-replay")

    def test_inactive_history_delete_preserves_active_chat(self):
        self._write_chat("chat-active", "active chat", 100.0)
        self._write_chat("chat-other", "other chat", 90.0)
        messages = session.load_session("chat-active")
        active_id = session._active["id"]
        before = list(messages)
        events = self._run_stdio(
            '{"type":"command","id":"c1","text":"/history delete chat-other"}\n'
            '{"type":"shutdown"}\n',
            router=self._router(messages),
            messages=messages,
        )
        result = next(event for event in events if event["type"] == "command_result")
        self.assertTrue(result["ok"])
        self.assertNotIn("transcript", result)
        self.assertEqual(messages, before)
        self.assertEqual(session._active["id"], active_id)
        self.assertFalse(
            (config.SESSION_FILE.parent / "sessions" / "chat-other.json").exists()
        )
        self.assertEqual(
            [item["id"] for item in result["state"]["recent_sessions"]],
            ["chat-active"],
        )

    def test_active_history_delete_resets_chat(self):
        self._write_chat("chat-active", "active chat", 100.0)
        self._write_chat("chat-other", "other chat", 90.0)
        messages = session.load_session("chat-active")
        events = self._run_stdio(
            '{"type":"command","id":"c1","text":"/history delete chat-active"}\n'
            '{"type":"shutdown"}\n',
            router=self._router(messages),
            messages=messages,
        )
        result = next(event for event in events if event["type"] == "command_result")
        self.assertTrue(result["ok"])
        self.assertEqual(result["transcript"], [])
        self.assertEqual(messages, [])
        self.assertIsNone(session._active)
        self.assertIsNone(result["state"]["session_id"])
        self.assertEqual(result["state"]["history_count"], 0)
        self.assertEqual(
            [item["id"] for item in result["state"]["recent_sessions"]],
            ["chat-other"],
        )

    def test_history_open_resume_delete_and_new_are_busy_guarded(self):
        self._write_chat("chat-a", "chat a", 100.0)
        self._write_chat("chat-b", "chat b", 90.0)

        def fake_agent(prompt, history, **kwargs):
            kwargs["on_event"](TurnStarted(prompt=prompt))
            time.sleep(0.3)
            history.extend(
                [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": "done"},
                ]
            )
            return "done"

        incoming = (
            '{"type":"submit","text":"slow"}\n'
            '{"type":"command","id":"open","text":"/history open chat-a"}\n'
            '{"type":"command","id":"delete","text":"/history delete chat-b"}\n'
            '{"type":"command","id":"new","text":"/new"}\n'
            '{"type":"shutdown"}\n'
        )
        events = self._run_stdio(
            incoming,
            router=self._router([]),
            run_agent_fn=fake_agent,
        )
        for request_id in ("open", "delete", "new"):
            result = next(
                event
                for event in events
                if event.get("type") == "command_result" and event.get("id") == request_id
            )
            self.assertFalse(result["ok"])
            self.assertEqual(result["output"], BUSY_MESSAGE)
        self.assertTrue(
            (config.SESSION_FILE.parent / "sessions" / "chat-a.json").exists()
        )
        self.assertTrue(
            (config.SESSION_FILE.parent / "sessions" / "chat-b.json").exists()
        )

    def test_brand_new_turn_emits_lightweight_state_update(self):
        def fake_agent(prompt, history, **kwargs):
            kwargs["on_event"](TurnStarted(prompt=prompt))
            history.extend(
                [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": "hi"},
                ]
            )
            return "hi"

        events = self._run_stdio(
            '{"type":"submit","text":"fresh topic"}\n{"type":"shutdown"}\n',
            run_agent_fn=fake_agent,
            save_session_fn=session.save_session,
        )
        state_events = [event for event in events if event["type"] == "state"]
        self.assertEqual(len(state_events), 1)
        recent = state_events[0]["state"]["recent_sessions"]
        self.assertEqual(recent[0]["title"], "fresh topic")
        self.assertEqual(recent[0]["message_count"], 2)
        self.assertIsNotNone(state_events[0]["state"]["session_id"])

    def test_cd_refreshes_recent_sessions_to_destination_workspace(self):
        config.initialize_runtime(self.workspace, state_dir=self.base / "state")
        session.fresh()
        self._write_chat("chat-here", "here chat", 100.0)
        config.initialize_runtime(self.other)
        session.fresh()
        self._write_chat("chat-there", "there chat", 200.0)
        config.initialize_runtime(self.workspace, state_dir=self.base / "state")
        session.fresh()
        messages = []
        events = self._run_stdio(
            f'{{"type":"command","id":"c1","text":"/cd {self.other}"}}\n'
            '{"type":"shutdown"}\n',
            router=self._router(messages),
            messages=messages,
        )
        result = next(event for event in events if event["type"] == "command_result")
        self.assertTrue(result["ok"])
        self.assertEqual(Path(result["state"]["workspace"]), self.other.resolve())
        self.assertEqual(
            [item["id"] for item in result["state"]["recent_sessions"]],
            ["chat-there"],
        )


if __name__ == "__main__":
    unittest.main()
