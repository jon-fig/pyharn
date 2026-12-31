"""`--no-session` must not touch the user's real conversation file.

The incident: the harness was started with `--no-session`, but the exit path
still called save_session([]) and replaced `.agent/session.json` with an empty
conversation. The flag now disables loading, saving and clearing at the
persistence boundary, so no caller can bypass it.
"""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from src import main as main_module
from src import session


class SessionSafetyTestCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "session.json"
        self.saved = {"version": 1, "messages": [{"role": "user", "content": "keep me"}, {"role": "assistant", "content": "ok"}]}
        self.path.write_text(json.dumps(self.saved), encoding="utf-8")
        self.original = self.path.read_bytes()

        startup = mock.patch.object(main_module.config, "initialize_runtime")
        startup.start()
        self.addCleanup(startup.stop)
        patcher = mock.patch.object(session.config, "SESSION_FILE", self.path)
        patcher.start()
        self.addCleanup(patcher.stop)
        session.set_session_enabled(True)
        self.addCleanup(session.set_session_enabled, True)

    def _endpoint(self):
        return SimpleNamespace(
            label="Test endpoint",
            name="ollama",
            base_url="http://localhost:11434/v1",
            api_key_source="env",
            local=True,
        )

    def _run_main(self, argv, inputs, run_agent=None):
        """Runs the REPL with canned input, without touching a real provider."""
        output = io.StringIO()
        agent = run_agent or mock.Mock(return_value="ok")
        with mock.patch.object(sys, "argv", ["agent", *argv]), mock.patch.object(
            main_module.providers, "resolve", return_value=self._endpoint()
        ), mock.patch.object(
            main_module.models, "active", return_value="test-model"
        ), mock.patch.object(
            main_module, "_describe", return_value="1 messages"
        ), mock.patch.object(
            main_module, "_budget_line", return_value="test budget"
        ), mock.patch.object(
            main_module, "run_agent", agent
        ), mock.patch(
            "builtins.input", side_effect=list(inputs)
        ), contextlib.redirect_stdout(output):
            main_module.main()
        self.output = output.getvalue()
        return agent

    def test_no_session_disables_load_save_and_clear(self):
        session.set_session_enabled(False)

        self.assertEqual(session.load_session(), [])
        session.save_session([{"role": "user", "content": "do not persist"}])
        session.clear_session_file()

        self.assertTrue(self.path.exists())
        self.assertEqual(self.path.read_bytes(), self.original)

    def test_a_no_session_launch_and_exit_leave_the_file_untouched(self):
        self._run_main(["--no-session"], [EOFError()])

        self.assertTrue(self.path.exists())
        self.assertEqual(self.path.read_bytes(), self.original)

    def test_an_interrupted_no_session_run_also_leaves_the_file_untouched(self):
        self._run_main(
            ["--no-session"],
            ["a prompt that fails", EOFError()],
            run_agent=mock.Mock(side_effect=main_module.AgentError("provider down")),
        )

        self.assertTrue(self.path.exists())
        self.assertEqual(self.path.read_bytes(), self.original)

    def test_normal_saving_still_works(self):
        messages = [{"role": "user", "content": "new conversation"}, {"role": "assistant", "content": "ok"}]
        session.save_session(messages)

        self.assertEqual(session.load_session(), messages)
        self.assertEqual(self.path.read_bytes(), self.original)

    def test_start_fresh_continue_and_specific_id(self):
        self.path.unlink()
        self._run_main([], [EOFError()])
        self.assertFalse((self.path.parent / "sessions").exists())
        def answer(prompt, messages, **kwargs):
            messages.extend([{"role": "user", "content": prompt}, {"role": "assistant", "content": "ok"}])
            return "ok"
        self._run_main([], ["first chat", EOFError()], answer)
        first = session.records()[0]["id"]
        self._run_main([], ["second chat", EOFError()], answer)
        self.assertEqual([chat["title"] for chat in session.records()], ["second chat", "first chat"])
        for flags, title in ((["-c"], "second chat"), (["-s", first[:-2]], "first chat")):
            def inspect(prompt, messages, **kwargs):
                self.assertEqual(messages[0]["content"], title)
                return "ok"
            self._run_main(flags, ["check", EOFError()], inspect)
        with self.assertRaisesRegex(SystemExit, "Session not found"):
            self._run_main(["--session", "nonexistent"], [])

    def test_interrupted_turn_is_not_replayed(self):
        def interrupt(prompt, messages, **kwargs):
            self.assertEqual(messages, [])
            messages.append({"role": "user", "content": prompt})
            if prompt != "hello":
                messages.append({"role": "assistant", "tool_calls": [{"id": "unfinished"}]})
                raise KeyboardInterrupt
            messages.append({"role": "assistant", "content": "hi"})
            return "hi"
        self._run_main([], ["unfinished request", "hello", EOFError()], interrupt)
        self.assertIn("[Interrupted]", self.output)
        self.assertEqual(session.load_session()[0]["content"], "hello")

    def test_resume_sanitizes_and_persists_crash_tail(self):
        complete = self.saved["messages"]
        for tail in ([{"role": "user", "content": "dangling"}],
                     [{"role": "user", "content": "dangling"},
                      {"role": "assistant", "tool_calls": [{"id": "a"}, {"id": "b"}]},
                      {"role": "tool", "tool_call_id": "a", "content": "done"}]):
            session.fresh()
            session.save_session(complete + tail)
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(session.load_session(), complete)
            self.assertIn("interrupted turn", out.getvalue())
            self.assertEqual(session.records()[0]["count"], len(complete))

    def test_history_switch_delete_and_legacy_import_once(self):
        self.assertEqual(session.load_session(), self.saved["messages"])
        legacy_id = session.records()[0]["id"]
        messages = self.saved["messages"].copy()
        session.fresh()
        session.save_session(messages)
        current_id = session.records()[0]["id"]
        self.assertIn("* #1", session.history_command(["list", "1"], messages))
        messages.extend([{"role": "user", "content": "more"}, {"role": "assistant", "content": "ok"}])
        with self.assertRaises(ValueError):
            session.history_command(["#99"], messages)
        main_module.context_view.capture({"messages": []})
        session.history_command(["open", "#2"], messages)
        self.assertIsNone(main_module.context_view.request)
        self.assertEqual(len(messages), 2)
        session.history_command(["resume", current_id], messages)
        self.assertEqual(len(messages), 4)
        session.history_command(["delete", legacy_id], messages)
        self.assertEqual(len(messages), 4)
        session.history_command(["delete", current_id], messages)
        self.assertEqual(messages, [])
        self.assertIn("No saved chats", session.history_command([], messages))
        self.assertEqual(self.path.read_bytes(), self.original)

    def test_new_preserves_chat_and_delete_discards_active(self):
        def answer(prompt, messages, **kwargs):
            self.assertEqual(messages, [])
            messages.extend([{"role": "user", "content": prompt}, {"role": "assistant", "content": "ok"}])
            return "ok"
        self._run_main([], ["save this", "/new", "discard this", "/delete", "/history", EOFError()], answer)
        self.assertEqual([chat["title"] for chat in session.records()], ["save this", "keep me"])
        self.assertIn("Chat deleted; started fresh.", self.output)

    def test_clear_keeps_context_and_saved_session(self):
        messages = [{"role": "user", "content": "keep this"}]
        session.save_session(messages)
        session_id = session._active["id"]
        path = session._directory() / f"{session_id}.json"
        before = path.read_bytes()
        provider, exiting = main_module._handle_slash_command(
            "/clear", "ollama", messages, mock.Mock()
        )
        self.assertEqual(provider, "ollama")
        self.assertFalse(exiting)
        self.assertEqual(messages, [{"role": "user", "content": "keep this"}])
        self.assertEqual(session._active["id"], session_id)
        self.assertEqual(path.read_bytes(), before)

    def test_session_save_failure_does_not_terminate_repl(self):
        with mock.patch.object(main_module, "save_session", side_effect=OSError("disk full")):
            output = io.StringIO()
            with mock.patch.object(sys, "argv", ["agent", "--no-session"]), mock.patch.object(
                main_module.providers, "resolve", return_value=self._endpoint()
            ), mock.patch.object(main_module.models, "active", return_value="test-model"), mock.patch.object(
                main_module, "_describe", return_value="empty"
            ), mock.patch.object(main_module, "_budget_line", return_value="test budget"), mock.patch(
                "builtins.input", side_effect=["hello", EOFError()]
            ), mock.patch.object(main_module, "run_agent", return_value="ok"), contextlib.redirect_stdout(output):
                main_module.main()
        self.assertIn("Could not save conversation", output.getvalue())

    def test_a_failed_normal_run_keeps_the_existing_conversation(self):
        self._run_main(
            [],
            ["a prompt that fails", EOFError()],
            run_agent=mock.Mock(side_effect=main_module.AgentError("provider down")),
        )

        # A fresh failed chat cannot overwrite the imported conversation.
        self.assertEqual(
            session.load_session(), self.saved["messages"]
        )
        self.assertTrue(self.path.exists())


if __name__ == "__main__":
    unittest.main()
