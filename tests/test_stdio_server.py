from __future__ import annotations

import io
import json
import threading
import time
import unittest
from unittest.mock import patch

from src import config
from src.events import TextDelta, TurnCancelled, TurnStarted
from src.stdio_server import run


class JsonlProtocolTestCase(unittest.TestCase):
    def _run(self, incoming, *, router=None, run_agent_fn=None):
        output = io.StringIO()
        stderr = io.StringIO()
        with patch("sys.stderr", stderr), patch(
            "src.stdio_server.providers.resolve"
        ) as resolve, patch("src.stdio_server.models.active", return_value="test-model"), patch(
            "src.stdio_server.models.request_budget"
        ) as budget, patch("src.stdio_server.sandbox.is_restricted", return_value=False), patch(
            "src.stdio_server.config.WORKSPACE_DIR", config.WORKSPACE_DIR
        ):
            resolve.return_value.api_key_source = "TEST_API_KEY"
            resolve.return_value.local = False
            budget.return_value.context_window = 8192
            budget.return_value.max_output_tokens = 1024
            run(
                messages=[],
                provider="openai",
                input_stream=io.StringIO(incoming),
                output_stream=output,
                command_router=router,
                run_agent_fn=run_agent_fn,
                save_session_fn=lambda messages: None,
            )
        return [json.loads(line) for line in output.getvalue().splitlines()], stderr.getvalue()

    def test_hello_contains_protocol_and_runtime_metadata(self):
        messages, _ = self._run('{"type":"shutdown"}\n')
        hello = messages[0]
        self.assertEqual(hello["type"], "hello")
        self.assertEqual(hello["protocol_version"], 1)
        self.assertEqual(hello["provider"], "openai")
        self.assertEqual(hello["model"], "test-model")
        self.assertEqual(hello["auth_env"], "TEST_API_KEY")
        self.assertEqual(hello["context_window"], 8192)
        self.assertEqual(hello["sandbox"], "trusted")
        self.assertEqual(messages[-1], {"type": "bye"})

    def test_malformed_line_does_not_kill_protocol_loop(self):
        messages, _ = self._run('not json\n{"type":"shutdown"}\n')
        self.assertEqual(messages[1]["type"], "protocol_error")
        self.assertEqual(messages[-1]["type"], "bye")

    def test_command_result_captures_existing_command_output(self):
        def router(text):
            print("command output")
            return "openai", False

        messages, _ = self._run(
            '{"type":"command","id":"r1","text":"/provider"}\n{"type":"shutdown"}\n',
            router=router,
        )
        result = messages[1]
        self.assertEqual(result["type"], "command_result")
        self.assertEqual(result["id"], "r1")
        self.assertTrue(result["ok"])
        self.assertEqual(result["output"], "command output")
        self.assertIn("history_count", result["state"])

    def test_clear_is_busy_safe_and_returns_unchanged_state(self):
        gate = threading.Event()
        output, stderr = self._run(
            '{"type":"submit","text":"slow"}\n'
            '{"type":"command","id":"clear-1","text":"/clear"}\n'
            '{"type":"shutdown"}\n',
            run_agent_fn=lambda prompt, messages, **kwargs: gate.wait(0.2),
        )
        result = next(message for message in output if message.get("id") == "clear-1")
        self.assertTrue(result["ok"])
        self.assertEqual(result["output"], "Display cleared (context kept).")
        self.assertEqual(result["state"]["history_count"], 0)

    def test_stray_stdout_is_not_protocol_output(self):
        def router(text):
            print("accidental stdout noise")
            return "openai", False

        messages, stderr = self._run(
            '{"type":"command","id":"r2","text":"/provider"}\n{"type":"shutdown"}\n',
            router=router,
        )
        self.assertEqual(len(messages), 3)
        self.assertIn("accidental stdout noise", messages[1]["output"])
        self.assertEqual(messages[-1]["type"], "bye")

    def test_submit_uses_shared_runtime_and_emits_typed_events(self):
        seen = []

        def fake_agent(prompt, history, **kwargs):
            seen.append(prompt)
            kwargs["on_event"](TurnStarted(prompt=prompt))
            kwargs["on_event"](TextDelta(iteration=1, text="hello"))
            history.extend(
                [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": "hello"},
                ]
            )
            return "hello"

        messages, _ = self._run(
            '{"type":"submit","text":"hi"}\n{"type":"shutdown"}\n',
            run_agent_fn=fake_agent,
        )
        kinds = [message["type"] for message in messages]
        self.assertIn("turn_started", kinds)
        self.assertIn("text_delta", kinds)
        self.assertIn("turn_completed", kinds)
        self.assertEqual(seen, ["hi"])

    def test_submit_queues_while_busy_then_runs_fifo(self):
        class DelayedEof:
            def __init__(self):
                self.lines = iter(
                    [
                        '{"type":"submit","text":"first"}\n',
                        '{"type":"submit","text":"second"}\n',
                    ]
                )

            def readline(self):
                try:
                    line = next(self.lines)
                except StopIteration:
                    time.sleep(0.2)
                    return ""
                if '"second"' in line:
                    time.sleep(0.01)
                return line

        seen = []

        def fake_agent(prompt, history, **kwargs):
            seen.append(prompt)
            kwargs["on_event"](TurnStarted(prompt=prompt))
            time.sleep(0.04)
            history.extend(
                [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": prompt},
                ]
            )
            return prompt

        output = io.StringIO()
        with patch("src.stdio_server.providers.resolve") as resolve, patch(
            "src.stdio_server.models.active", return_value="test-model"
        ), patch("src.stdio_server.models.request_budget") as budget, patch(
            "src.stdio_server.sandbox.is_restricted", return_value=False
        ):
            resolve.return_value.api_key_source = "TEST_API_KEY"
            resolve.return_value.local = False
            budget.return_value.context_window = 8192
            budget.return_value.max_output_tokens = 1024
            run(
                messages=[],
                provider="openai",
                input_stream=DelayedEof(),
                output_stream=output,
                run_agent_fn=fake_agent,
                save_session_fn=lambda messages: None,
            )
        messages = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(seen, ["first", "second"])
        self.assertTrue(any(message["type"] == "prompt_queued" for message in messages))

    def test_cancel_message_cancels_active_runtime_turn(self):
        started = threading.Event()
        cancelled = threading.Event()

        def fake_agent(prompt, history, **kwargs):
            kwargs["on_event"](TurnStarted(prompt=prompt))
            started.set()
            if kwargs["cancel_event"].wait(1):
                cancelled.set()
                raise TurnCancelled("cancelled by protocol")
            return "not cancelled"

        messages, _ = self._run(
            '{"type":"submit","text":"wait"}\n'
            '{"type":"cancel"}\n'
            '{"type":"shutdown"}\n',
            run_agent_fn=fake_agent,
        )
        self.assertTrue(started.is_set())
        self.assertTrue(cancelled.is_set())
        self.assertTrue(
            any(
                message["type"] == "turn_completed" and message.get("cancelled")
                for message in messages
            )
        )

    def test_approval_response_is_bridged_from_protocol_to_worker(self):
        approval_ready = threading.Event()
        request_id = {}

        class ApprovalWriter(io.StringIO):
            def write(self, text):
                result = super().write(text)
                for line in text.splitlines():
                    try:
                        message = json.loads(line)
                    except ValueError:
                        continue
                    if message.get("type") == "approval_requested":
                        request_id["value"] = message["request_id"]
                        approval_ready.set()
                return result

        class ApprovalInput:
            def __init__(self):
                self.first = True
                self.last = False

            def readline(self):
                if self.first:
                    self.first = False
                    return '{"type":"submit","text":"approve"}\n'
                if not self.last:
                    self.last = True
                    if not approval_ready.wait(1):
                        return ""
                    return json.dumps(
                        {
                            "type": "approval_response",
                            "request_id": request_id["value"],
                            "decision": "session",
                        }
                    ) + "\n"
                return '{"type":"shutdown"}\n'

        def fake_agent(prompt, history, **kwargs):
            kwargs["on_event"](TurnStarted(prompt=prompt))
            answer = kwargs["approval_handler"]("shell", "echo safe")
            self.assertEqual(answer, "s")
            history.extend(
                [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": "approved"},
                ]
            )
            return "approved"

        output = ApprovalWriter()
        with patch("src.stdio_server.providers.resolve") as resolve, patch(
            "src.stdio_server.models.active", return_value="test-model"
        ), patch("src.stdio_server.models.request_budget") as budget, patch(
            "src.stdio_server.sandbox.is_restricted", return_value=False
        ):
            resolve.return_value.api_key_source = "TEST_API_KEY"
            resolve.return_value.local = False
            budget.return_value.context_window = 8192
            budget.return_value.max_output_tokens = 1024
            run(
                messages=[],
                provider="openai",
                input_stream=ApprovalInput(),
                output_stream=output,
                run_agent_fn=fake_agent,
                save_session_fn=lambda messages: None,
            )
        messages = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertTrue(any(message["type"] == "approval_requested" for message in messages))
        resolved = [message for message in messages if message["type"] == "approval_resolved"]
        self.assertEqual(resolved[0]["decision"], "session")
        self.assertEqual(messages[-1]["type"], "bye")


if __name__ == "__main__":
    unittest.main()
