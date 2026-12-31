"""Cancellation: streaming, retry waits, command groups and agent rollback."""

import contextlib
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from src import agent, command_runner, config, provider_calls
from src.events import TurnCancelled


class FakeHTTPError(Exception):
    def __init__(self, status_code: int, headers=None):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code
        self.headers = headers or {}
        self.response = SimpleNamespace(headers=self.headers)


def raw_response(response, headers=None):
    return SimpleNamespace(parse=lambda: response, headers=headers or {})


class FakeClient:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(
                with_raw_response=SimpleNamespace(create=self._create)
            )
        )

    def _create(self, **kwargs):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def chunk(delta=None, finish_reason=None):
    return SimpleNamespace(
        choices=[SimpleNamespace(index=0, delta=delta or {}, finish_reason=finish_reason)]
    )


def delta(content=None):
    return SimpleNamespace(content=content)


class FakeStream:
    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.closed = False

    def __iter__(self):
        yield from self.chunks

    def close(self):
        self.closed = True


def budget():
    return SimpleNamespace(
        max_input_tokens=100_000,
        max_output_tokens=1_000,
        context_window=200_000,
    )


class CancellationTestCase(unittest.TestCase):
    def setUp(self):
        self.compaction = SimpleNamespace(
            changed=False,
            eligible=False,
            after_tokens=0,
            before_tokens=0,
            threshold_tokens=0,
        )

    @contextlib.contextmanager
    def _patched_provider(self, **config_values):
        values = {"LLM_STREAM": True, "SHOW_THINKING": True, "THINKING_REQUEST": "off"}
        values.update(config_values)
        with contextlib.ExitStack() as stack:
            for key, value in values.items():
                stack.enter_context(mock.patch.object(config, key, value))
            stack.enter_context(
                mock.patch.object(agent, "maybe_auto_compact", return_value=self.compaction)
            )
            stack.enter_context(
                mock.patch.object(
                    agent,
                    "_prepare_payload",
                    return_value=(
                        [{"role": "system", "content": "system"}, {"role": "user", "content": "hi"}],
                        50,
                        True,
                        True,
                    ),
                )
            )
            stack.enter_context(mock.patch.object(agent.usage, "record"))
            stack.enter_context(mock.patch.object(agent.tokenization, "record_calibration"))
            yield stack

    def test_cancel_stops_streaming_mid_chunks_with_no_retry(self):
        cancel_event = threading.Event()
        stream = FakeStream(
            [
                chunk(delta=delta(content="first")),
                chunk(delta=delta(content="second")),
                chunk(delta=delta(), finish_reason="stop"),
            ]
        )
        client = FakeClient([raw_response(stream)])
        events = []

        def on_event(event):
            events.append(event)
            if event.type == "text_delta":
                cancel_event.set()

        with self._patched_provider(), self.assertRaises(TurnCancelled):
            provider_calls._request_completion(
                client,
                "test",
                "test-model",
                "system",
                [{"role": "user", "content": "hi"}],
                [],
                budget(),
                on_event=on_event,
                cancel_event=cancel_event,
            )
        self.assertEqual(client.calls, 1)
        self.assertTrue(stream.closed)
        self.assertEqual([e.text for e in events if e.type == "text_delta"], ["first"])

    def test_cancel_before_request_makes_no_call(self):
        cancel_event = threading.Event()
        cancel_event.set()
        client = FakeClient([])
        with self._patched_provider(), self.assertRaises(TurnCancelled):
            provider_calls._request_completion(
                client,
                "test",
                "test-model",
                "system",
                [{"role": "user", "content": "hi"}],
                [],
                budget(),
                cancel_event=cancel_event,
            )
        self.assertEqual(client.calls, 0)

    def test_cancel_interrupts_429_and_5xx_backoff_immediately(self):
        for error in (
            FakeHTTPError(429, {"Retry-After": "30"}),
            FakeHTTPError(503, {}),
        ):
            with self.subTest(status=error.status_code):
                cancel_event = threading.Event()
                client = FakeClient([error, error, error])
                timer = threading.Timer(0.05, cancel_event.set)
                timer.start()
                started = time.monotonic()
                try:
                    with self._patched_provider(), self.assertRaises(TurnCancelled):
                        provider_calls._request_completion(
                            client,
                            "test",
                            "test-model",
                            "system",
                            [{"role": "user", "content": "hi"}],
                            [],
                            budget(),
                            cancel_event=cancel_event,
                        )
                finally:
                    timer.cancel()
                    timer.join(timeout=0.2)
                elapsed = time.monotonic() - started
                self.assertLess(elapsed, 1.0)
                self.assertEqual(client.calls, 1)

    def test_cancel_terminates_spawned_child_process_group(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        workspace = Path(temporary.name)
        cancel_event = threading.Event()
        timer = threading.Timer(0.3, cancel_event.set)
        started = time.monotonic()
        with mock.patch.object(config, "WORKSPACE_DIR", workspace):
            timer.start()
            try:
                with self.assertRaises(TurnCancelled):
                    command_runner.run_command(
                        {"command": "sleep 30 & echo $! > child.pid; wait", "timeout": 10},
                        cancel_event=cancel_event,
                    )
            finally:
                timer.cancel()
                timer.join(timeout=0.2)
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 4.0)
        pid_file = workspace / "child.pid"
        self.assertTrue(pid_file.exists())
        pid = int(pid_file.read_text(encoding="utf-8").strip().split()[0])
        deadline = time.monotonic() + 2
        alive = True
        while time.monotonic() < deadline:
            try:
                stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
            except OSError:
                alive = False
                break
            if stat_text.rsplit(")", 1)[1].split()[0] == "Z":
                alive = False
                break
            time.sleep(0.05)
        self.assertFalse(alive, f"child process {pid} is still running after cancel")

    def test_agent_rolls_back_when_cancelled_after_response(self):
        cancel_event = threading.Event()
        call = SimpleNamespace(
            id="call_1",
            function=SimpleNamespace(name="read_file", arguments='{"path": "a.py"}'),
        )
        tool_response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="", tool_calls=[call]),
                    finish_reason="tool_calls",
                )
            ]
        )
        previous = [
            {"role": "user", "content": "old"},
            {"role": "assistant", "content": "old reply"},
        ]
        messages = [dict(item) for item in previous]
        events = []

        def fake_completion(
            client, provider, model, system, history, schemas, b, allow_tools=True, **kwargs
        ):
            cancel_event.set()
            return tool_response

        def dispatch(name, arguments):
            return "result"

        with mock.patch.object(
            agent, "get_llm_client", return_value=(object(), "test-model")
        ), mock.patch.object(
            agent, "get_tooling", return_value=([], dispatch)
        ), mock.patch.object(
            agent, "build_system_prompt", return_value="system"
        ), mock.patch.object(
            agent.models, "request_budget", return_value=budget()
        ), mock.patch.object(
            agent, "_request_completion", side_effect=fake_completion
        ), mock.patch.object(agent, "maybe_auto_compact", return_value=self.compaction):
            with self.assertRaises(TurnCancelled):
                agent.run_agent(
                    "new prompt",
                    messages,
                    provider="test",
                    on_event=events.append,
                    cancel_event=cancel_event,
                )
        self.assertEqual(messages, previous)
        completed = [e for e in events if e.type == "turn_completed"]
        self.assertEqual(len(completed), 1)
        self.assertTrue(completed[0].cancelled)

    def test_agent_checks_cancel_between_tool_calls_and_rolls_back(self):
        cancel_event = threading.Event()
        calls = [
            SimpleNamespace(
                id=f"call_{index}",
                function=SimpleNamespace(name="read_file", arguments='{"path": "a.py"}'),
            )
            for index in (1, 2)
        ]
        tool_response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="", tool_calls=calls),
                    finish_reason="tool_calls",
                )
            ]
        )
        previous = []
        messages = []
        executed = []
        events = []

        def dispatch(name, arguments):
            if name == "clear_session":
                return "ok"
            executed.append(name)
            cancel_event.set()
            return "result"

        with mock.patch.object(
            agent, "get_llm_client", return_value=(object(), "test-model")
        ), mock.patch.object(
            agent, "get_tooling", return_value=([], dispatch)
        ), mock.patch.object(
            agent, "build_system_prompt", return_value="system"
        ), mock.patch.object(
            agent.models, "request_budget", return_value=budget()
        ), mock.patch.object(
            agent, "_request_completion", return_value=tool_response
        ):
            with self.assertRaises(TurnCancelled):
                agent.run_agent(
                    "new prompt",
                    messages,
                    provider="test",
                    on_event=events.append,
                    cancel_event=cancel_event,
                )
        self.assertEqual(executed, ["read_file"])
        self.assertEqual(messages, previous)
        self.assertTrue(
            any(e.type == "turn_completed" and e.cancelled for e in events)
        )

    def test_agent_keyboard_interrupt_rolls_back_and_emits_cancelled(self):
        messages = [{"role": "user", "content": "old"}]
        previous = list(messages)
        events = []
        with mock.patch.object(
            agent, "get_llm_client", return_value=(object(), "test-model")
        ), mock.patch.object(
            agent, "get_tooling", return_value=([], lambda name, args: "ok")
        ), mock.patch.object(
            agent, "build_system_prompt", return_value="system"
        ), mock.patch.object(
            agent.models, "request_budget", return_value=budget()
        ), mock.patch.object(
            agent, "_request_completion", side_effect=KeyboardInterrupt
        ):
            with self.assertRaises(KeyboardInterrupt):
                agent.run_agent(
                    "new prompt", messages, provider="test", on_event=events.append
                )
        self.assertEqual(messages, previous)
        self.assertTrue(
            any(e.type == "turn_completed" and e.cancelled for e in events)
        )


if __name__ == "__main__":
    unittest.main()
