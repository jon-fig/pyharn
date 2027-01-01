"""Asyncio runtime: FIFO queue, busy-safe commands, steer, approvals and fallback."""

import asyncio
import contextlib
import io
import sys
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from src import approval, config, main as main_module, session
from src.events import TurnCancelled, TurnCompleted, TurnStarted
from src.runtime import BUSY_MESSAGE, EventRenderer, Runtime


async def wait_until(predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.01)
    return predicate()


def make_runtime(
    *,
    messages=None,
    run_agent_fn=None,
    command_router=None,
    output=None,
    on_event=None,
    saved=None,
):
    saved = saved if saved is not None else []

    def save(items):
        saved.append([dict(item) for item in items])

    return Runtime(
        messages if messages is not None else [],
        "test",
        run_agent_fn=run_agent_fn,
        command_router=command_router,
        output=output if output is not None else (lambda *args, **kwargs: None),
        on_event=on_event,
        save_session_fn=save,
    ), saved


def order_agent(order, gates=None):
    gates = gates or {}

    def run(
        prompt,
        messages,
        provider=None,
        *,
        on_event=None,
        cancel_event=None,
        approval_handler=None,
    ):
        turn_id = f"turn-{prompt}"
        emit = on_event or (lambda event: None)
        emit(TurnStarted(prompt=prompt, turn_id=turn_id))
        snapshot = [dict(item) for item in messages]
        messages.append({"role": "user", "content": prompt})
        order.append(prompt)
        gate = gates.get(prompt)
        if gate is not None:
            while not gate.is_set():
                if cancel_event is not None and cancel_event.is_set():
                    break
                time.sleep(0.01)
        if cancel_event is not None and cancel_event.is_set():
            messages[:] = snapshot
            emit(
                TurnCompleted(
                    final_text="",
                    elapsed_ms=5.0,
                    cancelled=True,
                    turn_id=turn_id,
                )
            )
            raise TurnCancelled("cancelled")
        reply = f"reply to {prompt}"
        messages.append({"role": "assistant", "content": reply})
        emit(
            TurnCompleted(
                final_text=reply, elapsed_ms=10.0, cancelled=False, turn_id=turn_id
            )
        )
        return reply

    return run


class RuntimeQueueTestCase(unittest.TestCase):
    def test_second_prompt_is_queued_fifo_and_runs_after_first(self):
        events = []
        order = []
        gate = threading.Event()

        async def scenario():
            runtime, saved = make_runtime(
                run_agent_fn=order_agent(order, {"one": gate}),
                on_event=events.append,
            )
            await runtime.start()
            try:
                runtime.process_line("one")
                self.assertTrue(runtime.is_busy)
                runtime.process_line("two")
                runtime.process_line("three")
                self.assertEqual(
                    [item["preview"] for item in runtime.pending_prompts()],
                    ["two", "three"],
                )
                self.assertTrue(
                    await wait_until(
                        lambda: any(event.type == "prompt_queued" for event in events)
                    )
                )
                self.assertTrue(
                    await wait_until(
                        lambda: any(event.type == "queue_updated" for event in events)
                    )
                )
                gate.set()
                await runtime.wait_idle(timeout=2)
            finally:
                await runtime.stop()
            self.assertEqual(order, ["one", "two", "three"])
            self.assertEqual(
                [item["content"] for item in runtime.messages if item["role"] == "user"],
                ["one", "two", "three"],
            )
            # Saved only by the foreground finish path for each turn.
            self.assertEqual(len(saved), 3)

        asyncio.run(scenario())

    def test_queue_listing_and_clear_while_busy(self):
        order = []
        output = []
        gate = threading.Event()

        async def scenario():
            runtime, _ = make_runtime(
                run_agent_fn=order_agent(order, {"one": gate}),
                output=output.append,
            )
            await runtime.start()
            try:
                runtime.process_line("one")
                runtime.process_line("two")
                runtime.process_line("three")
                output.clear()
                runtime.process_line("/queue")
                listing = "\n".join(str(item) for item in output)
                self.assertIn("two", listing)
                self.assertIn("three", listing)
                output.clear()
                runtime.process_line("/queue clear")
                self.assertIn("Queue cleared", "\n".join(str(item) for item in output))
                self.assertEqual(runtime.pending_prompts(), [])
                output.clear()
                runtime.process_line("/queue")
                self.assertIn("No queued prompts", "\n".join(str(item) for item in output))
                gate.set()
                await runtime.wait_idle(timeout=2)
            finally:
                await runtime.stop()
            self.assertEqual(order, ["one"])

        asyncio.run(scenario())

    def test_cancel_and_stop_alias_stop_active_turn_cleanly(self):
        for command in ("/cancel", "/stop"):
            with self.subTest(command=command):
                events = []
                order = []
                gate = threading.Event()

                async def scenario():
                    runtime, _ = make_runtime(
                        run_agent_fn=order_agent(order, {"one": gate}),
                        on_event=events.append,
                    )
                    await runtime.start()
                    try:
                        runtime.process_line("one")
                        runtime.process_line(command)
                        await runtime.wait_idle(timeout=2)
                        self.assertFalse(runtime.is_busy)
                    finally:
                        await runtime.stop()
                    return runtime.messages

                messages = asyncio.run(scenario())
                self.assertEqual(messages, [])
                self.assertTrue(
                    any(
                        event.type == "turn_completed" and event.cancelled
                        for event in events
                    )
                )

    def test_steer_cancels_active_turn_and_runs_prompt_next(self):
        order = []
        gate = threading.Event()

        async def scenario():
            runtime, _ = make_runtime(
                run_agent_fn=order_agent(order, {"one": gate})
            )
            await runtime.start()
            try:
                runtime.process_line("one")
                runtime.process_line("three")
                runtime.process_line("/steer two")
                self.assertEqual(
                    [item["preview"] for item in runtime.pending_prompts()],
                    ["two", "three"],
                )
                await runtime.wait_idle(timeout=2)
            finally:
                await runtime.stop()

        asyncio.run(scenario())
        self.assertEqual(order, ["one", "two", "three"])

    def test_mutating_slash_commands_refuse_while_busy_and_run_when_idle(self):
        order = []
        gate = threading.Event()
        routed = []
        output = []

        async def scenario():
            runtime, _ = make_runtime(
                run_agent_fn=order_agent(order, {"one": gate}),
                command_router=routed.append,
                output=output.append,
            )
            await runtime.start()
            try:
                runtime.process_line("one")
                for command in (
                    "/new",
                    "/delete",
                    "/cd ..",
                    "/history #2",
                    "/history delete x",
                    "/undo",
                    "/compact",
                    "/provider gemini",
                    "/model list",
                    "/models refresh",
                ):
                    with self.subTest(command=command):
                        output.clear()
                        runtime.process_line(command)
                        self.assertIn(BUSY_MESSAGE, "\n".join(str(x) for x in output))
                self.assertEqual(routed, [])
                # Busy-safe commands stay available.
                output.clear()
                runtime.process_line("/help")
                self.assertIn("Busy-safe commands", "\n".join(str(x) for x in output))
                output.clear()
                runtime.process_line("/queue")
                self.assertNotIn(BUSY_MESSAGE, "\n".join(str(x) for x in output))
                output.clear()
                runtime.process_line("/clear")
                self.assertNotIn(BUSY_MESSAGE, "\n".join(str(x) for x in output))
                self.assertEqual(routed, ["/clear"])
                gate.set()
                await runtime.wait_idle(timeout=2)
                runtime.process_line("/new")
                self.assertEqual(routed, ["/clear", "/new"])
            finally:
                await runtime.stop()

        asyncio.run(scenario())


class RuntimeApprovalTestCase(unittest.TestCase):
    def setUp(self):
        approval.set_approver(None)
        approval.clear_session_allows()
        self.addCleanup(approval.set_approver, None)
        self.addCleanup(approval.clear_session_allows)

    def _approval_agent(self, results, checks=1):
        def run(
            prompt,
            messages,
            provider=None,
            *,
            on_event=None,
            cancel_event=None,
            approval_handler=None,
        ):
            emit = on_event or (lambda event: None)
            turn_id = "turn-approval"
            emit(TurnStarted(prompt=prompt, turn_id=turn_id))
            found = []
            with approval.turn_handler(approval_handler):
                for _ in range(checks):
                    found.append(approval.check("shell", "command='echo hi'"))
            results.append(found)
            if cancel_event is not None and cancel_event.is_set():
                emit(
                    TurnCompleted(
                        final_text="", elapsed_ms=1.0, cancelled=True, turn_id=turn_id
                    )
                )
                raise TurnCancelled("cancelled")
            emit(
                TurnCompleted(
                    final_text="approved",
                    elapsed_ms=2.0,
                    cancelled=False,
                    turn_id=turn_id,
                )
            )
            return "approved"

        return run

    def _no_stdin_patches(self):
        stack = contextlib.ExitStack()
        bad_stdin = SimpleNamespace(
            isatty=lambda: (_ for _ in ()).throw(AssertionError("stdin touched"))
        )
        stack.enter_context(mock.patch.object(approval.sys, "stdin", bad_stdin))
        stack.enter_context(
            mock.patch(
                "builtins.input",
                side_effect=AssertionError("foreground stdin touched"),
            )
        )
        stack.enter_context(
            mock.patch.object(
                approval.prompt_input,
                "read_input",
                side_effect=AssertionError("prompt_input touched"),
            )
        )
        stack.enter_context(mock.patch.object(config, "APPROVAL_SHELL", "ask"))
        return stack

    def test_yes_once_answer_resolves_worker_without_stdin_race(self):
        results = []
        events = []

        async def scenario():
            runtime, _ = make_runtime(
                run_agent_fn=self._approval_agent(results, checks=1),
                on_event=events.append,
            )
            await runtime.start()
            try:
                with self._no_stdin_patches():
                    runtime.process_line("approve")
                    self.assertTrue(
                        await wait_until(lambda: runtime.pending_approval is not None)
                    )
                    pending = runtime.pending_approval
                    self.assertEqual(pending["category"], "shell")
                    self.assertIn("command='echo hi'", pending["details"])
                    runtime.process_line("y")
                    await runtime.wait_idle(timeout=2)
            finally:
                await runtime.stop()

        asyncio.run(scenario())
        self.assertEqual(results, [[True]])
        requested = [e for e in events if e.type == "approval_requested"]
        resolved = [e for e in events if e.type == "approval_resolved"]
        self.assertEqual(len(requested), 1)
        self.assertEqual([e.decision for e in resolved], ["yes_once"])

    def test_session_allow_propagates_without_second_prompt(self):
        results = []
        events = []

        async def scenario():
            runtime, _ = make_runtime(
                run_agent_fn=self._approval_agent(results, checks=2),
                on_event=events.append,
            )
            await runtime.start()
            try:
                with self._no_stdin_patches():
                    runtime.process_line("approve")
                    self.assertTrue(
                        await wait_until(lambda: runtime.pending_approval is not None)
                    )
                    runtime.process_line("s")
                    await runtime.wait_idle(timeout=2)
            finally:
                await runtime.stop()

        asyncio.run(scenario())
        self.assertEqual(results, [[True, True]])
        self.assertIn("shell", approval.session_allows())
        resolved = [e for e in events if e.type == "approval_resolved"]
        self.assertEqual([e.decision for e in resolved], ["session"])
        self.assertEqual(
            len([e for e in events if e.type == "approval_requested"]), 1
        )

    def test_empty_or_no_answer_denies(self):
        for answer in ("", "n"):
            with self.subTest(answer=answer):
                results = []
                events = []

                async def scenario():
                    runtime, _ = make_runtime(
                        run_agent_fn=self._approval_agent(results, checks=1),
                        on_event=events.append,
                    )
                    await runtime.start()
                    try:
                        with self._no_stdin_patches():
                            runtime.process_line("approve")
                            self.assertTrue(
                                await wait_until(
                                    lambda: runtime.pending_approval is not None
                                )
                            )
                            runtime.process_line(answer)
                            await runtime.wait_idle(timeout=2)
                    finally:
                        await runtime.stop()

                asyncio.run(scenario())
                self.assertEqual(results, [[False]])
                resolved = [e for e in events if e.type == "approval_resolved"]
                self.assertEqual([e.decision for e in resolved], ["deny"])

    def test_cancel_during_approval_denies_and_cancels_cleanly(self):
        results = []
        events = []

        async def scenario():
            runtime, _ = make_runtime(
                run_agent_fn=self._approval_agent(results, checks=1),
                on_event=events.append,
            )
            await runtime.start()
            try:
                with self._no_stdin_patches():
                    runtime.process_line("approve")
                    self.assertTrue(
                        await wait_until(lambda: runtime.pending_approval is not None)
                    )
                    runtime.process_line("/cancel")
                    await runtime.wait_idle(timeout=2)
                    self.assertFalse(runtime.is_busy)
                    self.assertIsNone(runtime.pending_approval)
            finally:
                await runtime.stop()

        asyncio.run(scenario())
        self.assertEqual(results, [[False]])
        resolved = [e for e in events if e.type == "approval_resolved"]
        self.assertEqual([e.decision for e in resolved], ["deny"])
        self.assertTrue(
            any(e.type == "turn_completed" and e.cancelled for e in events)
        )


class RuntimeRendererTestCase(unittest.TestCase):
    def test_compact_tool_thinking_and_streaming_renderer_lines(self):
        written = []

        def output(*args, **kwargs):
            text = " ".join(str(arg) for arg in args) if args else ""
            if kwargs.get("end", "\n") == "\n":
                text += "\n"
            written.append(text)

        renderer = EventRenderer(output=output, show_thinking=True, columns=80)
        renderer(TurnStarted(prompt="hi", turn_id="t1"))
        renderer(
            __import__("src.events", fromlist=["ToolRequested"]).ToolRequested(
                call_id="c1", name="read_file", summary="a.py", turn_id="t1"
            )
        )
        renderer(
            __import__("src.events", fromlist=["ThinkingDelta"]).ThinkingDelta(
                iteration=1, text="reasoning line", turn_id="t1"
            )
        )
        renderer(
            __import__("src.events", fromlist=["ThinkingDone"]).ThinkingDone(
                iteration=1, text="reasoning line", turn_id="t1"
            )
        )
        renderer(
            __import__("src.events", fromlist=["TextDelta"]).TextDelta(
                iteration=1, text="hello ", turn_id="t1"
            )
        )
        renderer(
            __import__("src.events", fromlist=["TextDelta"]).TextDelta(
                iteration=1, text="world", turn_id="t1"
            )
        )
        renderer(
            TurnCompleted(final_text="hello world", elapsed_ms=4200.0, cancelled=False, turn_id="t1")
        )
        text = "".join(written)
        self.assertIn("• Read a.py", text)
        self.assertIn("• Thinking", text)
        self.assertIn("• Thought", text)
        self.assertIn("hello world", text)
        self.assertIn("[Done in 4.2s]", text)

    def test_renderer_marks_cancelled_completion(self):
        written = []
        renderer = EventRenderer(output=lambda text="", **kwargs: written.append(str(text)))
        renderer(TurnStarted(prompt="hi", turn_id="t1"))
        renderer(
            TurnCompleted(final_text="", elapsed_ms=1800.0, cancelled=True, turn_id="t1")
        )
        self.assertIn("[Interrupted in 1.8s]", "".join(written))


class NonTtyFallbackTestCase(unittest.TestCase):
    def test_non_tty_repl_runs_synchronously_without_runtime_or_errors(self):
        temporary = __import__("tempfile").TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        workspace = __import__("pathlib").Path(temporary.name) / "repo"
        workspace.mkdir()
        state = __import__("pathlib").Path(temporary.name) / "state"
        endpoint = SimpleNamespace(
            label="Test endpoint",
            name="ollama",
            base_url="http://localhost:11434/v1",
            api_key_source="env",
            local=True,
        )
        output = io.StringIO()
        agent_mock = mock.Mock(return_value="ok")
        with mock.patch.object(sys, "argv", ["agent", "-C", str(workspace), "--no-session"]), \
             mock.patch.object(sys, "stdin", SimpleNamespace(isatty=lambda: False)), \
             mock.patch.object(main_module.providers, "resolve", return_value=endpoint), \
             mock.patch.object(main_module.models, "active", return_value="test-model"), \
             mock.patch.object(main_module, "_describe", return_value="empty"), \
             mock.patch.object(main_module, "_budget_line", return_value="test budget"), \
             mock.patch.object(main_module, "run_agent", agent_mock), \
             mock.patch.object(main_module, "_run_interactive_repl") as interactive, \
             mock.patch.dict(__import__("os").environ, {"PYHARN_STATE_DIR": str(state)}), \
             mock.patch("builtins.input", side_effect=["hello", EOFError()]), \
             contextlib.redirect_stdout(output):
            names = (
                "WORKSPACE_DIR", "STATE_DIR", "SESSION_FILE", "MEMORY_FILE",
                "MEMORY_BACKUP", "USAGE_FILE", "MODEL_STATE_FILE",
                "CALIBRATION_FILE", "MCP_SERVER_ARGS",
            )
            with contextlib.ExitStack() as stack:
                for name in names:
                    stack.enter_context(
                        mock.patch.object(config, name, getattr(config, name))
                    )
                stack.enter_context(mock.patch.object(main_module, "repo_context"))
                main_module.main()
        text = output.getvalue()
        self.assertIn("Agent:", text)
        self.assertIn("ok", text)
        agent_mock.assert_called_once()
        interactive.assert_not_called()
        self.assertIn("hello", agent_mock.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
