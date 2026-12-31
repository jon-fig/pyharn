"""Per-turn tool-execution ceiling and duplicate-call semantics."""

import contextlib
import io
import json
import unittest
from types import SimpleNamespace
from unittest import mock

from src import agent, config


def tool_response(count: int, name: str = "run_python_code", code: str = "print(1)"):
    calls = [
        SimpleNamespace(
            id=f"call_{index}",
            function=SimpleNamespace(name=name, arguments=json.dumps({"code": code})),
        )
        for index in range(count)
    ]
    message = SimpleNamespace(content="", tool_calls=calls)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="tool_calls")]
    )


def final_response(text: str = "done"):
    message = SimpleNamespace(content=text, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])


def run_turn(responses, max_tool_calls: int, dedupe: bool):
    executed: list[tuple[str, dict]] = []

    def dispatch(name, arguments):
        if name == "clear_session":
            return "session cleared"
        executed.append((name, arguments))
        return f"result {len(executed)}"

    messages: list[dict] = []
    with mock.patch.object(
        agent, "get_llm_client", return_value=(object(), "test-model")
    ), mock.patch.object(
        agent, "get_tooling", return_value=([], dispatch)
    ), mock.patch.object(
        agent, "_request_completion", side_effect=list(responses)
    ), mock.patch.object(
        agent, "build_system_prompt", return_value="system"
    ), mock.patch.object(
        config, "MAX_TOOL_CALLS_PER_TURN", max_tool_calls
    ), mock.patch.object(
        config, "DEDUPE_TOOL_CALLS", dedupe
    ):
        result = agent.run_agent("do the thing", messages, provider="test")

    return result, messages, executed


def tool_messages(messages: list[dict]) -> list[dict]:
    return [message for message in messages if message.get("role") == "tool"]


class ToolCallLimitTestCase(unittest.TestCase):
    def test_executions_are_capped_per_turn(self):
        result, messages, executed = run_turn(
            [tool_response(5), final_response()], max_tool_calls=2, dedupe=False
        )
        self.assertEqual(result, "done")
        self.assertEqual(len(executed), 2)

        # Every requested call still receives a tool message, so the provider
        # never sees an unanswered tool_call id.
        results = tool_messages(messages)
        self.assertEqual(len(results), 5)
        skipped = [item for item in results if "limit" in item["content"]]
        self.assertEqual(len(skipped), 3)

    def test_limit_is_a_floor_of_one(self):
        result, messages, executed = run_turn(
            [tool_response(2), final_response()], max_tool_calls=0, dedupe=False
        )
        self.assertEqual(result, "done")
        self.assertEqual(len(executed), 1)


class DuplicateToolCallTestCase(unittest.TestCase):
    def test_identical_calls_execute_by_default(self):
        result, messages, executed = run_turn(
            [tool_response(2), final_response()], max_tool_calls=10, dedupe=False
        )
        self.assertEqual(result, "done")
        # Identical arguments can still produce different results, so the second
        # call must actually run.
        self.assertEqual(len(executed), 2)
        self.assertEqual(tool_messages(messages)[1]["content"], "result 2")

    def test_opt_in_dedupe_replays_the_earlier_result(self):
        result, messages, executed = run_turn(
            [tool_response(2), final_response()], max_tool_calls=10, dedupe=True
        )
        self.assertEqual(result, "done")
        self.assertEqual(len(executed), 1)
        self.assertTrue(
            tool_messages(messages)[1]["content"].startswith("[Not executed again:")
        )


class IterationLimitHonestyTestCase(unittest.TestCase):
    def _run(self, responses, max_iterations=1, max_tool_calls=40):
        calls: list[tuple[str, bool]] = []
        iterator = iter(responses)

        def fake_completion(
            client, provider, model_name, system_prompt, messages, tool_schemas, budget,
            allow_tools=True,
        ):
            calls.append((system_prompt, allow_tools))
            return next(iterator)

        def dispatch(name, arguments):
            return "session cleared"

        output = io.StringIO()
        messages: list[dict] = []
        with mock.patch.object(
            agent, "get_llm_client", return_value=(object(), "test-model")
        ), mock.patch.object(
            agent, "get_tooling", return_value=([], dispatch)
        ), mock.patch.object(
            agent, "build_system_prompt", return_value="system"
        ), mock.patch.object(
            agent, "_request_completion", side_effect=fake_completion
        ), mock.patch.object(
            config, "MAX_ITERATIONS", max_iterations
        ), mock.patch.object(
            config, "MAX_TOOL_CALLS_PER_TURN", max_tool_calls
        ), contextlib.redirect_stdout(output):
            result = agent.run_agent("do the thing", messages, provider="test")
        return result, messages, calls, output.getvalue()

    def test_iteration_cap_sends_honest_no_tools_prompt_and_cli_notice(self):
        result, messages, calls, output = self._run([final_response("done")], max_iterations=1)
        self.assertEqual(result, "done")
        self.assertEqual(len(calls), 1)
        prompt, allow_tools = calls[0]
        self.assertFalse(allow_tools)
        self.assertIn("MAX_ITERATIONS (1)", prompt)
        self.assertIn("what you actually completed", prompt)
        self.assertIn("what remains undone", prompt)
        self.assertIn("Never claim a file was modified", prompt)
        self.assertIn("[Agent] Reached MAX_ITERATIONS (1); summarizing without further tool calls.", output)

    def test_tool_call_cap_forces_honest_final_no_tools_response(self):
        result, messages, calls, output = self._run(
            [tool_response(2), final_response("done")], max_iterations=25, max_tool_calls=1
        )
        self.assertEqual(result, "done")
        self.assertEqual(len(calls), 2)
        self.assertTrue(calls[0][1])
        self.assertFalse(calls[1][1])
        self.assertIn("MAX_TOOL_CALLS_PER_TURN (1)", calls[1][0])
        self.assertIn(
            "[Agent] Reached MAX_TOOL_CALLS_PER_TURN (1); summarizing without further tool calls.",
            output,
        )
        skipped = [m for m in messages if m.get("role") == "tool" and "not run" in m["content"]]
        self.assertTrue(skipped)

    def test_empty_forced_answer_does_not_claim_work_was_completed(self):
        result, messages, calls, output = self._run([final_response("")], max_iterations=1)
        self.assertIn("MAX_ITERATIONS (1)", result)
        self.assertIn("No further tools were executed", result)
        self.assertIn("remaining work is not done", result)
        self.assertEqual(messages[-1]["role"], "assistant")

    def test_empty_reply_with_tools_available_is_not_a_limit(self):
        result, messages, calls, _ = self._run([final_response("  ")], max_iterations=2)
        self.assertTrue(calls[0][1])
        self.assertIn("empty reply", result)
        self.assertNotIn("limit", result.lower())
        self.assertEqual(messages[-1], {"role": "assistant", "content": result})


if __name__ == "__main__":
    unittest.main()
