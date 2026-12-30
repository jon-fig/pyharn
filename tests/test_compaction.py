"""Automatic compaction eligibility, thresholds, targets and preservation."""

import copy
import json
import unittest
from unittest import mock

from src import budget, config, main, model_catalog, models
from src.models import RequestBudget


def request_budget(limit: int) -> RequestBudget:
    return RequestBudget(
        model_id="test-model",
        provider="test",
        context_window=limit,
        max_input_tokens=limit,
        max_output_tokens=1000,
    )


def exchange(call_id: str, code: str, output: str) -> list[dict]:
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": "run_python_code",
                        "arguments": json.dumps({"code": code}),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": call_id, "content": output},
    ]


def conversation(turns: int, output_chars: int = 2000, code_chars: int = 100) -> list[dict]:
    """A session with ``turns`` user turns, one tool exchange and answer each."""
    messages: list[dict] = []
    for turn in range(1, turns + 1):
        messages.append({"role": "user", "content": f"User instruction {turn}"})
        messages.extend(
            exchange(
                f"call_{turn}",
                "print(1)" + "x" * code_chars,
                "result\n" * max(1, output_chars // 7),
            )
        )
        messages.append({"role": "assistant", "content": f"Finished turn {turn}"})
    return messages


SYSTEM = "You are a test agent."


def compact(messages, limit, threshold, target, enabled=True):
    with mock.patch.object(config, "AUTO_COMPACT", enabled), mock.patch.object(
        config, "AUTO_COMPACT_THRESHOLD", threshold
    ), mock.patch.object(
        config, "AUTO_COMPACT_TARGET", target
    ):
        return budget.maybe_auto_compact(SYSTEM, messages, [], request_budget(limit))


class CompactionTestCase(unittest.TestCase):
    def test_first_turn_can_compact(self):
        result = compact(conversation(1, output_chars=40_000), 10_000, 0.8, 0.65)
        self.assertTrue(result.changed)

    def test_short_turns_stay_verbatim_in_outbound_payload(self):
        messages = conversation(20, output_chars=50)
        result = compact(messages, 983_040, 0.8, 0.65)
        self.assertFalse(result.changed)
        payload, _, fits = budget.build_payload(SYSTEM, messages, [], 983_040)
        self.assertTrue(fits)
        self.assertEqual(payload[1:], messages)

    def test_model_window_triggers(self):
        contexts = {"groq": 131_072, "gemini": 1_048_576}
        metadata = lambda model, provider: mock.Mock(context=contexts[provider], output=65_536)
        with mock.patch.dict("os.environ", {}, clear=True), mock.patch.object(
            model_catalog, "model_metadata", side_effect=metadata
        ):
            for provider, model in [("groq", "openai/gpt-oss-20b"), ("gemini", "gemini-3.5-flash-lite")]:
                limit = models.request_budget(model, provider).max_input_tokens
                result = compact(conversation(1, output_chars=4 * limit), limit, 0.8, 0.65)
                self.assertEqual(result.threshold_tokens, int(limit * 0.8))
                self.assertTrue(result.changed)

    def test_stop_after_oldest_exchange_when_one_reduction_suffices(self):
        messages = conversation(4, output_chars=6000)
        before = budget.measure_request(SYSTEM, messages, []).tokens
        result = budget.compact_history(SYSTEM, messages, [], 8000, target_tokens=before - 500)
        self.assertTrue(result.reached_target)
        self.assertNotEqual(result.messages[2], messages[2])
        self.assertEqual(result.messages[3:], messages[3:])

    def test_unknown_context_only_uses_an_explicit_token_threshold(self):
        for threshold, changed in ((0.85, False), (200, True)):
            result = compact(conversation(3, output_chars=4000), None, threshold, 0.65)
            self.assertEqual(result.changed, changed)

    def test_absolute_threshold_is_respected(self):
        messages = conversation(turns=2, output_chars=40_000)
        # An absolute count (> 1) is a token budget, not a fraction.
        result = compact(messages, limit=100_000, threshold=500, target=400)
        self.assertTrue(result.changed)
        self.assertEqual(result.threshold_tokens, 500)

    def test_compaction_reaches_target(self):
        messages = conversation(turns=2, output_chars=20_000)
        result = compact(messages, limit=20_000, threshold=0.3, target=0.7)
        self.assertTrue(result.changed)
        self.assertGreater(result.before_tokens, result.threshold_tokens)
        self.assertLessEqual(result.after_tokens, result.target_tokens)
        self.assertEqual(result.after_tokens, result.after_estimate.tokens)

    def test_preserves_instructions_and_newest_exchange(self):
        messages = conversation(turns=2, output_chars=8_000, code_chars=4_000)
        original = copy.deepcopy(messages)
        result = compact(messages, limit=20_000, threshold=0.0001, target=0.0001)
        self.assertTrue(result.changed)

        # User instructions and assistant prose are never rewritten.
        self.assertEqual(result.messages[0], original[0])
        self.assertEqual(result.messages[3], original[3])
        self.assertEqual(result.messages[4], original[4])
        self.assertEqual(result.messages[7], original[7])

        # The newest exchange is replayed verbatim.
        self.assertEqual(result.messages[5], original[5])
        self.assertEqual(result.messages[6], original[6])

        # The older exchange is collapsed: head of arguments, one-line outcome.
        collapsed_arguments = result.messages[1]["tool_calls"][0]["function"]["arguments"]
        self.assertIn("chars collapsed", collapsed_arguments)
        self.assertTrue(result.messages[2]["content"].startswith("run_python_code(...) -> ok"))

        # The caller's history must not be mutated in place.
        self.assertEqual(messages, original)

    def test_no_stale_exchanges_to_collapse(self):
        # The entire recent exchange fits inside the token keep budget.
        messages = [
            {"role": "user", "content": "User instruction 1"},
            {"role": "assistant", "content": "Finished turn 1"},
            {"role": "user", "content": "User instruction 2"},
            *exchange("call_2", "print(2)", "result\n" * 500),
            {"role": "assistant", "content": "Finished turn 2"},
        ]
        result = compact(messages, limit=10_000, threshold=0.0001, target=0.0001)
        self.assertFalse(result.changed)
        self.assertIn("protected", result.reason)

    def test_disabled_compaction(self):
        messages = conversation(turns=3, output_chars=20_000)
        result = compact(messages, limit=10_000, threshold=0.0001, target=0.0001, enabled=False)
        self.assertFalse(result.eligible)
        self.assertFalse(result.changed)
        self.assertEqual(result.reason, "disabled")

    def test_request_still_oversized_after_compaction(self):
        messages = [{"role": "user", "content": "x" * 40_000}]
        payload, tokens, fits = budget.build_payload(
            SYSTEM, messages, [], request_budget(500)
        )
        self.assertFalse(fits)
        self.assertGreater(tokens, 500)
        self.assertEqual(payload[0], {"role": "system", "content": SYSTEM})

    def test_oversized_conversation_reports_unchanged_with_reason(self):
        messages = [{"role": "user", "content": "x" * 40_000}]
        result = compact(messages, limit=500, threshold=0.0001, target=0.0001)
        self.assertFalse(result.changed)
        self.assertGreater(result.after_tokens, result.target_tokens)
        self.assertIn("protected", result.reason)

    def test_manual_command_works_with_auto_off(self):
        for arguments in ([], ["1800"]):
            messages = conversation(6, output_chars=2600)
            newest = copy.deepcopy(messages[-4:])
            with mock.patch.object(config, "AUTO_COMPACT", False), mock.patch.object(
                main.agent, "build_system_prompt", return_value=SYSTEM
            ), mock.patch.object(
                main.agent, "get_tooling", return_value=([], None)
            ), mock.patch.object(main.models, "active", return_value="test"), mock.patch.object(
                main.models, "request_budget", return_value=request_budget(4000)
            ), mock.patch.object(main, "save_session") as save:
                summary = main._compact_command(messages, "test", arguments)
                self.assertIn("tokens, saved ~", summary)
                self.assertEqual(messages[-4:], newest)
                self.assertIn("first line: result", messages[2]["content"])
                save.assert_called_once()
                self.assertLessEqual(budget.measure_request(main.agent.build_system_prompt(), messages, []).tokens,
                                     int(arguments[0]) if arguments else 2600)
        for args in (["0"], ["-1"], ["2.3"], ["bad"], ["1", "2"]):
            self.assertIn("Usage", main._compact_command([], "test", args))

    def test_automatic_compaction_prefers_the_informative_summary(self):
        messages = conversation(turns=2, output_chars=40_000)
        result = compact(messages, limit=40_000, threshold=0.2, target=0.4)
        self.assertTrue(result.changed)
        self.assertTrue(result.reached_target)
        tool_texts = [
            message["content"]
            for message in result.messages
            if message.get("role") == "tool"
        ]
        self.assertTrue(any("first line:" in text for text in tool_texts))

    def test_error_results_are_preserved(self):
        messages = [
            {"role": "user", "content": "Fix the script"},
            *exchange(
                "call_1",
                "print(1)" * 400,
                "Error: File 'data.csv' not found. Available: a.csv, b.csv",
            ),
            {"role": "user", "content": "Try again"},
            *exchange("call_2", "print(2)", "ok"),
        ]
        compacted = budget.compact_history(SYSTEM, messages, [], 400, target_tokens=1).messages
        error_text = compacted[2]["content"]
        self.assertTrue(error_text.startswith("Error"))
        self.assertIn("data.csv", error_text)

    def test_original_requirements_survive_many_compactions(self):
        messages = conversation(turns=4, output_chars=8_000, code_chars=500)
        requirement = "Original requirement: clean both CSV files."
        messages.insert(0, {"role": "user", "content": requirement})
        result = compact(messages, limit=12_000, threshold=0.0001, target=0.0001)
        self.assertTrue(result.changed)
        self.assertEqual(result.messages[0]["content"], requirement)

    def test_repeated_compaction_is_idempotent(self):
        messages = conversation(turns=3, output_chars=8_000)
        first = compact(messages, 10_000, 0.001, 0.001).messages
        second = compact(first, 10_000, 0.001, 0.001).messages
        # Already-collapsed results are never rewritten as "ok (0.0 KB)".
        self.assertEqual(second, first)

        result = compact(first, limit=10_000, threshold=0.0001, target=0.0001)
        self.assertFalse(result.changed)
        self.assertIn("protected", result.reason)

    def test_accounting_reports_before_after_saved_and_percentage(self):
        messages = conversation(turns=4, output_chars=8_000)
        before = budget.measure_request(
            SYSTEM, messages, [], request_budget(20_000)
        ).tokens
        result = compact(messages, limit=20_000, threshold=0.0001, target=0.0001)
        self.assertTrue(result.changed)
        self.assertEqual(result.before_tokens, before)
        self.assertEqual(result.reduction, before - result.after_tokens)
        self.assertGreater(result.reduction, 0)
        self.assertGreater(result.percent_reduction, 0)
        self.assertLessEqual(result.percent_reduction, 100)

    def test_unreachable_target_reports_the_protected_floor(self):
        big = "result\n" * 2_000
        messages = [
            {"role": "user", "content": "Requirements: " + "x" * 40_000},
            *exchange("call_1", "print(1)", big),
            {"role": "user", "content": "continue"},
            *exchange("call_2", "print(2)", big),
        ]
        result = compact(messages, limit=20_000, threshold=0.0001, target=0.01)
        self.assertTrue(result.changed)
        self.assertFalse(result.reached_target)
        self.assertGreater(result.after_tokens, result.target_tokens)
        self.assertGreaterEqual(result.floor_tokens, result.after_tokens)
        self.assertIn("protected", result.reason)
        # The user's requirements are still there in full.
        self.assertEqual(result.messages[0]["content"], messages[0]["content"])


if __name__ == "__main__":
    unittest.main()
