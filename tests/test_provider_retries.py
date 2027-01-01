"""Provider retry policy: 413, 429 (with retry-after) and bounded 5xx.

The OpenAI SDK client is built with max_retries=0, so these decisions are made
explicitly in `_request_completion` and can be tested without a live provider.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

from openai import APIConnectionError, APITimeoutError

from src import agent, config, llm_client, providers


class FakeHTTPError(Exception):
    def __init__(self, status_code: int, headers=None, message: str | None = None):
        super().__init__(message or f"HTTP {status_code}")
        self.status_code = status_code
        self.response = SimpleNamespace(headers=headers or {})


def raw_response(response, headers=None):
    return SimpleNamespace(parse=lambda: response, headers=headers or {})


class FakeClient:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0
        self.requests = []
        completions = SimpleNamespace(
            with_raw_response=SimpleNamespace(create=self._create)
        )
        self.chat = SimpleNamespace(completions=completions)

    def _create(self, **kwargs):
        self.calls += 1
        self.requests.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class RetryPolicyTestCase(unittest.TestCase):
    def setUp(self):
        self.response = SimpleNamespace(usage=None, marker="success")
        self.budget = SimpleNamespace(
            max_input_tokens=10_000,
            max_output_tokens=1_000,
            context_window=20_000,
        )

    def _run(self, outcomes, max_retries=4, provider="test", model="test-model"):
        client = FakeClient(outcomes)
        messages = [{"role": "user", "content": "hello"}]
        compaction = SimpleNamespace(
            changed=False,
            eligible=False,
            after_tokens=0, before_tokens=0,
            threshold_tokens=0,
        )
        sleeper = mock.Mock()
        with mock.patch.object(
            agent, "maybe_auto_compact", return_value=compaction
        ), mock.patch.object(
            agent,
            "_prepare_payload",
            return_value=({"messages": messages}, 100, True, True),
        ) as prepare, mock.patch.object(
            agent, "LLM_MAX_RETRIES", max_retries
        ), mock.patch.object(
            agent, "compact_history", return_value=SimpleNamespace(messages=[])
        ), mock.patch.object(
            agent.usage, "record"
        ), mock.patch.object(
            agent.time, "sleep", sleeper
        ):
            result = agent._request_completion(
                client,
                provider,
                model,
                "system",
                messages,
                [],
                self.budget,
            )
        return result, client, sleeper, prepare, messages

    def test_413_compacts_the_history_and_retries_once(self):
        result, client, sleeper, prepare, messages = self._run(
            [FakeHTTPError(413, message="request too large"), raw_response(self.response)]
        )

        self.assertIs(result, self.response)
        self.assertEqual(client.calls, 2)
        self.assertEqual(prepare.call_count, 2)
        self.assertEqual(messages, [])
        sleeper.assert_not_called()

    def test_gemini_request_preserves_cached_usage_and_omits_sampling_overrides(self):
        for details in ({"cached_tokens": 12}, {"prompt_tokens_details": {"cached_tokens": 12}}):
            self.response.usage = details
            _, client, _, _, _ = self._run([raw_response(self.response)], provider="gemini",
                                            model="gemini-3.5-flash-lite")
            self.assertEqual(agent.context_view.reported.cached, 12)
            for field in ("frequency_penalty", "presence_penalty", "temperature", "top_k", "top_p"):
                self.assertNotIn(field, client.requests[0])

    def test_retry_after_date_and_request_window(self):
        with mock.patch.object(agent.time, "time", return_value=100):
            self.assertEqual(agent._retry_after_seconds({"Retry-After": "Thu, 01 Jan 1970 00:02:00 GMT"}, 1), 20)
        self.assertEqual(agent._retry_after_seconds({"x-ratelimit-reset-requests": "1m2.4s"}, 1), 60)
        self.assertEqual(agent._retry_after_seconds({"Retry-After": "3600"}, 1), 60)

    def test_tool_call_field_errors_do_not_retry_without_tools(self):
        for message in ("invalid thought_signature in tool_calls[0]", "invalid schema for tool_calls"):
            with self.subTest(message=message), self.assertRaises(FakeHTTPError):
                self._run([FakeHTTPError(400, message=message)])

    def test_budget_exceeded_names_provider_default(self):
        self.budget.max_output_tokens = None
        with mock.patch.object(config, "AUTO_COMPACT", False), mock.patch.object(
            agent, "_prepare_payload", return_value=([], 25_000, False, False)
        ), self.assertRaisesRegex(agent.BudgetExceeded, "max output provider default"):
            agent._request_completion(FakeClient([]), "test", "model", "system", [], [], self.budget)

    def test_configured_fifth_transient_retry(self):
        _, client, sleeper, _, _ = self._run(
            [FakeHTTPError(503)] * 5 + [raw_response(self.response)], max_retries=5
        )
        self.assertEqual(client.calls, 6)
        self.assertEqual(sleeper.call_count, 5)

    def test_a_second_413_is_not_retried_forever(self):
        with self.assertRaisesRegex(RuntimeError, "after one compaction"):
            self._run(
                [
                    FakeHTTPError(413, message="request too large"),
                    FakeHTTPError(413, message="still too large"),
                ]
            )

    def test_context_error_retries_even_with_auto_off(self):
        error = FakeHTTPError(400, message="context_length_exceeded")
        with mock.patch.object(config, "AUTO_COMPACT", False):
            _, client, sleeper, _, _ = self._run([error, raw_response(self.response)])
            self.assertEqual(client.calls, 2)
            sleeper.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, "Context overflow after one"):
                self._run([error, error])

    def test_success_headers_never_pace_the_next_request(self):
        self.budget.max_output_tokens = None
        response = raw_response(self.response, {"x-ratelimit-remaining-tokens": "0",
                                              "x-ratelimit-reset-tokens": "60s"})
        for _ in range(2):
            _, client, sleeper, _, _ = self._run([response])
            self.assertNotIn("max_tokens", client.requests[0])
            sleeper.assert_not_called()
        self.budget.max_output_tokens = 9999
        _, client, sleeper, _, _ = self._run([response])
        self.assertEqual(client.requests[0]["max_tokens"], 9999)
        sleeper.assert_not_called()

    def test_sdk_transport_settings_and_interrupt(self):
        with mock.patch.object(config, "LLM_TIMEOUT", 60.0), mock.patch.object(llm_client, "OpenAI") as sdk:
            llm_client.build_client("ollama")
            self.assertEqual(sdk.call_args.kwargs["timeout"], 60.0)
            self.assertEqual(sdk.call_args.kwargs["max_retries"], 0)
        with self.assertRaises(KeyboardInterrupt):
            self._run([KeyboardInterrupt()])

    def test_429_waits_for_the_retry_after_header(self):
        result, client, sleeper, _, _ = self._run(
            [
                FakeHTTPError(429, {"retry-after": "3"}),
                raw_response(self.response),
            ]
        )

        self.assertIs(result, self.response)
        self.assertEqual(client.calls, 2)
        sleeper.assert_called_once_with(3.0)

    def test_429_accepts_a_duration_style_reset_header(self):
        _, _, sleeper, _, _ = self._run(
            [
                FakeHTTPError(429, {"x-ratelimit-reset-tokens": "7.66s"}),
                raw_response(self.response),
            ]
        )

        sleeper.assert_called_once_with(7.66)

    def test_5xx_retries_are_bounded(self):
        with self.assertRaises(RuntimeError) as ctx:
            self._run(
                [FakeHTTPError(503)] * 5
            )

        self.assertIn("kept failing", str(ctx.exception))
        # Five attempts total.
        self.assertIn("4 retries", str(ctx.exception))

    def test_5xx_recovers_within_the_bound(self):
        result, client, sleeper, _, _ = self._run(
            [FakeHTTPError(500), raw_response(self.response)]
        )

        self.assertIs(result, self.response)
        self.assertEqual(client.calls, 2)
        sleeper.assert_called_once()

    def test_429_retries_are_capped_at_two(self):
        retries = 2
        error = FakeHTTPError(429, {"Retry-After": "90"})
        _, client, sleeper, _, _ = self._run([error] * retries + [raw_response(self.response)])
        self.assertEqual(client.calls, retries + 1)
        self.assertEqual(sleeper.call_args_list, [mock.call(60)] * retries)
        with self.assertRaisesRegex(RuntimeError, f"{retries} retries"):
            self._run([error] * (retries + 1))

    def test_transient_delay_and_client_errors(self):
        for error in (FakeHTTPError(503), TimeoutError(), ConnectionError(),
                      APITimeoutError(request=mock.Mock()), APIConnectionError(request=mock.Mock())):
            _, _, sleeper, _, _ = self._run([error] * 4 + [raw_response(self.response)])
            for index, call in enumerate(sleeper.call_args_list):
                self.assertLessEqual(2 ** index, call.args[0])
                self.assertLessEqual(call.args[0], 2 ** index + 0.5)
        for status in (400, 401, 403, 404):
            with self.assertRaises(FakeHTTPError):
                self._run([FakeHTTPError(status)])

    def test_no_retry_delay_after_final_5xx(self):
        with self.assertRaisesRegex(RuntimeError, "kept failing"):
            self._run([FakeHTTPError(500)], max_retries=0)


class DiagnosticRedactionTestCase(unittest.TestCase):
    def test_url_redaction_removes_userinfo_query_and_fragment(self):
        self.assertEqual(
            providers.redact_url("https://user:secret@example.test/v1?token=abc#frag"),
            "https://example.test/v1",
        )

    def test_error_redaction_removes_key_and_embedded_url_secrets(self):
        endpoint = providers.Provider(
            name="custom", label="Custom", base_url="https://host/v1",
            api_key="api-secret", api_key_source="CUSTOM_API_KEY",
            default_model="model", local=False,
        )
        result = providers.redact_error(
            "failed api-secret https://user:pw@host/v1?key=abc", endpoint
        )
        self.assertNotIn("api-secret", result)
        self.assertNotIn("pw", result)
        self.assertNotIn("key=abc", result)

    def test_sdk_status_body_is_preserved_and_credentials_are_redacted(self):
        endpoint = providers.Provider(
            name="custom", label="Custom", base_url="https://host/v1",
            api_key="api-secret", api_key_source="CUSTOM_API_KEY",
            default_model="model", local=False,
        )
        error = type("BadRequestError", (Exception,), {
            "body": {"error": {"message": "Invalid key api-secret at https://host/v1?token=abc"}},
        })("Error code: 400")
        result = providers.redact_error(error, endpoint)
        self.assertIn("Invalid key", result)
        self.assertNotIn("api-secret", result)
        self.assertNotIn("token=abc", result)


if __name__ == "__main__":
    unittest.main()
