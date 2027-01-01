"""Streaming assembly, reasoning extraction, compatibility fallbacks and length parity."""

import contextlib
import json
import unittest
from types import SimpleNamespace
from unittest import mock

from openai.types.chat.chat_completion_message import ChatCompletionMessage

from src import agent, config, provider_calls
from src.events import ApprovalResolved, ThinkingDelta, ThinkingDone, TurnCancelled


class FakeHTTPError(Exception):
    def __init__(self, status_code: int, message: str | None = None):
        super().__init__(message or f"HTTP {status_code}")
        self.status_code = status_code
        self.response = SimpleNamespace(headers={})


def raw_response(response, headers=None):
    return SimpleNamespace(parse=lambda: response, headers=headers or {})


class FakeStream:
    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.closed = False

    def __iter__(self):
        yield from self.chunks

    def close(self):
        self.closed = True


class ExplodingStream(FakeStream):
    def __iter__(self):
        yield chunk(delta=delta(content="partial"))
        raise ValueError("malformed stream")


class FakeClient:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.requests = []
        self.calls = 0
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(
                with_raw_response=SimpleNamespace(create=self._create)
            )
        )

    def _create(self, **kwargs):
        self.calls += 1
        self.requests.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def chunk(delta=None, finish_reason=None, usage=None, **extra):
    payload = {
        "choices": []
        if delta is None and finish_reason is None
        else [{"index": 0, "delta": delta or {}, "finish_reason": finish_reason}]
    }
    if usage is not None:
        payload["usage"] = usage
    payload.update(extra)
    return SimpleNamespace(**payload)


def delta(content=None, reasoning_content=None, reasoning=None, thought=None, tool_calls=None, extra_content=None):
    values = {}
    if content is not None:
        values["content"] = content
    if reasoning_content is not None:
        values["reasoning_content"] = reasoning_content
    if reasoning is not None:
        values["reasoning"] = reasoning
    if thought is not None:
        values["thought"] = thought
    if tool_calls is not None:
        values["tool_calls"] = tool_calls
    if extra_content is not None:
        values["extra_content"] = extra_content
    return SimpleNamespace(**values)


def tool_delta(index=0, call_id=None, name=None, arguments=None, extra_content=None):
    values = {"index": index}
    if call_id is not None:
        values["id"] = call_id
        values["type"] = "function"
    if name is not None or arguments is not None:
        values["function"] = SimpleNamespace(name=name, arguments=arguments)
    if extra_content is not None:
        values["extra_content"] = extra_content
    return SimpleNamespace(**values)


def nonstream_response(text="hi", finish_reason="stop", tool_calls=None, message_extra=None):
    values = {"role": "assistant", "content": text, "tool_calls": tool_calls}
    if message_extra:
        values.update(message_extra)
    message = SimpleNamespace(**values)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish_reason)],
        usage=None,
    )


def budget():
    return SimpleNamespace(
        max_input_tokens=100_000,
        max_output_tokens=1_000,
        context_window=200_000,
    )


class StreamingTestCase(unittest.TestCase):
    def setUp(self):
        self.compaction = SimpleNamespace(
            changed=False,
            eligible=False,
            after_tokens=0,
            before_tokens=0,
            threshold_tokens=0,
        )

    @contextlib.contextmanager
    def _patch(self, **config_values):
        values = {
            "LLM_STREAM": True,
            "SHOW_THINKING": True,
            "THINKING_REQUEST": "off",
        }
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
            stack.enter_context(mock.patch.object(agent.time, "sleep"))
            yield stack

    def _request(self, client, provider="test", events=None, **config_values):
        messages = [{"role": "user", "content": "hi"}]
        events = events if events is not None else []
        with self._patch(**config_values):
            response = provider_calls._request_completion(
                client,
                provider,
                "test-model",
                "system",
                messages,
                [],
                budget(),
                on_event=events.append,
            )
        return response, client, events

    def test_streamed_text_deltas_are_emitted_live_and_assembled(self):
        stream = FakeStream(
            [
                chunk(delta=delta(content="Hel")),
                chunk(delta=delta(content="lo")),
                chunk(delta=delta(), finish_reason="stop", usage={"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}),
            ]
        )
        client = FakeClient([raw_response(stream)])
        response, client, events = self._request(client)
        self.assertEqual(response.choices[0].message.content, "Hello")
        self.assertEqual(response.choices[0].finish_reason, "stop")
        self.assertTrue(client.requests[0]["stream"])
        self.assertEqual(client.requests[0]["stream_options"], {"include_usage": True})
        self.assertTrue(stream.closed)
        text_events = [event for event in events if event.type == "text_delta"]
        self.assertEqual([event.text for event in text_events], ["Hel", "lo"])
        usage_events = [event for event in events if event.type == "usage_updated"]
        self.assertEqual(len(usage_events), 1)
        self.assertEqual(usage_events[0].input_tokens, 3)
        self.assertEqual(usage_events[0].total_tokens, 5)

    def test_malformed_stream_is_closed_and_propagated_as_a_turn_error_input(self):
        stream = ExplodingStream([])
        client = FakeClient([raw_response(stream)])
        with self.assertRaisesRegex(ValueError, "malformed stream"):
            self._request(client)
        self.assertTrue(stream.closed)
        self.assertEqual(client.calls, 1)

    def test_tool_call_deltas_merge_and_keep_extra_content(self):
        signature = {"google": {"thought_signature": "signed-token=="}}
        stream = FakeStream(
            [
                chunk(
                    delta=delta(
                        tool_calls=[
                            tool_delta(
                                index=0,
                                call_id="call_1",
                                name="read_",
                                arguments='{"pa',
                                extra_content=signature,
                            )
                        ]
                    )
                ),
                chunk(
                    delta=delta(
                        tool_calls=[
                            tool_delta(index=0, name="file", arguments='th": "a.py"}')
                        ]
                    )
                ),
                chunk(delta=delta(), finish_reason="tool_calls"),
            ]
        )
        response, _, _ = self._request(FakeClient([raw_response(stream)]))
        calls = response.choices[0].message.tool_calls
        self.assertEqual(len(calls), 1)
        call = calls[0]
        self.assertEqual(call.id, "call_1")
        self.assertEqual(call.function.name, "read_file")
        self.assertEqual(call.function.arguments, '{"path": "a.py"}')
        self.assertEqual(call.extra_content, signature)
        stored = agent._message_dict(response.choices[0].message)
        self.assertEqual(stored["tool_calls"][0]["extra_content"], signature)

    def test_reasoning_fields_are_extracted_separately_and_never_replayed(self):
        for field in ("reasoning_content", "reasoning", "thought"):
            with self.subTest(field=field):
                stream = FakeStream(
                    [
                        chunk(delta=delta(content="answer", **{field: "think-" + field})),
                        chunk(delta=delta(), finish_reason="stop"),
                    ]
                )
                response, _, events = self._request(FakeClient([raw_response(stream)]))
                message = response.choices[0].message
                self.assertEqual(message.content, "answer")
                self.assertFalse(hasattr(message, field))
                deltas = [e for e in events if e.type == "thinking_delta"]
                dones = [e for e in events if e.type == "thinking_done"]
                self.assertEqual([e.text for e in deltas], ["think-" + field])
                self.assertEqual([e.text for e in dones], ["think-" + field])
                stored = agent._message_dict(message)
                self.assertNotIn(field, stored)
                self.assertEqual(
                    [e.text for e in events if e.type == "text_delta"], ["answer"]
                )

    def test_nonstream_reasoning_is_not_replayed_into_history(self):
        sdk_message = ChatCompletionMessage.model_validate(
            {
                "role": "assistant",
                "content": "final",
                "reasoning_content": "secret reasoning",
                "reasoning": "more secret",
                "thought": "thought secret",
            }
        )
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=sdk_message, finish_reason="stop")],
            usage=None,
        )
        client = FakeClient([raw_response(response)])
        events = []
        with self._patch(LLM_STREAM=False):
            result = provider_calls._request_completion(
                client,
                "test",
                "test-model",
                "system",
                [{"role": "user", "content": "hi"}],
                [],
                budget(),
                on_event=events.append,
            )
        self.assertEqual(result.choices[0].message.content, "final")
        self.assertTrue(any(e.type == "thinking_delta" and e.text == "secret reasoning" for e in events))
        self.assertTrue(any(e.type == "thinking_done" for e in events))
        stored = agent._message_dict(sdk_message)
        self.assertNotIn("reasoning_content", stored)
        self.assertNotIn("reasoning", stored)
        self.assertNotIn("thought", stored)

    def test_reasoning_stays_out_of_replayed_tool_history(self):
        signature = {"google": {"thought_signature": "sig"}}
        first_stream = FakeStream(
            [
                chunk(
                    delta=delta(
                        reasoning_content="SECRET_THINKING",
                        tool_calls=[
                            tool_delta(
                                index=0,
                                call_id="call_1",
                                name="read_file",
                                arguments='{"path": "a.py"}',
                                extra_content=signature,
                            )
                        ],
                    )
                ),
                chunk(delta=delta(), finish_reason="tool_calls"),
            ]
        )
        second_stream = FakeStream(
            [
                chunk(delta=delta(content="done")),
                chunk(delta=delta(), finish_reason="stop"),
            ]
        )
        client = FakeClient([raw_response(first_stream), raw_response(second_stream)])
        executed = []

        def dispatch(name, arguments):
            if name == "clear_session":
                return "ok"
            executed.append((name, arguments))
            return "result"

        messages = []
        with self._patch(), mock.patch.object(
            agent, "get_llm_client", return_value=(client, "test-model")
        ), mock.patch.object(
            agent, "get_tooling", return_value=([], dispatch)
        ), mock.patch.object(
            agent, "build_system_prompt", return_value="system"
        ), mock.patch.object(
            agent.models, "request_budget", return_value=budget()
        ):
            result = agent.run_agent("inspect", messages, provider="test")
        self.assertEqual(result, "done")
        self.assertEqual(executed, [("read_file", {"path": "a.py"})])
        self.assertEqual(len(client.requests), 2)
        replay_text = json.dumps(client.requests[1]["messages"])
        self.assertNotIn("SECRET_THINKING", replay_text)
        self.assertNotIn("reasoning_content", replay_text)
        assistant = [m for m in messages if m.get("role") == "assistant" and m.get("tool_calls")][0]
        self.assertEqual(assistant["tool_calls"][0]["extra_content"], signature)

    def test_nested_extra_content_thought_is_streamed_but_not_replayed(self):
        signature = {"google": {"thought_signature": "sig"}}
        nested = {
            "google": {"thought": "nested provider thought", "thought_signature": "sig"}
        }
        stream = FakeStream(
            [
                chunk(
                    delta=delta(
                        tool_calls=[
                            tool_delta(
                                index=0,
                                call_id="call_1",
                                name="read_file",
                                arguments='{"path": "a.py"}',
                                extra_content=nested,
                            )
                        ]
                    )
                ),
                chunk(delta=delta(), finish_reason="tool_calls"),
            ]
        )
        response, _, events = self._request(FakeClient([raw_response(stream)]))
        self.assertEqual(
            [e.text for e in events if e.type == "thinking_delta"],
            ["nested provider thought"],
        )
        self.assertTrue(
            any(e.type == "thinking_done" and e.text == "nested provider thought" for e in events)
        )
        call = response.choices[0].message.tool_calls[0]
        self.assertEqual(call.extra_content, signature)
        stored = agent._message_dict(response.choices[0].message)
        self.assertEqual(stored["tool_calls"][0]["extra_content"], signature)
        self.assertNotIn("nested provider thought", json.dumps(stored))

    def test_show_thinking_zero_suppresses_thinking_events(self):
        stream = FakeStream(
            [
                chunk(delta=delta(reasoning_content="hidden", content="shown")),
                chunk(delta=delta(), finish_reason="stop"),
            ]
        )
        _, _, events = self._request(
            FakeClient([raw_response(stream)]), SHOW_THINKING=False
        )
        self.assertFalse(any(e.type in ("thinking_delta", "thinking_done") for e in events))
        self.assertEqual([e.text for e in events if e.type == "text_delta"], ["shown"])

    def test_stream_options_400_retries_once_without_stream_options(self):
        stream = FakeStream(
            [
                chunk(delta=delta(content="ok")),
                chunk(delta=delta(), finish_reason="stop"),
            ]
        )
        client = FakeClient(
            [
                FakeHTTPError(400, "unknown parameter: stream_options"),
                raw_response(stream),
            ]
        )
        response, client, events = self._request(client)
        self.assertEqual(response.choices[0].message.content, "ok")
        self.assertEqual(client.calls, 2)
        self.assertIn("stream_options", client.requests[0])
        self.assertNotIn("stream_options", client.requests[1])
        self.assertTrue(client.requests[1]["stream"])
        self.assertTrue(any(e.type == "status" and "stream_options" in e.message for e in events))

    def test_stream_options_fallback_is_one_shot(self):
        client = FakeClient(
            [
                FakeHTTPError(400, "stream_options not supported"),
                FakeHTTPError(400, "stream_options not supported"),
            ]
        )
        with self.assertRaises(FakeHTTPError):
            self._request(client)
        self.assertEqual(client.calls, 2)

    def test_thinking_request_auto_400_retries_once_without_opt_in(self):
        stream = FakeStream(
            [
                chunk(delta=delta(content="ok")),
                chunk(delta=delta(), finish_reason="stop"),
            ]
        )
        client = FakeClient(
            [
                FakeHTTPError(400, "Unknown name 'google' at 'extra_body'"),
                raw_response(stream),
            ]
        )
        response, client, events = self._request(
            client, provider="gemini", THINKING_REQUEST="auto"
        )
        self.assertEqual(response.choices[0].message.content, "ok")
        self.assertEqual(client.calls, 2)
        self.assertEqual(
            client.requests[0]["extra_body"],
            {
                "extra_body": {
                    "google": {"thinking_config": {"include_thoughts": True}}
                }
            },
        )
        self.assertNotIn("extra_body", client.requests[1])
        self.assertTrue(any(
            e.type == "status" and "HTTP 400" in e.message and "retrying without it" in e.message
            for e in events
        ))

    def test_thinking_400_sdk_body_falls_back_for_streaming_and_nonstreaming(self):
        class BadRequestError(Exception):
            status_code = 400
            body = {"error": {"message": "Invalid field: thinking_config"}}
            response = SimpleNamespace(headers={})

            def __str__(self):
                return "Error code: 400"

        for streaming in (True, False):
            with self.subTest(streaming=streaming):
                if streaming:
                    success = raw_response(FakeStream([
                        chunk(delta=delta(content="ok")),
                        chunk(delta=delta(), finish_reason="stop"),
                    ]))
                else:
                    response = SimpleNamespace(
                        choices=[SimpleNamespace(
                            message=SimpleNamespace(role="assistant", content="ok"),
                            finish_reason="stop",
                        )],
                        usage=None,
                    )
                    success = raw_response(response)
                client = FakeClient([BadRequestError(), success])
                result, _, events = self._request(
                    client, provider="gemini", THINKING_REQUEST="on",
                    LLM_STREAM=streaming,
                )
                self.assertEqual(result.choices[0].message.content, "ok")
                self.assertEqual(client.calls, 2)
                self.assertIn("extra_body", client.requests[0])
                self.assertNotIn("extra_body", client.requests[1])
                self.assertTrue(any(
                    event.type == "status" and "thinking_config" in event.message
                    for event in events
                ))

    def test_thinking_request_auto_only_opts_in_known_providers(self):
        stream = FakeStream(
            [chunk(delta=delta(content="ok")), chunk(delta=delta(), finish_reason="stop")]
        )
        client = FakeClient([raw_response(stream)])
        with self._patch(THINKING_REQUEST="auto"):
            provider_calls._request_completion(
                client,
                "unknown-provider",
                "test-model",
                "system",
                [{"role": "user", "content": "hi"}],
                [],
                budget(),
            )
        self.assertNotIn("extra_body", client.requests[0])

    def test_thinking_request_off_sends_no_vendor_fields(self):
        stream = FakeStream(
            [chunk(delta=delta(content="ok")), chunk(delta=delta(), finish_reason="stop")]
        )
        client = FakeClient([raw_response(stream)])
        self._request(client, provider="gemini", THINKING_REQUEST="off")
        self.assertNotIn("extra_body", client.requests[0])

    def test_streamed_length_finish_on_prose_is_marked_truncated(self):
        stream = FakeStream(
            [
                chunk(delta=delta(content="partial answer")),
                chunk(delta=delta(), finish_reason="length"),
            ]
        )
        client = FakeClient([raw_response(stream)])
        with self._patch(), mock.patch.object(
            agent, "get_llm_client", return_value=(client, "test-model")
        ), mock.patch.object(
            agent, "get_tooling", return_value=([], lambda name, args: "ok")
        ), mock.patch.object(
            agent, "build_system_prompt", return_value="system"
        ), mock.patch.object(
            agent.models, "request_budget", return_value=budget()
        ):
            result = agent.run_agent("write", [], provider="test")
        self.assertTrue(result.startswith("partial answer"))
        self.assertIn("truncated", result)

    def test_streamed_length_finish_on_tool_call_is_not_executed(self):
        stream = FakeStream(
            [
                chunk(
                    delta=delta(
                        tool_calls=[
                            tool_delta(
                                index=0,
                                call_id="call_1",
                                name="write_file",
                                arguments='{"path": "a.py", "content": "half',
                            )
                        ]
                    )
                ),
                chunk(delta=delta(), finish_reason="length"),
            ]
        )
        client = FakeClient([raw_response(stream)])
        executed = []

        def dispatch(name, arguments):
            if name != "clear_session":
                executed.append(name)
            return "ok"

        with self._patch(), mock.patch.object(
            agent, "get_llm_client", return_value=(client, "test-model")
        ), mock.patch.object(
            agent, "get_tooling", return_value=([], dispatch)
        ), mock.patch.object(
            agent, "build_system_prompt", return_value="system"
        ), mock.patch.object(
            agent.models, "request_budget", return_value=budget()
        ), self.assertRaises(agent.AgentError) as ctx:
            agent.run_agent("write", [], provider="test")
        self.assertIn("output limit", str(ctx.exception))
        self.assertEqual(executed, [])

    def test_non_streaming_path_when_llm_stream_is_zero(self):
        response = nonstream_response(
            "plain",
            message_extra={"reasoning_content": "think"},
        )
        client = FakeClient([raw_response(response)])
        events = []
        with self._patch(LLM_STREAM=False):
            result = provider_calls._request_completion(
                client,
                "test",
                "test-model",
                "system",
                [{"role": "user", "content": "hi"}],
                [],
                budget(),
                on_event=events.append,
            )
        self.assertEqual(result.choices[0].message.content, "plain")
        self.assertEqual(client.calls, 1)
        self.assertNotIn("stream", client.requests[0])
        self.assertNotIn("stream_options", client.requests[0])
        self.assertTrue(any(e.type == "thinking_done" for e in events))
        self.assertFalse(any(e.type == "text_delta" for e in events))


if __name__ == "__main__":
    unittest.main()
