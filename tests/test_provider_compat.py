"""Gemini provider preset and assistant tool-call signature preservation."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from openai.types.chat.chat_completion_message import ChatCompletionMessage

from src import agent, budget, config, providers, session


class GeminiProviderTestCase(unittest.TestCase):
    def setUp(self):
        prefixes = ("GEMINI_", "AI_", "LLM_", "OPENAI_")
        saved = {
            key: value
            for key, value in os.environ.items()
            if key.startswith(prefixes)
        }
        for key in list(os.environ):
            if key.startswith(prefixes):
                del os.environ[key]

        def restore():
            for key in list(os.environ):
                if key.startswith(prefixes):
                    del os.environ[key]
            os.environ.update(saved)

        self.addCleanup(restore)
        self.provider = mock.patch.object(config, "LLM_PROVIDER", "gemini")
        self.provider.start()
        self.addCleanup(self.provider.stop)

    def test_preset_resolves_endpoint_key_and_default_model(self):
        os.environ["GEMINI_API_KEY"] = "gem-key"
        endpoint = providers.resolve("gemini")
        self.assertEqual(endpoint.name, "gemini")
        self.assertEqual(endpoint.label, "Google Gemini")
        self.assertEqual(
            endpoint.base_url.rstrip("/"),
            "https://generativelanguage.googleapis.com/v1beta/openai",
        )
        self.assertEqual(endpoint.api_key, "gem-key")
        self.assertEqual(endpoint.api_key_source, "GEMINI_API_KEY")
        self.assertEqual(endpoint.default_model, "gemini-3.8-flash")
        self.assertFalse(endpoint.local)
        self.assertEqual(providers.normalize("google"), "gemini")

    def test_generic_key_and_provider_model_override_fallbacks(self):
        os.environ["AI_API_KEY"] = "generic-key"
        os.environ["GEMINI_MODEL"] = "gemini-helium"
        endpoint = providers.resolve("gemini")
        self.assertEqual(endpoint.api_key, "generic-key")
        self.assertEqual(endpoint.api_key_source, "AI_API_KEY")
        self.assertEqual(endpoint.default_model, "gemini-helium")


class ToolCallExtraContentTestCase(unittest.TestCase):
    signature = {"google": {"thought_signature": "signed-token=="}}

    def _call(self, call_id, extra=True):
        values = {
            "id": call_id,
            "function": SimpleNamespace(name="echo", arguments="{}"),
        }
        if extra:
            values["extra_content"] = self.signature
        return SimpleNamespace(**values)

    def test_duck_typed_message_preserves_signature_and_omits_absent_field(self):
        message = SimpleNamespace(
            role="assistant", content=None, tool_calls=[self._call("call_1")]
        )
        stored = agent._message_dict(message)
        self.assertEqual(
            stored["tool_calls"][0]["extra_content"], self.signature
        )
        plain = SimpleNamespace(
            role="assistant", content=None, tool_calls=[self._call("call_2", extra=False)]
        )
        self.assertNotIn("extra_content", agent._message_dict(plain)["tool_calls"][0])

    def test_sdk_message_dump_preserves_signature(self):
        sdk_message = ChatCompletionMessage.model_validate(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_sdk",
                        "type": "function",
                        "function": {"name": "echo", "arguments": "{}"},
                        "extra_content": self.signature,
                    }
                ],
            }
        )
        stored = agent._message_dict(sdk_message)
        self.assertEqual(
            stored["tool_calls"][0]["extra_content"], self.signature
        )

    def test_signature_survives_payload_session_and_compaction(self):
        stored = agent._message_dict(
            SimpleNamespace(
                role="assistant", content=None, tool_calls=[self._call("call_1")]
            )
        )
        plain = agent._message_dict(
            SimpleNamespace(
                role="assistant", content=None,
                tool_calls=[self._call("call_2", extra=False)],
            )
        )
        messages = [
            {"role": "user", "content": "first"},
            stored,
            {"role": "tool", "tool_call_id": "call_1", "content": "one" * 1000},
            {"role": "user", "content": "second"},
            plain,
            {"role": "tool", "tool_call_id": "call_2", "content": "two"},
        ]

        messages.append({"role": "assistant", "content": "Done"})
        payload, _, fits = budget.build_payload("system", messages, [], 100_000)
        self.assertTrue(fits)
        self.assertEqual(
            payload[2]["tool_calls"][0]["extra_content"], self.signature
        )

        compacted = budget.compact_history("system", messages, [], 1000, target_tokens=1).messages
        self.assertEqual(
            compacted[1]["tool_calls"][0]["extra_content"], self.signature
        )
        self.assertNotIn("extra_content", compacted[4]["tool_calls"][0])

        with tempfile.TemporaryDirectory() as temporary:
            session_file = Path(temporary) / "session.json"
            with mock.patch.object(config, "SESSION_FILE", session_file), \
                 mock.patch.object(session, "_enabled", True):
                session.save_session(messages)
                loaded = session.load_session()
        self.assertEqual(
            loaded[1]["tool_calls"][0]["extra_content"], self.signature
        )
        self.assertNotIn("extra_content", loaded[4]["tool_calls"][0])


if __name__ == "__main__":
    unittest.main()
