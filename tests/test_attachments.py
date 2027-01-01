"""Multimodal image attachments: validation, payloads, tokens, sessions and protocol."""

from __future__ import annotations

import base64
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from src import agent, attachments, config, session, stdio_server, tokenization
from src.events import Status

PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
JPEG_BYTES = b"\xff\xd8\xff\xe0" + b"\x00" * 32
GIF_BYTES = b"GIF89a" + b"\x00" * 32
WEBP_BYTES = b"RIFF" + (20).to_bytes(4, "little") + b"WEBP" + b"\x00" * 32


def raw_response(response, headers=None):
    return SimpleNamespace(parse=lambda: response, headers=headers or {})


class FakeClient:
    def __init__(self, response):
        self.response = response
        self.requests = []

        def create(**kwargs):
            self.requests.append(kwargs)
            return raw_response(self.response)

        self.chat = SimpleNamespace(
            completions=SimpleNamespace(
                with_raw_response=SimpleNamespace(create=create)
            )
        )


class AttachmentsTestCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tmp = Path(temporary.name)
        self.saved = {
            key: getattr(session.config, key)
            for key in ("SESSION_FILE", "WORKSPACE_DIR")
        }
        self.addCleanup(self._restore_session)

    def _restore_session(self):
        for key, value in self.saved.items():
            setattr(session.config, key, value)
        session.set_session_enabled(True)
        session.fresh()

    def _file(self, name: str, data: bytes) -> Path:
        path = self.tmp / name
        path.write_bytes(data)
        return path

    def test_magic_byte_detection_rejects_fake_extensions_and_detects_real_types(self):
        fake = self._file("not-really.png", b"plain text pretending to be a png")
        with self.assertRaisesRegex(ValueError, "not a supported PNG"):
            attachments.load_attachment(fake)
        for name, data, expected in (
            ("a.png", PNG_BYTES, "image/png"),
            ("a.jpg", JPEG_BYTES, "image/jpeg"),
            ("a.gif", GIF_BYTES, "image/gif"),
            ("a.webp", WEBP_BYTES, "image/webp"),
        ):
            path = self._file(name, data)
            record = attachments.load_attachment({"path": str(path), "mime_type": "text/plain"})
            self.assertEqual(record.mime_type, expected)
            self.assertEqual(record.size, len(data))

    def test_size_and_count_caps_are_enforced(self):
        path = self._file("ok.png", PNG_BYTES)
        with mock.patch.object(attachments, "MAX_IMAGE_BYTES", 8):
            with self.assertRaisesRegex(ValueError, "maximum is 8 bytes"):
                attachments.load_attachment(path)
        with self.assertRaisesRegex(ValueError, "maximum is 4 images"):
            attachments.validate_attachments(
                [{"path": str(path)} for _ in range(attachments.MAX_ATTACHMENTS + 1)]
            )
        self.assertEqual(
            len(attachments.validate_attachments([{"path": str(path)}])), 1
        )

    def test_multimodal_content_construction_and_plain_string_fallback(self):
        path = self._file("shot.png", PNG_BYTES)
        records = attachments.validate_attachments([{"path": str(path), "name": "shot.png"}])
        self.assertEqual(attachments.build_user_content("plain", []), "plain")
        self.assertEqual(attachments.build_user_content("plain", None), "plain")
        content = attachments.build_user_content(
            "describe", records, provider="ollama", model_id="text-only"
        )
        self.assertIsInstance(content, list)
        self.assertEqual(content[0], {"type": "text", "text": "describe"})
        self.assertEqual(content[1]["type"], "image_url")
        self.assertTrue(content[1]["image_url"]["url"].startswith("data:image/png;base64,"))
        self.assertEqual(
            base64.b64decode(content[1]["image_url"]["url"].split(",", 1)[1]), PNG_BYTES
        )

        metadata = SimpleNamespace(
            attachment=False,
            modalities_input=("text",),
        )
        events = []
        with mock.patch.object(attachments.model_catalog, "model_metadata", return_value=metadata):
            attachments.build_user_content(
                "describe",
                records,
                provider="openai",
                model_id="text-only",
                on_event=events.append,
                turn_id="t1",
            )
        self.assertTrue(
            any(e.type == "status" and "text-only" in e.message for e in events)
        )

    def test_token_estimator_handles_multimodal_lists_without_counting_base64(self):
        huge = b"\x89PNG\r\n\x1a\n" + b"x" * 200_000
        path = self._file("huge.png", huge)
        record = attachments.load_attachment(path)
        content = attachments.build_user_content(
            "describe this image",
            [record],
            provider="ollama",
            model_id="unknown-model",
        )
        payload = [{"role": "system", "content": "system"}, {"role": "user", "content": content}]
        estimate = tokenization.estimate_value(payload, "unknown-model", "ollama")
        self.assertFalse(estimate.exact)
        self.assertIn("image tokens estimated", estimate.note)
        self.assertGreaterEqual(estimate.tokens, tokenization.IMAGE_TOKEN_ESTIMATE)
        self.assertLess(estimate.tokens, tokenization.IMAGE_TOKEN_ESTIMATE + 200)
        self.assertLess(
            tokenization.request_characters(payload),
            len(content[1]["image_url"]["url"]),
        )
        smaller = tokenization.estimate_tokens(
            [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}],
            "unknown-model",
            "ollama",
        )
        self.assertGreaterEqual(smaller, tokenization.IMAGE_TOKEN_ESTIMATE)

    def test_session_save_replaces_inline_image_blobs_with_placeholders(self):
        state = self.tmp / "state"
        session.config.SESSION_FILE = state / "session.json"
        session.config.WORKSPACE_DIR = self.tmp
        session.set_session_enabled(True)
        session.fresh()
        path = self._file("ui.png", PNG_BYTES)
        record = attachments.load_attachment(path)
        content = attachments.build_user_content(
            "look at this", [record], provider="ollama", model_id="unknown"
        )
        messages = [
            {"role": "user", "content": content},
            {"role": "assistant", "content": "looked"},
        ]
        session.save_session(messages)
        saved_files = list((state / "sessions").glob("*.json"))
        self.assertEqual(len(saved_files), 1)
        text = saved_files[0].read_text(encoding="utf-8")
        self.assertNotIn("base64,", text)
        self.assertIn("[attached image: ui.png (image/png,", text)
        self.assertEqual(text.count("bytes)]"), 1)
        # The active in-memory message still contains the image data URL.
        self.assertTrue(
            content[1]["image_url"]["url"].startswith("data:image/png;base64,")
        )
        self.assertIn("data:image/png;base64,", messages[0]["content"][1]["image_url"]["url"])

    def test_cancelled_turn_rolls_back_multimodal_user_message_cleanly(self):
        path = self._file("cancel.png", PNG_BYTES)
        record = attachments.load_attachment(path)
        messages = [
            {"role": "user", "content": "earlier"},
            {"role": "assistant", "content": "earlier reply"},
        ]
        before = json.loads(json.dumps(messages))
        with mock.patch.object(
            agent, "get_llm_client", return_value=(object(), "test-model")
        ), mock.patch.object(
            agent, "get_tooling", return_value=([], lambda name, args: "ok")
        ), mock.patch.object(
            agent, "build_system_prompt", return_value="system"
        ), mock.patch.object(
            agent.models, "request_budget",
            return_value=SimpleNamespace(
                max_input_tokens=100_000,
                max_output_tokens=1_000,
                context_window=200_000,
            ),
        ), mock.patch.object(
            agent, "_request_completion", side_effect=agent.TurnCancelled("cancelled")
        ):
            with self.assertRaises(agent.TurnCancelled):
                agent.run_agent(
                    "cancel me",
                    messages,
                    provider="ollama",
                    attachments=[record],
                )
        self.assertEqual(messages, before)
        self.assertFalse(any(isinstance(m.get("content"), list) for m in messages))

    def test_stdio_submit_with_attachments_runs_through_agent_against_mocked_provider(self):
        path = self._file("drop.png", PNG_BYTES)
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        role="assistant", content="image received", tool_calls=None
                    ),
                    finish_reason="stop",
                )
            ],
            usage=None,
        )
        client = FakeClient(response)
        compaction = SimpleNamespace(
            changed=False,
            eligible=False,
            after_tokens=0,
            before_tokens=0,
            threshold_tokens=0,
        )
        budget = SimpleNamespace(
            max_input_tokens=100_000,
            max_output_tokens=1_000,
            context_window=200_000,
        )
        output = io.StringIO()

        class DelayedShutdown:
            def __init__(self):
                self.lines = iter(
                    [
                        json.dumps(
                            {
                                "type": "submit",
                                "text": "what is this?",
                                "attachments": [
                                    {
                                        "path": str(path),
                                        "mime_type": "image/png",
                                        "name": "drop.png",
                                    }
                                ],
                            }
                        )
                        + "\n",
                        json.dumps({"type": "shutdown"}) + "\n",
                    ]
                )

            def readline(self):
                try:
                    line = next(self.lines)
                except StopIteration:
                    return ""
                if '"shutdown"' in line:
                    import time

                    time.sleep(0.3)
                return line

        messages = []
        with mock.patch("sys.stderr", io.StringIO()), mock.patch(
            "src.stdio_server.providers.resolve"
        ) as resolve, mock.patch(
            "src.stdio_server.models.active", return_value="test-model"
        ), mock.patch(
            "src.stdio_server.models.request_budget"
        ) as server_budget, mock.patch(
            "src.stdio_server.sandbox.is_restricted", return_value=False
        ), mock.patch.object(
            config, "LLM_STREAM", False
        ), mock.patch.object(
            agent, "get_llm_client", return_value=(client, "test-model")
        ), mock.patch.object(
            agent, "get_tooling", return_value=([], lambda name, args: "ok")
        ), mock.patch.object(
            agent, "build_system_prompt", return_value="system"
        ), mock.patch.object(
            agent, "maybe_auto_compact", return_value=compaction
        ), mock.patch.object(
            agent, "compact_history"
        ), mock.patch.object(
            agent.models, "request_budget", return_value=budget
        ), mock.patch.object(
            agent, "_prepare_payload",
            side_effect=lambda system_prompt, msgs, *a, **k: (
                [{"role": "system", "content": system_prompt}, *msgs],
                50,
                True,
                True,
            ),
        ), mock.patch.object(
            agent.usage, "record"
        ), mock.patch.object(
            agent.tokenization, "record_calibration"
        ):
            resolve.return_value.api_key_source = "TEST_API_KEY"
            resolve.return_value.local = False
            server_budget.return_value.context_window = 8192
            server_budget.return_value.max_output_tokens = 1024
            stdio_server.run(
                messages=messages,
                provider="openai",
                input_stream=DelayedShutdown(),
                output_stream=output,
                run_agent_fn=agent.run_agent,
                save_session_fn=lambda items: None,
            )
        events = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertTrue(any(e["type"] == "turn_completed" for e in events))
        sent = client.requests[0]["messages"]
        user_messages = [m for m in sent if m.get("role") == "user"]
        self.assertEqual(len(user_messages), 1)
        parts = user_messages[0]["content"]
        self.assertEqual(parts[0], {"type": "text", "text": "what is this?"})
        self.assertEqual(parts[1]["type"], "image_url")
        self.assertTrue(parts[1]["image_url"]["url"].startswith("data:image/png;base64,"))
        self.assertEqual(messages[0]["content"][1]["type"], "image_url")
        self.assertEqual(messages[-1], {"role": "assistant", "content": "image received"})


if __name__ == "__main__":
    unittest.main()
