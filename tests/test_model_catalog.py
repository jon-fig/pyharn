"""Cached models.dev catalog lookup, fallbacks, overrides and /models output."""

import contextlib
import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from src import config, main as main_module, model_catalog, models

FIXTURE_PATH = Path(__file__).with_name("fixtures") / "models_dev.json"
FIXTURE = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


class CatalogTestCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.cache = Path(temporary.name) / "models-dev-cache.json"
        self.now = time.time()
        self.patches = [
            mock.patch.object(config, "MODELS_DEV_CACHE_FILE", self.cache),
            mock.patch.object(config, "MODELS_DEV_URL", "https://example.test/api.json"),
            mock.patch.object(config, "MODELS_DEV_TIMEOUT", 1.0),
            mock.patch.object(config, "MAX_OUTPUT_TOKENS", None),
        ]
        for patcher in self.patches:
            patcher.start()
            self.addCleanup(patcher.stop)
        model_catalog.clear_cache()
        self.addCleanup(model_catalog.clear_cache)

    def _write_cache(self, data, age_seconds=0):
        self.cache.write_text(json.dumps(data), encoding="utf-8")
        stamp = self.now - age_seconds
        os.utime(self.cache, (stamp, stamp))

    def test_fresh_cache_loads_without_fetching(self):
        self._write_cache(FIXTURE, age_seconds=3600)
        with mock.patch.object(model_catalog, "_fetch_catalog") as fetch:
            catalog = model_catalog.load_catalog(now=self.now)
        self.assertEqual(catalog.status, "fresh")
        self.assertEqual(catalog.provider_count, len(FIXTURE))
        self.assertAlmostEqual(catalog.age_seconds, 3600, delta=1)
        fetch.assert_not_called()

    def test_missing_and_stale_cache_fetch_write_and_parse(self):
        with mock.patch.object(
            model_catalog, "_fetch_catalog", return_value=FIXTURE
        ) as fetch:
            catalog = model_catalog.load_catalog(now=self.now)
        self.assertEqual(catalog.status, "fresh")
        fetch.assert_called_once()
        self.assertTrue(self.cache.is_file())
        self.assertEqual(json.loads(self.cache.read_text(encoding="utf-8")), FIXTURE)
        self.assertEqual(list(self.cache.parent.glob("*.tmp")), [])

        self._write_cache({"old": {}}, age_seconds=25 * 3600)
        model_catalog.clear_cache()
        with mock.patch.object(
            model_catalog, "_fetch_catalog", return_value=FIXTURE
        ) as fetch:
            stale = model_catalog.load_catalog(now=self.now)
        self.assertEqual(stale.status, "fresh")
        fetch.assert_called_once()

        metadata = model_catalog.model_metadata(
            "gemini-test", "gemini", catalog=catalog
        )
        self.assertIsNotNone(metadata)
        self.assertEqual(metadata.context, 1_048_576)
        self.assertEqual(metadata.input_limit, 900_000)
        self.assertEqual(metadata.output, 65_536)
        self.assertTrue(metadata.reasoning)
        self.assertTrue(metadata.tool_call)
        self.assertTrue(metadata.attachment)
        self.assertTrue(metadata.structured_output)
        self.assertEqual(metadata.modalities_input, ("text", "image", "pdf"))
        self.assertEqual(metadata.modalities_output, ("text",))
        self.assertEqual(metadata.cost_input, 1.25)
        self.assertEqual(metadata.cost_output, 10.0)
        self.assertEqual(metadata.cost_cache_read, 0.125)
        self.assertEqual(metadata.cost_cache_write, 0.5)

        malformed = model_catalog.metadata_from_catalog(
            catalog, "malformed", "google"
        )
        self.assertIsNotNone(malformed)
        self.assertIsNone(malformed.name)
        self.assertIsNone(malformed.context)
        self.assertIsNone(malformed.reasoning)

    def test_offline_failure_uses_stale_cache_or_unknown_without_crashing(self):
        self._write_cache(FIXTURE, age_seconds=25 * 3600)
        with mock.patch.object(
            model_catalog, "_fetch_catalog", side_effect=OSError("offline")
        ):
            stale = model_catalog.load_catalog(now=self.now)
        self.assertEqual(stale.status, "stale")
        self.assertEqual(stale.provider_count, len(FIXTURE))
        self.assertIsNone(stale.warning)
        self.assertEqual(
            model_catalog.model_metadata("gemini-test", "google", catalog=stale).context,
            1_048_576,
        )

        with mock.patch.object(
            model_catalog, "_fetch_catalog", side_effect=OSError("offline")
        ):
            forced = model_catalog.refresh_catalog(now=self.now)
        self.assertEqual(forced.status, "stale")
        self.assertIn("refresh failed", forced.warning)
        self.assertIn("stale cache", forced.warning)

        self.cache.unlink()
        model_catalog.clear_cache()
        with mock.patch.object(
            model_catalog, "_fetch_catalog", side_effect=OSError("offline")
        ) as fetch:
            missing = model_catalog.load_catalog(now=self.now)
            again = model_catalog.load_catalog(now=self.now + 5)
            metadata = model_catalog.model_metadata("gemini-test", "gemini")
        self.assertEqual(missing.status, "missing")
        self.assertEqual(missing.data, {})
        self.assertEqual(again.data, {})
        self.assertIsNone(metadata)
        self.assertIn("unavailable", missing.warning)
        self.assertEqual(fetch.call_count, 1)

    def test_provider_aliases_and_unknown_models(self):
        self._write_cache(FIXTURE)
        self.assertEqual(model_catalog.provider_key("gemini"), "google")
        self.assertEqual(model_catalog.provider_key("google"), "google")
        self.assertEqual(model_catalog.provider_key("groq"), "groq")
        self.assertEqual(model_catalog.provider_key("openai"), "openai")
        self.assertEqual(model_catalog.provider_key("nvidia"), "nvidia")
        self.assertEqual(model_catalog.provider_key("openrouter"), "openrouter")
        self.assertEqual(model_catalog.provider_key("together"), "togetherai")
        self.assertEqual(model_catalog.provider_key("fireworks"), "fireworks-ai")
        self.assertEqual(model_catalog.provider_key("deepseek"), "deepseek")
        self.assertEqual(model_catalog.provider_key("mistral"), "mistral")
        self.assertEqual(model_catalog.provider_key("cerebras"), "cerebras")
        self.assertEqual(model_catalog.provider_key("perplexity"), "perplexity")
        self.assertIsNone(model_catalog.provider_key("ollama"))
        self.assertIsNone(model_catalog.provider_key("custom"))
        self.assertIsNotNone(model_catalog.model_metadata("gemini-test", "google"))
        self.assertIsNotNone(model_catalog.model_metadata("gemini-test", "gemini"))
        self.assertIsNone(model_catalog.model_metadata("brand-new", "google"))
        self.assertIsNone(model_catalog.model_metadata("gemini-test", "ollama"))
        unknown_budget = models.request_budget("brand-new", "gemini")
        self.assertIsNone(unknown_budget.context_window)
        self.assertIsNone(unknown_budget.max_input_tokens)

    def test_explicit_env_overrides_win_over_catalog_values(self):
        self._write_cache(FIXTURE)
        with mock.patch.dict(
            os.environ,
            {
                "GEMINI_CONTEXT_WINDOW": "500000",
                "MODEL_GEMINI_TEST_MAX_OUTPUT_TOKENS": "4096",
            },
            clear=True,
        ):
            budget = models.request_budget("gemini-test", "gemini")
            self.assertEqual(budget.context_window, 500_000)
            self.assertEqual(budget.max_input_tokens, 500_000)
            self.assertEqual(budget.max_output_tokens, 4096)
            self.assertEqual(budget.source, "environment")
            self.assertEqual(models.resolved_output_limit("gemini-test", "gemini"), 4096)
        with mock.patch.dict(os.environ, {}, clear=True):
            budget = models.request_budget("gemini-test", "gemini")
            self.assertEqual(budget.context_window, 1_048_576)
            self.assertEqual(budget.source, "catalog")
            self.assertIsNone(budget.max_output_tokens)
            self.assertEqual(
                models.resolved_output_limit("gemini-test", "gemini"), 65_536
            )

    def test_models_command_output_and_refresh_failures(self):
        self._write_cache(FIXTURE, age_seconds=1800)
        with mock.patch.object(
            main_module.models, "active", return_value="gemini-test"
        ), contextlib.redirect_stdout(io.StringIO()) as output:
            main_module._handle_models("", "gemini")
        text = output.getvalue()
        self.assertIn("Active -> gemini | gemini-test", text)
        self.assertIn("context: 1,048,576", text)
        self.assertIn("output: 65,536", text)
        self.assertIn("reasoning=yes", text)
        self.assertIn("tools=yes", text)
        self.assertIn("$1.25/M input", text)
        self.assertIn("cache: fresh", text)
        self.assertIn("30.0m old", text)

        with mock.patch.object(
            model_catalog, "_fetch_catalog", return_value=FIXTURE
        ), contextlib.redirect_stdout(io.StringIO()) as output:
            main_module._handle_models("refresh", "gemini")
        self.assertIn("Refreshed models.dev cache", output.getvalue())
        self.assertIn(str(len(FIXTURE)), output.getvalue())

        self._write_cache(FIXTURE, age_seconds=25 * 3600)
        model_catalog.clear_cache()
        with mock.patch.object(
            model_catalog, "_fetch_catalog", side_effect=OSError("offline")
        ), contextlib.redirect_stdout(io.StringIO()) as output:
            main_module._handle_models("refresh", "gemini")
        text = output.getvalue()
        self.assertIn("Refresh failed", text)
        self.assertIn("stale cache", text)

        self.cache.unlink()
        model_catalog.clear_cache()
        with mock.patch.object(
            model_catalog, "_fetch_catalog", side_effect=OSError("offline")
        ), contextlib.redirect_stdout(io.StringIO()) as output:
            main_module._handle_models("refresh", "gemini")
        self.assertIn("no cache available", output.getvalue())

        model_catalog.clear_cache()
        with mock.patch.object(
            model_catalog, "_fetch_catalog", side_effect=OSError("offline")
        ), mock.patch.object(
            main_module.models, "active", return_value="gemini-test"
        ), contextlib.redirect_stdout(io.StringIO()) as output:
            main_module._handle_models("", "gemini")
        text = output.getvalue()
        self.assertIn("context: unknown", text)
        self.assertIn("output: unknown", text)
        self.assertIn("cache: missing", text)
        self.assertIn("proactive auto-compaction is disabled", text)

        with contextlib.redirect_stdout(io.StringIO()) as output:
            main_module._handle_models("unknown", "gemini")
        self.assertIn("Usage: /models", output.getvalue())


if __name__ == "__main__":
    unittest.main()
