"""Model context budgets, catalog metadata and explicit environment overrides."""

import os
import unittest
from types import SimpleNamespace
from unittest import mock

from src import config, model_catalog, models

_BUDGET_PREFIXES = ("MAX_INPUT_TOKENS", "NVIDIA_", "GROQ_", "GEMINI_", "OLLAMA_", "MODEL_", "CUSTOM_", "OPENAI_")


class BudgetTestCase(unittest.TestCase):
    def setUp(self):
        self._saved = {
            key: value
            for key, value in os.environ.items()
            if key.startswith(_BUDGET_PREFIXES)
        }
        for key in list(os.environ):
            if key.startswith(_BUDGET_PREFIXES):
                del os.environ[key]

        self._patches = [
            mock.patch.object(config, "MAX_OUTPUT_TOKENS", None),
            mock.patch.object(
                model_catalog,
                "model_metadata",
                return_value=SimpleNamespace(context=131_072, output=65_536),
            ),
        ]
        for patcher in self._patches:
            patcher.start()

    def tearDown(self):
        for patcher in reversed(self._patches):
            patcher.stop()
        for key in list(os.environ):
            if key.startswith(_BUDGET_PREFIXES):
                del os.environ[key]
        os.environ.update(self._saved)

    def test_catalog_context_informs_budget_without_generation_cap(self):
        budget = models.request_budget("catalog-model", "nvidia")
        self.assertEqual(budget.context_window, 131_072)
        self.assertEqual(budget.max_input_tokens, 131_072)
        self.assertIsNone(budget.max_output_tokens)
        self.assertEqual(budget.source, "catalog")

    def test_unknown_provider_has_no_guessed_context_or_rate_limits(self):
        with mock.patch.object(model_catalog, "model_metadata", return_value=None):
            budget = models.request_budget("some/model", "nvidia")
        self.assertIsNone(budget.context_window)
        self.assertIsNone(budget.max_input_tokens)
        self.assertIsNone(budget.max_output_tokens)
        self.assertEqual(budget.source, "default")

    def test_provider_environment_overrides(self):
        os.environ["NVIDIA_CONTEXT_WINDOW"] = "999"
        os.environ["NVIDIA_MAX_OUTPUT_TOKENS"] = "4096"
        budget = models.request_budget("minimaxai/minimax-m3.1-flash", "nvidia")
        self.assertEqual(budget.context_window, 999)
        self.assertEqual(budget.max_output_tokens, 4096)
        self.assertEqual(budget.max_input_tokens, 999)
        self.assertEqual(budget.source, "environment")

    def test_model_specific_override_beats_provider_and_global(self):
        with mock.patch.object(config, "MAX_OUTPUT_TOKENS", 500):
            os.environ["NVIDIA_MAX_OUTPUT_TOKENS"] = "2048"
            os.environ["MODEL_MINIMAXAI_MINIMAX_M3_1_FLASH_MAX_OUTPUT_TOKENS"] = "8192"
            budget = models.request_budget("minimaxai/minimax-m3.1-flash", "nvidia")
        self.assertEqual(budget.max_output_tokens, 8192)
        self.assertEqual(budget.source, "environment")

    def test_global_output_override_wins_over_catalog_output(self):
        with mock.patch.object(config, "MAX_OUTPUT_TOKENS", 3000):
            budget = models.request_budget("catalog-model", "nvidia")
        self.assertEqual(budget.max_output_tokens, 3000)
        self.assertEqual(budget.source, "environment")

    def test_local_unknown_window_has_no_cap(self):
        with mock.patch.object(model_catalog, "model_metadata", return_value=None):
            budget = models.request_budget("custom", "ollama")
        self.assertIsNone(budget.context_window)
        self.assertIsNone(budget.max_input_tokens)
        self.assertIsNone(budget.max_output_tokens)
        self.assertEqual(budget.source, "local")


if __name__ == "__main__":
    unittest.main()
