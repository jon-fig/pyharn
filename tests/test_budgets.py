"""Provider- and model-specific request budgets."""

import os
import unittest
from unittest import mock

from src import config, models

# Prefixes whose values could leak in from the real environment or .env.
_BUDGET_PREFIXES = ("NVIDIA_", "GROQ_", "GEMINI_", "OLLAMA_", "MODEL_", "CUSTOM_", "OPENAI_")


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
            mock.patch.object(config, "MAX_OUTPUT_TOKENS", 1200),
            mock.patch.object(config, "MAX_INPUT_TOKENS", 6500),
            mock.patch.object(config, "OLLAMA_MAX_INPUT_TOKENS", 32000),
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

    def test_bundled_groq_limits(self):
        budget = models.request_budget("openai/gpt-oss-120b", "groq")
        self.assertEqual(budget.context_window, 131_072)
        self.assertEqual(budget.max_output_tokens, 1_200)
        # min(MAX_INPUT_TOKENS, context - output, TPM - output - framing margin).
        self.assertEqual(budget.max_input_tokens, 6500)
        self.assertEqual(budget.rate_limits.tpm, 8_000)
        self.assertEqual(budget.rate_limits.rpm, 10)
        self.assertEqual(budget.rate_limits.rpd, 100)
        self.assertEqual(budget.rate_limits.tpd, 200_000)
        self.assertEqual(budget.source, "bundled")

    def test_all_bundled_groq_presets_use_current_free_limits(self):
        expected = {
            "openai/gpt-oss-120b": (8_000, 10, 100, 200_000, 131_072),
            "openai/gpt-oss-20b": (8_000, 10, 100, 200_000, 131_072),
            "qwen/qwen3.8-27b": (8_000, 10, 100, 200_000, None),
            "openai/gpt-oss-safeguard-20b": (2_000, 3, 100, 200_000, 131_072),
        }
        for model_id, values in expected.items():
            with self.subTest(model=model_id):
                spec = models.spec_for(model_id, "groq")
                self.assertIsNotNone(spec)
                actual = (spec.tpm, spec.rpm, spec.rpd, spec.tpd, spec.context)
                self.assertEqual(actual, values)
                budget = models.request_budget(model_id, "groq")
                self.assertEqual(
                    (budget.rate_limits.tpm, budget.rate_limits.rpm,
                     budget.rate_limits.rpd, budget.rate_limits.tpd,
                     budget.context_window),
                    values,
                )

    def test_gemini_catalog_metadata_and_unpublished_rate_limits(self):
        os.environ["GEMINI_API_KEY"] = "test-key"
        expected = {
            "gemini-helium": (1_048_576, 65_536),
            "gemini-3.8-flash": (1_048_576, 65_536),
            "gemini-4-hydrogen": (1_048_576, 65_536),
            "gemini-3.1-flash-lite": (None, None),
        }
        for model_id, (context, output) in expected.items():
            with self.subTest(model=model_id):
                spec = models.spec_for(model_id, "gemini")
                self.assertIsNotNone(spec)
                self.assertEqual(spec.context, context)
                self.assertEqual(spec.max_output, output)
                budget = models.request_budget(model_id, "gemini")
                self.assertEqual(budget.context_window, context)
                self.assertEqual(budget.source, "bundled")
                self.assertFalse(budget.rate_limits.any)
                if output is not None:
                    self.assertEqual(budget.max_output_tokens, output)
                else:
                    self.assertEqual(budget.max_output_tokens, 1200)
        self.assertIn("gemini-3.8-flash", models.table("gemini"))
        self.assertIn("rate limits unset", models.table("gemini"))

    def test_unknown_provider_has_no_rate_limits(self):
        budget = models.request_budget("some/model", "nvidia")
        self.assertIsNone(budget.context_window)
        self.assertFalse(budget.rate_limits.any)
        self.assertEqual(budget.max_input_tokens, 6500)
        self.assertEqual(budget.source, "default")

    def test_provider_environment_overrides(self):
        os.environ["NVIDIA_CONTEXT_WINDOW"] = "131072"
        os.environ["NVIDIA_MAX_OUTPUT_TOKENS"] = "4096"
        os.environ["NVIDIA_MAX_INPUT_TOKENS"] = "30000"
        budget = models.request_budget("minimaxai/minimax-m3.1-flash", "nvidia")
        self.assertEqual(budget.context_window, 131_072)
        self.assertEqual(budget.max_output_tokens, 4096)
        self.assertEqual(budget.max_input_tokens, 30_000)
        self.assertEqual(budget.source, "environment")

    def test_model_specific_override_beats_provider(self):
        os.environ["NVIDIA_MAX_OUTPUT_TOKENS"] = "2048"
        os.environ["MODEL_MINIMAXAI_MINIMAX_M3_1_FLASH_MAX_OUTPUT_TOKENS"] = "8192"
        budget = models.request_budget("minimaxai/minimax-m3.1-flash", "nvidia")
        self.assertEqual(budget.max_output_tokens, 8192)

    def test_per_minute_bucket_constrains_input(self):
        os.environ["GROQ_TPM"] = "4000"
        budget = models.request_budget("openai/gpt-oss-120b", "groq")
        self.assertEqual(budget.rate_limits.tpm, 4000)
        self.assertEqual(budget.max_input_tokens, 4000 - 1200 - 200)

    def test_context_window_reserves_output(self):
        os.environ["NVIDIA_CONTEXT_WINDOW"] = "2000"
        os.environ["NVIDIA_MAX_INPUT_TOKENS"] = "30000"
        budget = models.request_budget("some/model", "nvidia")
        self.assertEqual(budget.max_input_tokens, 2000 - 1200)

    def test_output_cap_never_exceeds_tpm_bucket(self):
        os.environ["NVIDIA_TPM"] = "1000"
        budget = models.request_budget("some/model", "nvidia")
        # tpm - output - 200 would be negative, so the floor of 400 applies.
        self.assertEqual(budget.max_input_tokens, 400)

    def test_local_provider_uses_its_larger_budget(self):
        budget = models.request_budget("qwen2.5-coder", "ollama")
        self.assertEqual(budget.max_input_tokens, 32_000)
        self.assertEqual(budget.source, "local")
        self.assertFalse(budget.rate_limits.any)

    # --- the larger generic output default ----------------------------------

    def test_generic_output_default_is_clamped_by_the_minute_bucket(self):
        with mock.patch.object(config, "MAX_OUTPUT_TOKENS", 4000):
            budget = models.request_budget("openai/gpt-oss-120b", "groq")
            self.assertEqual(budget.max_output_tokens, 4000)
            # 8K TPM cannot hold a 6.5K input and a 4K output together.
            self.assertEqual(budget.max_input_tokens, 8000 - 4000 - 200)

            cheap = models.request_budget("openai/gpt-oss-safeguard-20b", "groq")
            self.assertEqual(cheap.max_output_tokens, 2000 - 400 - 200)
            self.assertEqual(cheap.max_input_tokens, 400)
            self.assertLessEqual(
                cheap.max_input_tokens + cheap.max_output_tokens, 2000
            )

    def test_generic_output_default_is_clamped_by_the_context_window(self):
        os.environ["NVIDIA_CONTEXT_WINDOW"] = "2000"
        with mock.patch.object(config, "MAX_OUTPUT_TOKENS", 4000):
            budget = models.request_budget("some/model", "nvidia")
        self.assertEqual(budget.max_output_tokens, 2000 - 400)
        self.assertEqual(budget.max_input_tokens, 400)

    def test_model_specific_output_limit_beats_the_generic_default(self):
        os.environ["NVIDIA_MAX_OUTPUT_TOKENS"] = "1024"
        with mock.patch.object(config, "MAX_OUTPUT_TOKENS", 4000):
            budget = models.request_budget("some/model", "nvidia")
        self.assertEqual(budget.max_output_tokens, 1024)

    def test_input_plus_reserved_output_fits_the_bucket(self):
        with mock.patch.object(config, "MAX_OUTPUT_TOKENS", 4000):
            budget = models.request_budget("openai/gpt-oss-120b", "groq")
        self.assertLessEqual(budget.max_input_tokens + budget.max_output_tokens, 8000)


if __name__ == "__main__":
    unittest.main()
