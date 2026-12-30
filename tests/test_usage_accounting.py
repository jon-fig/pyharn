"""Daily usage accounting without local rate-limit guards."""

import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from src import usage
from src.usage_report import TokenUsage

MODEL = "test-model"


class UsageAccountingTestCase(unittest.TestCase):
    def setUp(self):
        self._directory = tempfile.TemporaryDirectory()
        self.addCleanup(self._directory.cleanup)
        self.usage_file = Path(self._directory.name) / "usage.json"
        patcher = mock.patch.object(usage.config, "USAGE_FILE", self.usage_file)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_reported_usage_is_recorded_as_reported(self):
        usage.record(
            MODEL,
            TokenUsage(input=100, output=50, total=150, cached=20, reasoning=5),
            provider="groq",
            estimated_tokens=999,
        )
        summary = usage.totals(MODEL, "groq")
        self.assertEqual(summary.reported_requests, 1)
        self.assertEqual(summary.estimated_requests, 0)
        self.assertEqual(summary.total_tokens, 150)
        self.assertEqual(summary.input_tokens, 100)
        self.assertEqual(summary.output_tokens, 50)
        self.assertEqual(summary.cached_tokens, 20)
        self.assertEqual(summary.reasoning_tokens, 5)
        self.assertEqual(summary.estimated_tokens, 0)
        self.assertEqual(summary.tokens, 150)

    def test_missing_reported_total_uses_estimate_separately(self):
        usage.record(MODEL, TokenUsage(), provider="groq", estimated_tokens=400)
        summary = usage.totals(MODEL, "groq")
        self.assertEqual(summary.reported_requests, 0)
        self.assertEqual(summary.estimated_requests, 1)
        self.assertEqual(summary.total_tokens, 0)
        self.assertEqual(summary.estimated_tokens, 400)
        self.assertEqual(summary.tokens, 400)

    def test_counters_accumulate_across_requests(self):
        usage.record(MODEL, TokenUsage(total=100), provider="groq")
        usage.record(MODEL, TokenUsage(), provider="groq", estimated_tokens=40)
        summary = usage.totals(MODEL, "groq")
        self.assertEqual(summary.reported_requests, 1)
        self.assertEqual(summary.estimated_requests, 1)
        self.assertEqual(summary.requests, 2)
        self.assertEqual(summary.tokens, 140)

    def test_counters_reset_on_a_new_day(self):
        self.usage_file.write_text(
            json.dumps(
                {
                    "date": "2020-01-01",
                    "models": {f"groq:{MODEL}": {"requests": 500, "tokens": 100_000}},
                }
            ),
            encoding="utf-8",
        )
        self.assertEqual(usage.totals(MODEL, "groq").tokens, 0)

    def test_legacy_entry_shape_is_still_read(self):
        self.usage_file.write_text(
            json.dumps(
                {
                    "date": time.strftime("%Y-%m-%d", time.gmtime()),
                    "models": {
                        f"groq:{MODEL}": {
                            "requests": 3,
                            "tokens": 900,
                            "input_tokens": 600,
                            "output_tokens": 300,
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        summary = usage.totals(MODEL, "groq")
        self.assertEqual(summary.requests, 3)
        self.assertEqual(summary.tokens, 900)

    def test_describe_reports_reported_and_estimated_totals(self):
        usage.record(MODEL, TokenUsage(total=150), provider="groq")
        usage.record(MODEL, TokenUsage(), provider="groq", estimated_tokens=50)
        text = usage.describe(MODEL, "groq")
        self.assertIn("2 requests", text)
        self.assertIn("1 reported", text)
        self.assertIn("1 estimated", text)
        self.assertIn("200 tokens", text)


if __name__ == "__main__":
    unittest.main()
