"""Defaults in src/config.py, and the documentation that advertises them.

The defaults are reloaded with .env and the shell environment scrubbed, so a
developer's local .env cannot make this test pass or fail.
"""

import importlib
import os
import re
import unittest
from unittest import mock

from src import config

EXPECTED_INT = {
    "MAX_ITERATIONS": 25,
    "MAX_TOOL_CALLS_PER_TURN": 40,
    "TOOL_OUTPUT_MAX_CHARS": 32000,
    "MEMORY_MAX_CHARS": 1200,
}
EXPECTED_FLOAT = {
    "LLM_TIMEOUT": 60.0,
    "LLM_MAX_RETRIES": 4.0,
    "AUTO_COMPACT_THRESHOLD": 0.85,
    "AUTO_COMPACT_TARGET": 0.65,
    "MODELS_DEV_TIMEOUT": 8.0,
}
EXPECTED_FLAGS = {
    "LLM_STREAM": True,
    "SHOW_THINKING": True,
}
EXPECTED_CHOICES = {
    "THINKING_REQUEST": "off",
}

_TRACKED = (
    tuple(EXPECTED_INT)
    + tuple(EXPECTED_FLOAT)
    + tuple(EXPECTED_FLAGS)
    + tuple(EXPECTED_CHOICES)
    + (
        "AUTO_COMPACT",
        "MAX_OUTPUT_TOKENS",
        "DEBUG_TOKENS",
        "MODELS_DEV_TIMEOUT",
        "MODELS_DEV_URL",
        "PYHARN_MODELS_DEV_CACHE",
        "MODELS_DEV_CACHE_FILE",
        # A legacy ratio in the shell must not override the default in this test.
        "AUTOCOMPACT_TOKEN_FRACTION",
    )
)


class ConfigDefaultsTestCase(unittest.TestCase):
    def setUp(self):
        self._saved = {key: os.environ.pop(key, None) for key in _TRACKED}
        # Patching _load_env itself would not survive the reload (the def statement
        # rebinds it), so the .env reader is neutralised at its source instead.
        self._patcher = mock.patch("dotenv.dotenv_values", return_value={})
        self._patcher.start()
        importlib.reload(config)

    def tearDown(self):
        self._patcher.stop()
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        importlib.reload(config)

    def test_integer_defaults(self):
        for name, expected in EXPECTED_INT.items():
            with self.subTest(name=name):
                self.assertEqual(getattr(config, name), expected)

    def test_float_defaults(self):
        for name, expected in EXPECTED_FLOAT.items():
            with self.subTest(name=name):
                self.assertEqual(getattr(config, name), expected)

    def test_streaming_thinking_defaults(self):
        for name, expected in EXPECTED_FLAGS.items():
            with self.subTest(name=name):
                self.assertIs(getattr(config, name), expected)
        for name, expected in EXPECTED_CHOICES.items():
            with self.subTest(name=name):
                self.assertEqual(getattr(config, name), expected)

    def test_streaming_thinking_values_are_parsed(self):
        with mock.patch.dict(
            os.environ,
            {
                "LLM_STREAM": "0",
                "SHOW_THINKING": "0",
                "THINKING_REQUEST": "auto",
            },
        ):
            importlib.reload(config)
            self.assertFalse(config.LLM_STREAM)
            self.assertFalse(config.SHOW_THINKING)
            self.assertEqual(config.THINKING_REQUEST, "auto")

    def test_legacy_boolean_aliases_are_explicit_and_invalid_values_fail_validation(self):
        errors_before = list(config._CONFIG_ERRORS)
        try:
            config._CONFIG_ERRORS.clear()
            with mock.patch.dict(
                os.environ,
                {"THINKING_REQUEST": "on", "AUTO_COMPACT": "auto"},
            ):
                self.assertEqual(config._choice("THINKING_REQUEST", "off", ("off", "auto")), "auto")
                self.assertTrue(config._env_flag("AUTO_COMPACT", True))
            with mock.patch.dict(os.environ, {"LLM_STREAM": "perhaps"}):
                self.assertTrue(config._env_flag("LLM_STREAM", True))
            with self.assertRaisesRegex(ValueError, "LLM_STREAM"):
                config.validate_config()
        finally:
            config._CONFIG_ERRORS[:] = errors_before

    def test_documented_streaming_defaults_match_the_code(self):
        text = (config.ROOT_DIR / ".env.example").read_text(encoding="utf-8")
        documented = {}
        for line in text.splitlines():
            match = re.fullmatch(r"(?:# )?([A-Z0-9_]+)=(\S+)", line.strip())
            if match:
                documented[match.group(1)] = match.group(2)
        self.assertEqual(documented.get("LLM_STREAM"), "1")
        self.assertEqual(documented.get("SHOW_THINKING"), "1")
        self.assertEqual(documented.get("THINKING_REQUEST"), "off")

    def test_character_limits_are_separate_from_token_limits(self):
        # A char cap is not a token cap: they are different settings and the
        # tool-output cap is not derived from the generation limit.
        self.assertEqual(config.TOOL_OUTPUT_MAX_CHARS, 32000)
        self.assertIsNone(config.MAX_OUTPUT_TOKENS)

    def test_auto_and_off_modes(self):
        for mode, expected in (("auto", True), ("off", False)):
            with mock.patch.dict(os.environ, {"AUTO_COMPACT": mode}):
                importlib.reload(config)
                self.assertEqual(config.AUTO_COMPACT, expected)

    def test_environment_values_control_the_settings(self):
        with mock.patch.dict(
            os.environ,
            {"MAX_OUTPUT_TOKENS": "777", "TOOL_OUTPUT_MAX_CHARS": "888"},
            clear=False,
        ):
            importlib.reload(config)
            self.assertEqual(config.MAX_OUTPUT_TOKENS, 777)
            self.assertEqual(config.TOOL_OUTPUT_MAX_CHARS, 888)

    def test_malformed_numeric_value_is_reported_during_validation(self):
        errors_before = list(config._CONFIG_ERRORS)
        try:
            config._CONFIG_ERRORS.clear()
            with mock.patch.dict(os.environ, {"LLM_TIMEOUT": "not-a-number"}):
                self.assertEqual(config._number("LLM_TIMEOUT", 120.0, float), 120.0)
            with self.assertRaisesRegex(ValueError, "LLM_TIMEOUT"):
                config.validate_config()
        finally:
            config._CONFIG_ERRORS[:] = errors_before

    def test_invalid_bounds_are_reported(self):
        with mock.patch.object(config, "MAX_ITERATIONS", 0):
            with self.assertRaisesRegex(ValueError, "MAX_ITERATIONS"):
                config.validate_config()

    def test_documented_defaults_match_the_code(self):
        text = (config.ROOT_DIR / ".env.example").read_text(encoding="utf-8")
        documented = {}
        for line in text.splitlines():
            match = re.fullmatch(r"(?:# )?([A-Z0-9_]+)=(\S+)", line.strip())
            if match:
                documented[match.group(1)] = match.group(2)
        for name, expected in {**EXPECTED_INT, **EXPECTED_FLOAT}.items():
            with self.subTest(name=name):
                self.assertIn(name, documented, f"{name} is not documented in .env.example")
                self.assertEqual(float(documented[name]), float(expected))

    def test_stale_groq_comment_is_removed(self):
        text = (config.ROOT_DIR / ".env.example").read_text(encoding="utf-8")
        self.assertNotIn("An oversized request is rejected outright", text)


if __name__ == "__main__":
    unittest.main()
