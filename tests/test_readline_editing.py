"""Prompt input uses prompt_toolkit; src/ no longer imports readline.

The interactive REPL uses src.prompt_input (prompt_toolkit) with visual-row
Up/Down navigation; non-interactive stdin still falls back to plain input().
Approvals reuse prompt_input in interactive terminals and deny headless requests.
"""

import sys
import unittest
from pathlib import Path


class PromptEditingTestCase(unittest.TestCase):
    def test_importing_the_cli_loads_prompt_toolkit(self):
        import src.main  # noqa: F401

        self.assertIn("prompt_toolkit", sys.modules)

    def test_no_source_module_imports_readline(self):
        source = Path(__file__).resolve().parent.parent / "src"
        offenders = []
        for path in source.glob("*.py"):
            text = path.read_text(encoding="utf-8")
            if "import readline" in text or "from readline import" in text:
                offenders.append(path.name)
        self.assertEqual(offenders, [])

    def test_approval_uses_prompt_input_boundary(self):
        import src.approval as approval

        self.assertTrue(hasattr(approval, "prompt_input"))
        self.assertFalse(hasattr(approval, "readline"))


if __name__ == "__main__":
    unittest.main()
