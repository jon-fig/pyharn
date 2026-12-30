"""The CLI prompt uses prompt_toolkit for interactive line editing.

CPython enables line editing for input() only once the readline module is
loaded, and that only covers simple single-line editing. The interactive REPL
now uses src.prompt_input (prompt_toolkit) with visual-row Up/Down navigation;
non-interactive stdin still falls back to plain input().
"""

import sys
import unittest


class PromptEditingTestCase(unittest.TestCase):
    def test_importing_the_cli_loads_prompt_toolkit(self):
        import src.main  # noqa: F401

        self.assertIn("prompt_toolkit", sys.modules)

    @unittest.skipIf(sys.platform == "win32", "the Windows console edits lines natively")
    def test_approval_prompt_module_loads_readline(self):
        import src.approval  # noqa: F401

        self.assertIn("readline", sys.modules)


if __name__ == "__main__":
    unittest.main()
