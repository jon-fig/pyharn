import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import agent, config, context_view, memory, models, repo_context, session, tokenization
from src.usage_report import TokenUsage
from src.workspace import WorkspaceSwitcher


class ContextTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.a = self.base / "a"
        self.b = self.base / "b"
        self.a.mkdir()
        self.b.mkdir()
        self.enterContext(patch.dict(os.environ, {"XDG_DATA_HOME": str(self.base / "xdg"), "PYHARN_STATE_DIR": ""}))
        for name in ("WORKSPACE_DIR", "STATE_DIR", "SESSION_FILE", "MEMORY_FILE", "MEMORY_BACKUP",
                     "USAGE_FILE", "MODEL_STATE_FILE", "CALIBRATION_FILE", "MCP_SERVER_ARGS"):
            self.enterContext(patch.object(config, name, getattr(config, name)))
        self.enterContext(patch.object(repo_context, "rules", ""))
        self.enterContext(patch.object(models, "_override", {}))
        self.enterContext(patch.object(session, "_enabled", True))
        self.restart = self.enterContext(patch("src.workspace.mcp_client.restart_bridge"))
        config.initialize_runtime(self.a)
        context_view.reset()
        self.addCleanup(context_view.reset)

    def test_root_rules_bounded_and_static_prefix(self):
        (self.a / "AGENTS.md").write_text("a\n" * 201)
        (self.b / "AGENTS.md").write_text("b" * 9000)
        for root in (self.a, self.b):
            (root / "sub").mkdir(exist_ok=True)
            (root / "sub" / "AGENTS.md").write_text("NESTED")
            config.initialize_runtime(root)
            repo_context.load_rules()
            self.assertTrue(repo_context.rules.startswith(root.name))
            self.assertIn("truncated", repo_context.rules)
            self.assertIn("read_file", repo_context.rules)
            self.assertNotIn("NESTED", repo_context.rules)
            self.assertLess(len(repo_context.rules), 8400)
            prompt = agent.build_system_prompt()
            self.assertTrue(prompt.startswith(agent.SYSTEM_PROMPT + "\n\n--- AGENTS.md ---\n"))
            self.assertEqual(prompt[:len(agent.SYSTEM_PROMPT)], agent.SYSTEM_PROMPT)

    def test_static_prompt_names_exact_paths_and_stays_byte_stable(self):
        self.assertIn("If a named file is missing from default glob results", agent.SYSTEM_PROMPT)
        self.assertIn("include_ignored=True", agent.SYSTEM_PROMPT)
        self.assertEqual(agent.build_system_prompt(), agent.SYSTEM_PROMPT)
        prompts = []
        for root, rules in ((self.a, "rules A"), (self.b, "rules B")):
            (root / "AGENTS.md").write_text(rules, encoding="utf-8")
            config.initialize_runtime(root)
            repo_context.load_rules()
            prompt = agent.build_system_prompt()
            self.assertTrue(prompt.startswith(agent.SYSTEM_PROMPT))
            self.assertIn(rules, prompt)
            prompts.append(prompt)
        self.assertEqual(
            prompts[0][:len(agent.SYSTEM_PROMPT)],
            prompts[1][:len(agent.SYSTEM_PROMPT)],
        )

    def test_memory_is_external_and_on_demand(self):
        self.assertIn("No saved", memory.memory_command(""))
        memory.memory_command("add special-note")
        self.assertIn("special-note", memory.memory_command("show"))
        self.assertNotIn("special-note", agent.build_system_prompt())
        with patch("src.mcp_client.get_bridge", side_effect=RuntimeError("offline")):
            schemas, dispatch = agent.get_tooling()
            names = {item["function"]["name"] for item in schemas}
            self.assertIn("memory_read", names)
            self.assertIn("memory_save", names)
            self.assertNotIn("save_memory", names)
            dispatch("memory_save", {"memory": "more"})
            dispatch("save_memory", {"memory": "legacy"})
            self.assertIn("more", dispatch("memory_read", {}))
            self.assertIn("legacy", dispatch("memory_read", {}))
        memory.memory_command("clear")
        self.assertFalse(config.MEMORY_FILE.exists())
        self.assertIn("legacy", config.MEMORY_BACKUP.read_text())
        self.assertIn("Usage:", memory.memory_command("clear extra"))
        self.assertIn("Error", memory.memory_command("add"))
        self.assertEqual(list(self.a.iterdir()), [])

    def test_cd_roundtrip_and_invalid_switch(self):
        (self.b / "AGENTS.md").write_text("rules B")
        switcher = WorkspaceSwitcher()
        messages = [{"role": "user", "content": "A"}]
        self.assertIn("failed", switcher.switch("missing", messages))
        self.assertEqual(config.WORKSPACE_DIR, self.a)
        self.restart.assert_not_called()
        models._override["test"] = "one"
        with patch.object(config, "_CUSTOM_MCP_SERVER_ARGS", ["--dir", "/elsewhere"]), \
             patch.object(tokenization, "clear_cache", wraps=tokenization.clear_cache) as reset:
            result = switcher.switch("../b", messages)
            self.assertIn("fresh", result)
            self.assertIn("custom MCP_SERVER_ARGS", result)
            reset.assert_called_once()
        self.restart.assert_called_once()
        self.assertFalse(models._override)
        self.assertEqual(repo_context.rules, "rules B")
        self.assertEqual(messages, [])
        self.assertIn("1 saved chats", switcher.switch("../a", messages))
        self.assertEqual(messages, [])
        self.assertEqual(repo_context.rules, "")

    def test_cd_override_isolated_and_save_failure_preserves_session(self):
        with patch.dict(os.environ, {"PYHARN_STATE_DIR": str(self.base / "state")}):
            config.initialize_runtime(self.a)
            switcher = WorkspaceSwitcher()
            messages = [{"role": "user", "content": "A"}]
            with patch.object(session, "save_session", side_effect=OSError("disk full")):
                self.assertIn("failed", switcher.switch("../b", messages))
            self.restart.assert_not_called()
            self.assertEqual(config.WORKSPACE_DIR, self.a)
            switcher.switch("../b", messages)
            self.assertEqual(messages, [])
            self.assertNotEqual(config.STATE_DIR, self.base / "state")

    def test_context_snapshot_report_and_redaction(self):
        kwargs = {"model": "test", "messages": [{"role": "system", "content": "system"},
                  {"role": "user", "content": "Authorization: Bearer sensitive"},
                  {"role": "tool", "content": "token: example-secret"}]}
        context_view.capture(kwargs)
        context_view.reported = TokenUsage(input=25, cached=10)
        report = context_view.describe("system", "", [], [], "test", "test")
        for name in ("static system", "tool schemas", "AGENTS.md", "conversation history", "tool outputs", "cached=10"):
            self.assertIn(name, report)
        with patch.dict(os.environ, {"MY_API_KEY": "example-secret"}):
            context_view.save()
        data = (config.STATE_DIR / "context.json").read_text()
        self.assertNotIn("example-secret", data)
        self.assertNotIn("sensitive", data)
        self.assertEqual(json.loads(data)["model"], "test")
        self.assertEqual(kwargs["messages"][2]["content"], "token: example-secret")

    def test_context_custom_save_overwrites_and_redacts_secret_shapes(self):
        context_view.capture({
            "model": "first",
            "headers": {"X-Api-Key": "header-secret", "Authorization": "Bearer auth-secret"},
            "messages": [
                {"role": "user", "content": '{"api_key":"json-secret","prompt_tokens":5}'},
                {"role": "user", "content": "token=inline-secret env-token"},
            ],
        })
        with patch.dict(os.environ, {"CUSTOM_TOKEN": "env-token"}):
            context_view.save("nested/context.json")
        path = self.a / "nested" / "context.json"
        data = path.read_text()
        for secret in ("header-secret", "auth-secret", "json-secret", "inline-secret", "env-token"):
            self.assertNotIn(secret, data)
        self.assertEqual(json.loads(json.loads(data)["messages"][0]["content"])["prompt_tokens"], 5)
        context_view.capture({"model": "second", "messages": []})
        context_view.save("nested/context.json")
        self.assertEqual(json.loads(path.read_text())["model"], "second")
