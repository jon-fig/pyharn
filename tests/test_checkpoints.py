"""Per-turn checkpoints, /undo hash protection and run_command notes."""

import hashlib
import json
import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src import agent, approval, checkpoints, config


class CheckpointTestCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.workspace = self.base / "ws"
        self.state = self.base / "state"
        self.workspace.mkdir()
        for name, value in (
            ("WORKSPACE_DIR", self.workspace),
            ("STATE_DIR", self.state),
            ("APPROVAL_FILE_WRITE", "allow"),
            ("APPROVAL_SHELL", "allow"),
            ("APPROVAL_NETWORK", "allow"),
            ("APPROVAL_EXTERNAL_MCP", "allow"),
        ):
            patcher = mock.patch.object(config, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        approval.set_approver(None)
        approval.clear_session_allows()
        self.addCleanup(approval.set_approver, None)
        self.addCleanup(approval.clear_session_allows)
        bridge = mock.patch("src.mcp_client.get_bridge", side_effect=RuntimeError("offline"))
        bridge.start()
        self.addCleanup(bridge.stop)
        self.schemas, self.dispatch = agent.get_tooling()
        checkpoints.begin_turn("test turn")
        self.addCleanup(lambda: setattr(checkpoints, "_turn", None))

    def _git(self, *args):
        return subprocess.run(
            ["git", "-C", str(self.workspace), *args],
            capture_output=True,
            text=True,
            check=True,
        )

    def _manifest(self, checkpoint_id):
        path = self.state / "checkpoints" / checkpoint_id / "manifest.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def test_modified_and_new_files_are_saved_and_undone(self):
        existing = self.workspace / "existing.txt"
        existing.write_text("before", encoding="utf-8")
        os.chmod(existing, 0o640)
        self.assertIn(
            "Successfully wrote",
            self.dispatch("write_file", {"path": "existing.txt", "content": "after", "overwrite": True}),
        )
        self.assertIn(
            "Successfully wrote",
            self.dispatch("write_file", {"path": "created.txt", "content": "new"}),
        )
        saved = checkpoints.list_checkpoints()
        self.assertEqual(len(saved), 1)
        manifest = saved[0]
        self.assertEqual(manifest["label"], "test turn")
        self.assertEqual(manifest["repo_root"], str(self.workspace.resolve()))
        by_path = {entry["path"]: entry for entry in manifest["files"]}
        self.assertTrue(by_path["existing.txt"]["existed"])
        self.assertEqual(by_path["existing.txt"]["mode"], 0o640)
        self.assertEqual(
            by_path["existing.txt"]["post_sha256"],
            hashlib.sha256(b"after").hexdigest(),
        )
        self.assertFalse(by_path["created.txt"]["existed"])
        backup = self.state / "checkpoints" / manifest["id"] / by_path["existing.txt"]["backup"]
        self.assertEqual(backup.read_bytes(), b"before")

        output = checkpoints.undo()
        self.assertIn("restored existing.txt", output)
        self.assertIn("removed created.txt", output)
        self.assertEqual(existing.read_text(encoding="utf-8"), "before")
        self.assertEqual(stat.S_IMODE(existing.stat().st_mode), 0o640)
        self.assertFalse((self.workspace / "created.txt").exists())
        self.assertEqual(checkpoints.list_checkpoints(), [])

    def test_git_repo_undo_preserves_preexisting_dirty_edit_and_records_status(self):
        self._git("init", "-q")
        tracked = self.workspace / "tracked.txt"
        tracked.write_text("base", encoding="utf-8")
        self._git("add", "tracked.txt")
        self._git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-q", "-m", "base")
        tracked.write_text("user dirty", encoding="utf-8")

        checkpoints.begin_turn("agent edits tracked")
        self.dispatch("write_file", {"path": "tracked.txt", "content": "agent edit", "overwrite": True})
        self.dispatch("write_file", {"path": "agent-new.txt", "content": "agent new"})
        manifest = checkpoints.list_checkpoints()[0]
        self.assertIsNotNone(manifest["git_status"])
        self.assertIn("tracked.txt", manifest["git_status"])

        output = checkpoints.undo()
        self.assertIn("restored tracked.txt", output)
        self.assertIn("removed agent-new.txt", output)
        self.assertEqual(tracked.read_text(encoding="utf-8"), "user dirty")
        self.assertFalse((self.workspace / "agent-new.txt").exists())
        status = self._git("status", "--porcelain").stdout
        self.assertIn("tracked.txt", status)

    def test_non_git_workspace_uses_same_backup_journal(self):
        self.assertFalse((self.workspace / ".git").exists())
        file = self.workspace / "plain.txt"
        file.write_text("orig", encoding="utf-8")
        checkpoints.begin_turn("non-git")
        self.dispatch("write_file", {"path": "plain.txt", "content": "edited", "overwrite": True})
        manifest = checkpoints.list_checkpoints()[0]
        self.assertIsNone(manifest["git_status"])
        output = checkpoints.undo()
        self.assertIn("restored plain.txt", output)
        self.assertEqual(file.read_text(encoding="utf-8"), "orig")

    def test_manual_post_edit_change_is_not_overwritten_and_is_reported(self):
        a = self.workspace / "a.txt"
        b = self.workspace / "b.txt"
        a.write_text("pre-a", encoding="utf-8")
        b.write_text("pre-b", encoding="utf-8")
        checkpoints.begin_turn("edit both")
        self.dispatch("write_file", {"path": "a.txt", "content": "agent-a", "overwrite": True})
        self.dispatch("write_file", {"path": "b.txt", "content": "agent-b", "overwrite": True})
        a.write_text("manual-a", encoding="utf-8")

        checkpoint_dir = self.state / "checkpoints" / checkpoints.list_checkpoints()[0]["id"]
        output = checkpoints.undo()
        self.assertIn("skipped a.txt", output)
        self.assertIn("refusing to overwrite", output)
        self.assertEqual(a.read_text(encoding="utf-8"), "manual-a")
        self.assertIn("restored b.txt", output)
        self.assertEqual(b.read_text(encoding="utf-8"), "pre-b")
        self.assertTrue(checkpoint_dir.is_dir())
        self.assertIn("/undo --force", output)

        # Resolve the conflict without force. The successful restore must not
        # be attempted again, even if the user edited that file since undo.
        a.write_text("agent-a", encoding="utf-8")
        b.write_text("later edit", encoding="utf-8")
        self.assertIn("restored a.txt", checkpoints.undo())
        self.assertEqual(a.read_text(encoding="utf-8"), "pre-a")
        self.assertEqual(b.read_text(encoding="utf-8"), "later edit")
        self.assertFalse(checkpoint_dir.exists())

    def test_undo_force_restores_a_manually_changed_file(self):
        file = self.workspace / "file.txt"
        file.write_text("pre", encoding="utf-8")
        checkpoints.begin_turn("force undo")
        self.dispatch("write_file", {"path": "file.txt", "content": "agent", "overwrite": True})
        file.write_text("manual", encoding="utf-8")
        checkpoint_dir = self.state / "checkpoints" / checkpoints.list_checkpoints()[0]["id"]
        self.assertIn("/undo --force", checkpoints.undo())
        self.assertTrue(checkpoint_dir.is_dir())
        output = checkpoints.undo(force=True)
        self.assertIn("restored file.txt", output)
        self.assertEqual(file.read_text(encoding="utf-8"), "pre")
        self.assertFalse(checkpoint_dir.exists())

    def test_apply_patch_delete_is_restored_by_undo(self):
        file = self.workspace / "delete-me.txt"
        file.write_text("line one\nline two\n", encoding="utf-8")
        checkpoints.begin_turn("delete it")
        patch = {
            "op": "delete",
            "path": "delete-me.txt",
            "hunks": [{"line": 1, "old": "line one\nline two\n", "new": ""}],
        }
        result = self.dispatch("apply_patch", {"patch": patch})
        self.assertNotIn("error", json.loads(result))
        self.assertFalse(file.exists())
        output = checkpoints.undo()
        self.assertIn("restored delete-me.txt", output)
        self.assertEqual(file.read_text(encoding="utf-8"), "line one\nline two\n")

    def test_undo_notes_run_command_side_effect_limitation(self):
        checkpoints.begin_turn("run then edit")
        result = json.loads(self.dispatch("run_command", {"command": "echo ok"}))
        self.assertEqual(result["stdout"].strip(), "ok")
        self.dispatch("write_file", {"path": "note.txt", "content": "x"})
        output = checkpoints.undo()
        self.assertIn("run_command ran during this turn", output)
        self.assertIn("not automatically rolled back", output)
        self.assertFalse((self.workspace / "note.txt").exists())

    def test_format_list_shows_timestamp_label_and_paths(self):
        self.dispatch("write_file", {"path": "one.txt", "content": "1"})
        manifest = checkpoints.list_checkpoints()[0]
        listing = checkpoints.format_list()
        self.assertIn(manifest["id"], listing)
        self.assertIn(manifest["timestamp"], listing)
        self.assertIn("test turn", listing)
        self.assertIn("one.txt", listing)

    def test_checkpoint_storage_is_bounded(self):
        with mock.patch.object(checkpoints, "MAX_CHECKPOINTS", 3):
            for index in range(6):
                checkpoints.begin_turn(f"turn {index}")
                self.dispatch("write_file", {"path": f"file-{index}.txt", "content": str(index)})
        self.assertLessEqual(len(checkpoints.list_checkpoints()), 3)
        self.assertIn("turn 5", checkpoints.list_checkpoints()[0]["label"])


if __name__ == "__main__":
    unittest.main()
