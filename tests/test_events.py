"""Typed event schema shapes and JSON serialization."""

import json
import unittest

from src import events


class EventSerializationTestCase(unittest.TestCase):
    def _samples(self):
        return [
            events.TurnStarted(prompt="hello", turn_id="t1"),
            events.ThinkingDelta(iteration=1, text="hmm", turn_id="t1"),
            events.ThinkingDone(iteration=1, text="hmm", turn_id="t1"),
            events.TextDelta(iteration=1, text="hi", turn_id="t1"),
            events.ToolRequested(call_id="c1", name="read_file", summary="a.py", turn_id="t1"),
            events.ToolStarted(call_id="c1", name="read_file", turn_id="t1"),
            events.ToolCompleted(
                call_id="c1",
                name="read_file",
                preview="1: hello",
                truncated=False,
                error=False,
                turn_id="t1",
            ),
            events.ApprovalRequested(
                request_id="r1", category="shell", details="command='echo hi'", turn_id="t1"
            ),
            events.ApprovalResolved(request_id="r1", decision="yes_once", turn_id="t1"),
            events.UsageUpdated(
                input_tokens=10,
                output_tokens=5,
                cached_tokens=2,
                total_tokens=15,
                estimated_input=11,
                turn_id="t1",
            ),
            events.Status(message="retrying", turn_id="t1"),
            events.PromptQueued(
                id="q1", preview="next", pending=[{"id": "q1", "preview": "next"}], turn_id="t1"
            ),
            events.QueueUpdated(pending=[{"id": "q1", "preview": "next"}], turn_id="t1"),
            events.TurnCompleted(
                final_text="done", elapsed_ms=12.5, cancelled=False, turn_id="t1"
            ),
            events.TurnError(error="boom", elapsed_ms=3.0, turn_id="t1"),
        ]

    def test_every_event_has_a_wire_type_and_serializes_to_json(self):
        samples = self._samples()
        self.assertEqual({sample.type for sample in samples}, set(events.EVENT_TYPES))
        for event in samples:
            with self.subTest(event=event.type):
                data = event.to_dict()
                self.assertEqual(data["type"], event.type)
                self.assertEqual(data["turn_id"], "t1")
                self.assertIn("timestamp", data)
                self.assertIn("monotonic", data)
                encoded = json.dumps(data)
                self.assertEqual(json.loads(encoded), data)

    def test_events_are_frozen(self):
        event = events.TurnStarted(prompt="hello")
        with self.assertRaises(Exception):
            event.prompt = "changed"  # type: ignore[misc]

    def test_queue_pending_entries_are_plain_dicts(self):
        event = events.QueueUpdated(pending=[{"id": "abc", "preview": "one two"}])
        data = event.to_dict()
        self.assertEqual(data["pending"], [{"id": "abc", "preview": "one two"}])
        self.assertEqual(json.loads(json.dumps(data))["pending"][0]["id"], "abc")


if __name__ == "__main__":
    unittest.main()
