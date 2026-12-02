import sqlite3
from contextlib import closing
import json
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from pathlib import Path

from pilot import codex_reply, equal, extract, ordered_query, query, variant


class SQLitePilotTest(unittest.TestCase):
    def test_extra_snapshot_distinguishes_queries(self):
        with TemporaryDirectory() as temp:
            base, changed = (Path(temp) / name for name in ("base.sqlite", "changed.sqlite"))
            for index, path in enumerate((base, changed)):
                with closing(sqlite3.connect(path)) as db, db:
                    db.execute("CREATE TABLE orders (status TEXT NOT NULL)")
                    db.executemany("INSERT INTO orders VALUES (?)",
                                   [("shipped",)] * 2 + [("pending",)] * index)
            gold = "SELECT count(*) FROM orders WHERE status = 'shipped'"
            prediction = "SELECT count(*) FROM orders"
            self.assertTrue(equal(query(base, gold), query(base, prediction), False))
            self.assertFalse(equal(query(changed, gold), query(changed, prediction), False))
            with self.assertRaises(sqlite3.DatabaseError):
                query(base, "UPDATE orders SET status = 'pending'")

    def test_comparator_keeps_duplicates_and_requested_order(self):
        repeated = 1, [(1,), (1,), (2,)]
        reordered = 1, [(1,), (2,), (1,)]
        distinct = 1, [(1,), (2,)]
        self.assertTrue(equal(repeated, reordered, False))
        self.assertFalse(equal(repeated, reordered, True))
        self.assertFalse(equal(repeated, distinct, False))
        self.assertTrue(ordered_query("SELECT * FROM x ORDER /* comment */ BY id"))
        self.assertFalse(ordered_query("SELECT * FROM (SELECT * FROM x ORDER BY id)"))
        self.assertEqual(extract("```sql\nSELECT 1;\n```"), "SELECT 1;")

    def test_variants_leave_referenced_tables_intact(self):
        with TemporaryDirectory() as temp:
            source, altered = (Path(temp) / name for name in ("base.sqlite", "variant.sqlite"))
            with closing(sqlite3.connect(source)) as db, db:
                db.executescript("""
                    CREATE TABLE parent (id INTEGER PRIMARY KEY);
                    CREATE TABLE child (id INTEGER PRIMARY KEY, parent_id INTEGER REFERENCES parent(id));
                    INSERT INTO parent VALUES (1);
                """)
                db.executemany("INSERT INTO child VALUES (?, 1)", [(i,) for i in range(100)])
            summary = variant(source, altered, 5)
            self.assertGreater(summary["deleted_rows"]["child"], 0)
            self.assertNotIn("parent", summary["deleted_rows"])
            self.assertEqual(query(altered, "SELECT id FROM parent"), (1, [(1,)]))
            self.assertEqual(query(source, "SELECT COUNT(*) FROM child"), (1, [(100,)]))

    def test_codex_diagnostic_event_does_not_mask_valid_completion(self):
        events = [
            {"type": "item.completed", "item": {"type": "error"}},
            {"type": "item.completed", "item": {"type": "agent_message", "text": "SELECT 1"}},
            {"type": "turn.completed", "usage": {"output_tokens": 3}},
        ]
        with patch("pilot.subprocess.run", return_value=CompletedProcess(
                [], 0, stdout="\n".join(map(json.dumps, events)))):
            self.assertEqual(codex_reply("prompt", "model")[0], "SELECT 1")
        events.insert(1, {"type": "item.started", "item": {"type": "command_execution"}})
        with patch("pilot.subprocess.run", return_value=CompletedProcess(
                [], 0, stdout="\n".join(map(json.dumps, events)))):
            with self.assertRaisesRegex(ValueError, "tool"):
                codex_reply("prompt", "model")


if __name__ == "__main__":
    unittest.main()
