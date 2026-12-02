from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest

from experiments.sql_meta_rsi import run, tasks
from experiments.sql_pilot import pilot


class SqlMetaRsiTest(unittest.TestCase):
    def test_combined_descendant_preserves_both_answers(self):
        parent = {
            "id": "seed-1", "reference_sql": "SELECT COUNT(*) FROM receipts WHERE amount > 0",
            "ordered": False, "question": "How many receipts are positive?",
            "evidence": "", "distractors": {},
        }
        inputs = []
        expected = []
        for length in (5, 6):
            with closing(sqlite3.connect(":memory:")) as db:
                db.executescript("CREATE TABLE receipts (id INTEGER PRIMARY KEY, amount INTEGER);"
                                 "CREATE TABLE links (receipt_id INTEGER REFERENCES receipts(id));"
                                 "INSERT INTO links VALUES (1);")
                db.executemany("INSERT INTO receipts VALUES (?, ?)", [(i, i) for i in range(1, length + 1)])
                db.commit()
                inputs.append(db.serialize())
                expected.append(pilot.query_connection(db, parent["reference_sql"]))
        change = {
            "table": "receipts", "renamed_table": "actual_receipts",
            "columns": {"amount": "recorded_amount"}, "decoy": "sample_receipts",
            "distractor_style": "sample", "decoy_keep": 50, "salt": 0,
        }
        with tempfile.TemporaryDirectory() as tmp:
            candidate = tasks.build_candidate(parent, inputs, expected, change, "combined", 1, Path(tmp))
            paths = list(map(Path, candidate["paths"]))
            self.assertEqual(tasks.check_answer(paths, expected, candidate["reference_sql"], False), "pass")
            self.assertEqual(tasks.check_answer(paths, expected, parent["reference_sql"], False), "unknown_table")
            self.assertEqual(tasks.check_answer(paths, expected, "SELECT COUNT(*) FROM sample_receipts", False),
                             "result_mismatch")
            self.assertIn('REFERENCES "actual_receipts"', candidate["prompt"])
            self.assertIn(tasks.TAG["sample"], candidate["prompt"])

    def test_playbook_update_remains_within_fixed_operator_space(self):
        proposal = {**run.P0, "rationale": "Combined generated more valid tasks"}
        self.assertEqual(run.validate_book(proposal), proposal)
        with self.assertRaises(ValueError):
            run.validate_book({**proposal, "weights": {**proposal["weights"], "combined": 0}})
        with self.assertRaises(ValueError):
            run.validate_book({**proposal, "decoy_keep": True})
        with self.assertRaises(ValueError):
            run.validate_book({**proposal, "candidate_budget": 30})


if __name__ == "__main__":
    unittest.main()
