"""Deterministic SQLite descendants and executable verifier for SQL Meta-RSI."""

from collections import defaultdict
from contextlib import closing, ExitStack
import hashlib
from pathlib import Path
import re
import sqlite3

from experiments.sql_pilot import pilot


OPERATORS = ("rename", "distractor", "combined")
STYLES = ("sample", "forecast", "staging")
FIXTURE = "__sql_rsi_reference"
VIEW_PREFIX = f"CREATE VIEW {FIXTURE} AS "
TAG = {
    "sample": "Synthetic sample rows for testing; excludes complete operational records.",
    "forecast": "Synthetic projections; contains estimates rather than observed records.",
    "staging": "Synthetic staging rows used to check data imports; excludes verified records.",
}


class Rejected(ValueError):
    pass


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def nondegenerate(result):
    return any(any(value is not None for value in row) for row in result[1])


def prompt_from_db(db, task):
    notes = task["distractors"]
    schema = "\n".join(
        (f"-- {notes[name]}\n" if name in notes else "") + ddl + ";"
        for name, ddl in db.execute(
            "SELECT name, sql FROM sqlite_schema WHERE type IN ('table', 'view') "
            "AND sql IS NOT NULL AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
    )
    return (
        "Answer this text-to-SQL task using only the question, evidence and schema below. "
        "Do not use tools. Return exactly one SQLite SELECT or WITH query, without explanation."
        f"\n\nSchema:\n{schema}\n\nQuestion:\n{task['question']}\n\n"
        f"Evidence:\n{task['evidence'] or '(none)'}\n"
    )


def read_set(db, sql, excluded):
    columns = defaultdict(set)

    def authorize(action, table, column, database, _origin):
        if action == sqlite3.SQLITE_READ and database == "main" and table not in excluded:
            if table.casefold() != "sqlite_master":
                columns[table].add(column)
        return sqlite3.SQLITE_OK

    db.set_authorizer(authorize)
    try:
        db.execute("EXPLAIN QUERY PLAN " + sql).fetchall()
    finally:
        db.set_authorizer(None)
    tables = {name for name, in db.execute("SELECT name FROM sqlite_schema WHERE type='table'")}
    return {name: sorted(c for c in names if c)
            for name, names in sorted(columns.items()) if name in tables}


def reference(db):
    (ddl,) = db.execute("SELECT sql FROM sqlite_schema WHERE name=?", (FIXTURE,)).fetchone()
    if not ddl.startswith(VIEW_PREFIX):
        raise Rejected("unexpected reference-view format")
    return ddl.removeprefix(VIEW_PREFIX)


def rename_table(db, old, new):
    db.execute(f"ALTER TABLE {pilot.quote(old)} RENAME TO {pilot.quote(new)}")


def renamed_ident(name, generation, prefix):
    stem = re.sub(r"^(?:actual|recorded)_|_r[123]$", "", name)
    return f"{prefix}_{stem}_r{generation}"


def transform(db, parent, change):
    db.execute(VIEW_PREFIX + parent["reference_sql"].rstrip().rstrip(";"))
    old = change["table"]
    table = change["renamed_table"] or old
    if table != old:
        rename_table(db, old, table)
    for before, after in change["columns"].items():
        db.execute(f"ALTER TABLE {pilot.quote(table)} RENAME COLUMN "
                   f"{pilot.quote(before)} TO {pilot.quote(after)}")
    gold = reference(db)
    decoy_sql = None
    if change["decoy"]:
        decoy = change["decoy"]
        db.execute("SAVEPOINT decoy")
        try:
            rename_table(db, table, decoy)
            decoy_sql = reference(db)
        finally:
            db.execute("ROLLBACK TO decoy")
            db.execute("RELEASE decoy")
        # Use stable rowids to sample without shifting values or altering the real tables.
        # CREATE TABLE AS avoids rerouting foreign keys to synthetic data.
        db.execute(f"CREATE TABLE {pilot.quote(decoy)} AS SELECT * FROM {pilot.quote(table)} "
                   "WHERE ((rowid % 100 * 37 + ?) % 100 + 100) % 100 < ?",
                   (change["salt"], change["decoy_keep"]))
        if not db.execute(f"SELECT 1 FROM {pilot.quote(decoy)} LIMIT 1").fetchone():
            raise Rejected("empty distractor table")
    db.execute(f"DROP VIEW {FIXTURE}")
    return gold, decoy_sql


def proposal(usage, rng, operator, book, generation):
    if not usage:
        raise Rejected("no data table in reference")
    names = list(usage)
    table = rng.choice(names)
    chosen = rng.sample(usage[table], min(book["rename_columns"], len(usage[table])))
    style = book["distractor_style"]
    operator_has_rename = operator in ("rename", "combined")
    rename_scope = book["rename_scope"]
    rename_t = operator_has_rename and (rename_scope != "column" or not chosen)
    rename_c = operator_has_rename and rename_scope != "table"
    decoy = None
    if operator != "rename":
        decoy = f"{style}_{renamed_ident(table, generation, 'records')}"
    return {
        "table": table,
        "renamed_table": renamed_ident(table, generation, "actual") if rename_t else None,
        "columns": {name: renamed_ident(name, generation, "recorded") for name in chosen}
        if rename_c else {},
        "decoy": decoy, "distractor_style": style if decoy else None,
        "decoy_keep": book["decoy_keep"] if decoy else None,
        "salt": rng.randrange(100) if decoy else None,
    }


def check_answer(snapshots, expected, text, ordered):
    sql = pilot.extract(text)
    if not re.match(r"^\s*(SELECT|WITH)\b", sql, flags=re.I):
        return "format"
    try:
        actual = [pilot.query_connection(s, sql) if isinstance(s, sqlite3.Connection)
                  else pilot.query(s, sql) for s in snapshots]
    except sqlite3.Error as error:
        message = str(error).lower()
        if message.startswith("no such table"):
            return "unknown_table"
        if message.startswith(("no such column", "ambiguous column")):
            return "column_binding"
        return "sql_error"
    except ValueError:
        return "result_limit"
    if all(pilot.equal(a, b, ordered) for a, b in zip(expected, actual, strict=True)):
        return "pass"
    if pilot.equal(expected[0], actual[0], ordered):
        return "counterfactual_mismatch"
    return "result_mismatch"


def seed_tasks(data):
    by_id = {row["question_id"]: row for row in pilot.read_lines(data / "data/mini_dev_sqlite.jsonl")}
    for entry in pilot.read_lines(data / "selection.jsonl"):
        row = by_id[entry["question_id"]]
        qid = row["question_id"]
        sql = row["SQL"]
        # The two BIRD questions ask for a set of rows and give no output ordering.
        # Preserve order only when the question explicitly requests it or it is a one-row result.
        ordered = entry["ordered"] and qid not in (266, 338)
        paths = pilot.databases(data, row["db_id"])
        expected = pilot.query(paths[0], sql)
        if not nondegenerate(expected):
            raise Rejected(f"degenerate original reference for {qid}")
        eligible = [p for p in paths[1:]
                    if nondegenerate(pilot.query(p, sql))]
        if not eligible:
            raise Rejected(f"no informative alternate snapshot for {qid}")
        # Pre-registered order from the pilot. Prefer informative variants with changed results.
        alternate = next((path for path in eligible
                          if not pilot.equal(expected, pilot.query(path, sql), ordered)), eligible[0])
        task = {
            "qid": qid, "db": row["db_id"], "difficulty": row["difficulty"],
            "id": f"seed-{qid}", "parent_id": None, "generation": 0,
            "operator": None, "change": None, "question": row["question"],
            "evidence": row.get("evidence", ""), "reference_sql": sql, "ordered": ordered,
            "distractors": {}, "paths": [str(paths[0]), str(alternate)],
        }
        with closing(pilot.open_readonly(paths[0])) as db:
            task["prompt"] = prompt_from_db(db, task)
        yield task


def build_candidate(parent, source_bytes, expected, change, operator, generation, output):
    key = digest(repr((parent["id"], operator, change)))[:20]
    destination = output / key
    paths = [destination / "original.sqlite", destination / "contrast.sqlite"]
    decoy = change["decoy"]
    rename = change["renamed_table"]
    candidate = {
        **parent,
        "id": key, "parent_id": parent["id"], "generation": generation,
        "operator": operator, "change": change, "paths": list(map(str, paths)),
        "distractors": {**parent["distractors"], **({decoy: TAG[change["distractor_style"]]} if decoy else {})},
    }
    with ExitStack() as stack:
        dbs = []
        golds = []
        decoys = []
        for source in source_bytes:
            db = stack.enter_context(closing(sqlite3.connect(":memory:")))
            db.deserialize(source)
            before = set(db.execute("PRAGMA foreign_key_check"))
            db.execute("PRAGMA foreign_keys = ON")
            gold, decoy_sql = transform(db, parent, change)
            after = {(change["table"] if t == rename else t, rowid,
                      change["table"] if p == rename else p, key_id)
                     for t, rowid, p, key_id in db.execute("PRAGMA foreign_key_check")}
            if before != after:
                raise Rejected("foreign-key relationships changed")
            db.commit()
            dbs.append(db)
            golds.append(gold)
            decoys.append(decoy_sql)
        if golds[0] != golds[1] or decoys[0] != decoys[1]:
            raise Rejected("rewritten query differs between database snapshots")
        candidate["reference_sql"] = golds[0]
        ordered = candidate["ordered"]
        if any(not nondegenerate(result) for result in expected):
            raise Rejected("uninformative gold answer")
        # Reference and solver replies use the same bounded execution and extraction.
        if check_answer(dbs, expected, f"```sql\n{golds[0]}\n```", ordered) != "pass":
            raise Rejected("reference altered the answer")
        if check_answer(dbs, expected, golds[0], ordered) != "pass":
            raise Rejected("reference not repeatable")
        if decoy:
            wrong = [pilot.query_connection(db, decoys[0]) for db in dbs]
            different = any(nondegenerate(b) and not pilot.equal(a, b, ordered)
                            for a, b in zip(expected, wrong, strict=True))
            if not different or check_answer(dbs, expected, decoys[0], ordered) == "pass":
                raise Rejected("distractor did not produce a meaningful wrong answer")
        if (rename or change["columns"]) and check_answer(
            dbs, expected, parent["reference_sql"], ordered
        ) == "pass":
            raise Rejected("reference survives rename unchanged")
        candidate["prompt"] = prompt_from_db(dbs[0], candidate)
        destination.mkdir(parents=True, exist_ok=True)
        for path, db in zip(paths, dbs, strict=True):
            tmp = path.with_suffix(".part")
            tmp.write_bytes(db.serialize())
            tmp.replace(path)
    return candidate
