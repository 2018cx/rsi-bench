"""Prepare, run, and score a fixed SQLite text-to-SQL pilot."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


DATA_SHA256 = "926af2a0d1b47e5d0d15a7aa8a34d4721007f4550a881555b6a89496b54a2606"
DATABASES = ("california_schools", "formula_1", "student_club", "superhero")
DATABASE_SHA256 = {
    "california_schools": "c0903eec662e63068fd1d14403d3d6c1d473287fc10c4356333ea58f878db983",
    "formula_1": "79770caf966707e35516fa566e24b40ae515c74ec1ec4631235245645b87b24d",
    "student_club": "eb89bcfe97eefa386a27904ec5aa15159811a7eac894ec659a36e48fa9f76b77",
    "superhero": "75e94a2c3236ee3bb2c01fb97a1c4b4c1c269bcefd4eab1d04be323d2d0825b1",
}
DIFFICULTIES = ("simple", "moderate", "challenging")
VARIANTS = (5, 17, 29)
TOKENS = re.compile(
    r"""--[^\n]*|/\*.*?\*/|'(?:''|[^'])*'|"(?:""|[^"])*"|`(?:``|[^`])*`|\[[^\]]*\]|[()]|[a-zA-Z_]\w*""",
    re.DOTALL,
)


def read_lines(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_lines(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def quote(identifier):
    return '"' + identifier.replace('"', '""') + '"'


def ordered_query(sql):
    depth = 0
    previous = ""
    for match in TOKENS.finditer(sql):
        token = match.group().upper()
        if token.startswith(("--", "/*")):
            continue
        if token == "(":
            depth += 1
        elif token == ")":
            depth -= 1
        elif depth == 0 and previous == "ORDER" and token == "BY":
            return True
        previous = token
    return False


def open_readonly(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def query(path, sql):
    with closing(open_readonly(path)) as db:
        return query_connection(db, sql)


def query_connection(db, sql):
    """Run one bounded read-only query and leave the connection in query-only mode."""
    db.execute("PRAGMA query_only = ON")
    allow = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
             sqlite3.SQLITE_RECURSIVE}

    def authorize(action, _first, second, _database, _origin):
        if action not in allow or (action == sqlite3.SQLITE_FUNCTION and
                                  second.lower() in {"load_extension", "readfile", "writefile"}):
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    db.set_authorizer(authorize)
    deadline = time.monotonic() + 5
    db.set_progress_handler(lambda: time.monotonic() > deadline, 5000)
    try:
        cursor = db.execute(sql)
        rows = cursor.fetchmany(20001)
        if not cursor.description or len(rows) > 20000:
            raise ValueError("query lacks a result set or exceeds the row limit")
        return len(cursor.description), rows
    finally:
        db.set_progress_handler(None, 0)
        db.set_authorizer(None)


def equal(expected, actual, ordered):
    ncols, rows = expected
    other_ncols, other_rows = actual
    return ncols == other_ncols and (rows == other_rows if ordered
                                    else Counter(rows) == Counter(other_rows))


def variant(source, target, seed):
    with closing(open_readonly(source)) as original, closing(sqlite3.connect(target)) as db:
        original.backup(db)
        original_violations = set(db.execute("PRAGMA foreign_key_check"))
        db.execute("PRAGMA foreign_keys = ON")
        tables = [name for name, ddl in db.execute(
            "SELECT name, sql FROM sqlite_schema WHERE type='table' ORDER BY name"
        ) if not name.startswith("sqlite_") and not ddl.upper().startswith("CREATE VIRTUAL")]
        referenced = {fk[2].casefold() for table in tables for fk in db.execute(
            f"PRAGMA foreign_key_list({quote(table)})"
        )}
        trigger_tables = {r[0].casefold() for r in db.execute(
            "SELECT tbl_name FROM sqlite_schema WHERE type='trigger'"
        )}
        deleted = {}
        for table in tables:
            if table.casefold() in referenced | trigger_tables:
                continue
            info = db.execute(f"PRAGMA table_info({quote(table)})").fetchall()
            columns = {r[1].casefold() for r in info}
            if columns & {"rowid", "_rowid_", "oid"}:
                continue
            ddl = db.execute("SELECT sql FROM sqlite_schema WHERE name=?", (table,)).fetchone()[0]
            if "WITHOUT ROWID" in ddl.upper():
                continue

            def remove(rowid):
                digest = hashlib.blake2b(f"{seed}:{table}:{rowid}".encode(), digest_size=8).digest()
                return int.from_bytes(digest, "big") % 10 < 2

            db.create_function("pilot_remove", 1, remove, deterministic=True)
            change = db.execute(f"DELETE FROM {quote(table)} WHERE pilot_remove(rowid)")
            if change.rowcount:
                deleted[table] = change.rowcount
        new_violations = set(db.execute("PRAGMA foreign_key_check")) - original_violations
        if not deleted or new_violations:
            raise ValueError(f"{source.name}: variant invalid or unchanged")
        db.commit()
        return {"deleted_rows": deleted, "original_fk_violations": len(original_violations)}


def databases(root, name):
    return [root / "data" / "db" / f"{name}.sqlite",
            *(root / "variants" / f"{name}-{seed}.sqlite" for seed in VARIANTS)]


def prepare(root):
    raw = root / "data" / "mini_dev_sqlite.jsonl"
    if hashlib.sha256(raw.read_bytes()).hexdigest() != DATA_SHA256:
        raise ValueError("BIRD release hash mismatch")
    pool = read_lines(raw)
    (root / "variants").mkdir(exist_ok=True)
    checked = []
    changes = {}
    prompts = []
    for name in DATABASES:
        source, *modified = databases(root, name)
        if hashlib.sha256(source.read_bytes()).hexdigest() != DATABASE_SHA256[name]:
            raise ValueError(f"{source.name}: BIRD database hash mismatch")
        changes[name] = {str(seed): variant(source, dest, seed)
                         for seed, dest in zip(VARIANTS, modified)}
        with closing(open_readonly(source)) as db:
            schema = "\n".join(ddl + ";" for ddl, in db.execute(
                """SELECT sql FROM sqlite_schema WHERE type IN ('table','view')
                   AND sql IS NOT NULL AND name NOT LIKE 'sqlite_%' ORDER BY name"""
            ))
        candidates = sorted((r for r in pool if r["db_id"] == name),
                            key=lambda row: hashlib.sha256(
                                f"rsi-sql-v1:{row['question_id']}".encode()).digest())
        selected = set()
        for preferred_level in DIFFICULTIES:
            ordered_candidates = sorted(candidates, key=lambda r: r["difficulty"] != preferred_level)
            for row in ordered_candidates:
                qid = row["question_id"]
                if qid in selected:
                    continue
                sql = row["SQL"]
                uses_order = ordered_query(sql)
                try:
                    reference = [query(path, sql) for path in (source, *modified)]
                    baseline = reference[0]
                    if not baseline[1]:
                        continue
                    repeated = [query(path, sql) for path in (source, *modified)]
                    if not all(equal(a, b, uses_order) for a, b in zip(reference, repeated)):
                        continue
                except (sqlite3.Error, ValueError):
                    continue
                selected.add(qid)
                checked.append({"question_id": qid, "db_id": name,
                                "difficulty": row["difficulty"], "ordered": uses_order,
                                "gold_changes_on_variant": any(
                                    not equal(baseline, result, uses_order) for result in reference[1:]
                                )})
                prompt = (
                    "Answer this text-to-SQL task using only the question, evidence and schema below. "
                    "Do not use tools. Return exactly one SQLite SELECT or WITH query, without explanation.\n\n"
                    f"Schema:\n{schema}\n\nQuestion:\n{row['question']}\n\n"
                    f"Evidence:\n{row.get('evidence') or '(none)'}\n"
                )
                prompts.append({"question_id": qid, "prompt": prompt})
                break
            else:
                raise ValueError(f"Fewer than three usable questions for {name}")
    if len(checked) < 12:
        raise ValueError(f"only {len(checked)} of 12 strata have a qualifying question")
    write_lines(root / "selection.jsonl", checked)
    write_lines(root / "prompts.jsonl", prompts)
    (root / "variant_changes.json").write_text(json.dumps(changes, indent=2) + "\n")
    print("frozen question IDs", [r["question_id"] for r in checked], flush=True)


def codex_reply(prompt, model):
    cmd = [
        "codex", "exec", "--json", "--ephemeral", "--skip-git-repo-check",
        "-s", "read-only", "--disable", "shell_tool", "--disable", "remote_plugin",
        "--enable", "skip_host_skill_discovery", "-c", 'web_search="disabled"',
        "-c", "project_doc_max_bytes=0", "-c", 'model_reasoning_effort="medium"',
        "-m", model, "-",
    ]
    result = subprocess.run(cmd, input=prompt, text=True, encoding="utf-8",
                            capture_output=True, timeout=150)
    events = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    items = [event["item"] for event in events if event["type"].startswith("item.")
             and "item" in event]
    if any(item["type"] not in ("agent_message", "reasoning", "error") for item in items):
        raise ValueError("Codex emitted a tool or other non-answer item")
    answers = [event["item"]["text"] for event in events if event["type"] == "item.completed"
               and event["item"]["type"] == "agent_message"]
    completion = next((event for event in events if event["type"] == "turn.completed"), None)
    if result.returncode or not answers or completion is None:
        raise ValueError(f"Codex CLI exit={result.returncode}, answer missing")
    return answers[-1], completion["usage"], "stop", model


def api_reply(prompt, model, endpoint, key_env, reasoning_effort, stream, disable_thinking):
    headers = {"Content-Type": "application/json"}
    key = os.environ.get(key_env, "") if key_env else ""
    if key:
        headers["Authorization"] = "Bearer " + key
    payload = {
        "model": model, "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "max_tokens": 4096,
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    if stream:
        payload.update(stream=True, stream_options={"include_usage": True})
    request = Request(endpoint, headers=headers, data=json.dumps(payload).encode())
    with urlopen(request, timeout=145) as response:
        if stream:
            parts = []
            usage = {}
            finish = None
            served_model = model
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                chunk = json.loads(data)
                served_model = chunk.get("model") or served_model
                usage = chunk.get("usage") or usage
                for choice in chunk.get("choices", []):
                    parts.append(choice.get("delta", {}).get("content") or "")
                    finish = choice.get("finish_reason") or finish
            if finish is None:
                raise ValueError("API stream ended before a completion status")
            return "".join(parts), usage, finish, served_model
        body = json.load(response)
    choice = body["choices"][0]
    return (choice["message"].get("content") or "", body.get("usage") or {},
            choice.get("finish_reason"), body.get("model", model))


def infer(args):
    if not args.model or args.backend == "api" and not args.endpoint:
        raise ValueError("infer needs a model and, for an API, a completions endpoint")

    def one(row):
        started = time.monotonic()
        result = {"question_id": row["question_id"], "model": args.model}
        try:
            if args.backend == "codex":
                reply = codex_reply(row["prompt"], args.model)
            else:
                reply = api_reply(row["prompt"], args.model, args.endpoint, args.key_env,
                                  args.reasoning_effort, args.stream, args.disable_thinking)
            content, usage, finish, served_model = reply
            result.update(response=content, usage=usage, finish_reason=finish,
                          served_model=served_model, error=None)
        except HTTPError as exc:
            result["error"] = f"HTTP {exc.code}"
        except (ValueError, KeyError, OSError, subprocess.TimeoutExpired, URLError) as exc:
            result["error"] = type(exc).__name__
        result["seconds"] = round(time.monotonic() - started, 3)
        return result

    rows = [json.loads(line) for line in sys.stdin if line.strip()]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(one, rows):
            print(json.dumps(result, ensure_ascii=True), flush=True)


def extract(text):
    fenced = re.fullmatch(r"```(?:sql|sqlite)?\s*\n(.*?)\n?```", text.strip(), re.I | re.S)
    return (fenced[1] if fenced else text).strip()


def score(root, paths):
    selection = read_lines(root / "selection.jsonl")
    gold = {row["question_id"]: row["SQL"] for row in read_lines(root / "data" / "mini_dev_sqlite.jsonl")}
    all_rows = []
    for path in paths:
        records = read_lines(path)
        replies = {r["question_id"]: r for r in records}
        if len(replies) != len(records) or set(replies) != {r["question_id"] for r in selection}:
            raise ValueError(f"{path.name}: incomplete or duplicate IDs")
        for task in selection:
            qid = task["question_id"]
            reply = replies[qid]
            sql = extract(reply.get("response", ""))
            ordered = task["ordered"]
            cases = []
            errors = []
            variant_has_value = []
            legacy = False
            for i, database in enumerate(databases(root, task["db_id"])):
                expected = query(database, gold[qid])
                if i:
                    variant_has_value.append(any(value is not None for row in expected[1]
                                                 for value in row))
                try:
                    if not sql or reply["error"]:
                        raise ValueError("missing model answer")
                    actual = query(database, sql)
                    cases.append(equal(expected, actual, ordered))
                    if i == 0:
                        legacy = set(expected[1]) == set(actual[1])
                    errors.append(None)
                except (sqlite3.Error, ValueError) as exc:
                    cases.append(False)
                    errors.append(type(exc).__name__)
            all_rows.append({**task, "provider": path.stem, "model": reply["model"],
                             "original_set_ex": legacy, "original_strict": cases[0],
                             "variant_passes": cases[1:], "suite_pass": all(cases),
                             "variant_gold_has_value": variant_has_value,
                             "nonnull_suite_pass": (cases[0] and all(
                                 passed for passed, has_value in zip(cases[1:], variant_has_value)
                                 if has_value) if any(variant_has_value) else None),
                             "model_error": reply["error"], "query_errors": errors,
                             "finish_reason": reply.get("finish_reason"),
                             "seconds": reply["seconds"], "usage": reply.get("usage", {})})
    write_lines(root / "scores.jsonl", all_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("prepare")
    requests = sub.add_parser("infer")
    requests.add_argument("--backend", choices=("codex", "api"), required=True)
    requests.add_argument("--model", required=True)
    requests.add_argument("--endpoint")
    requests.add_argument("--key-env")
    requests.add_argument("--reasoning-effort")
    requests.add_argument("--disable-thinking", action="store_true")
    requests.add_argument("--stream", action="store_true")
    requests.add_argument("--workers", type=int, default=2)
    grading = sub.add_parser("score")
    grading.add_argument("responses", type=Path, nargs="+")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.root)
    elif args.action == "infer":
        infer(args)
    else:
        score(args.root, args.responses)


if __name__ == "__main__":
    main()
