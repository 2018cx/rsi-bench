"""Run the shared G0/G1 and the controlled adaptive/frozen SQLite evolutions."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
from random import Random
import re
import sqlite3
import sys
import time
from urllib.error import HTTPError, URLError

from experiments.sql_meta_rsi import tasks
from experiments.sql_pilot import pilot
from src.metrics import score_task


MODELS = {
    "qwen": "Qwen3.8-Flash-Next",
    "deepseek": "deepseek-v4.1-flash-1017-h20",
    "codex": "gpt-6.2-sol",
}
LADDER = ("qwen", "deepseek")
ARMS = ("adaptive", "frozen")
P0 = {
    "weights": {"rename": 1, "distractor": 1, "combined": 1},
    "rename_scope": "both",
    "rename_columns": 1,
    "decoy_keep": 55,
    "distractor_style": "sample",
}
GENERATIONS = 3
SLOTS = 2
ATTEMPTS = 6
RNG_SEED = 271803


def put(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def get(path):
    return json.loads(path.read_text(encoding="utf-8"))


def expected(task):
    return [pilot.query(Path(p), task["reference_sql"]) for p in task["paths"]]


def score(task, content):
    return tasks.check_answer(list(map(Path, task["paths"])), expected(task),
                              content, task["ordered"])


def seeded(*items):
    return Random(int(tasks.digest(repr((RNG_SEED, items)))[:16], 16))


def preflight(root, data):
    path = root / "manifest.json"
    manifest = {
        "rng_seed": RNG_SEED, "generations": GENERATIONS, "slots_per_lineage": SLOTS,
        "attempts_per_slot": ATTEMPTS, "models": MODELS, "p0": P0,
        "sqlite": sqlite3.sqlite_version,
        "source_manifest_sha256": hashlib.sha256((data / "data/manifest.json").read_bytes()).hexdigest(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "tasks_sha256": hashlib.sha256(Path(tasks.__file__).read_bytes()).hexdigest(),
        "pilot_sha256": hashlib.sha256(Path(pilot.__file__).read_bytes()).hexdigest(),
    }
    if path.exists() and get(path) != manifest:
        raise RuntimeError("Resume configuration differs from the original manifest")
    if not path.exists():
        put(path, manifest)
    if not (root / "g0.json").exists():
        put(root / "g0.json", list(tasks.seed_tasks(data)))
    return get(root / "g0.json")


def api(role, prompt):
    return pilot.api_reply(
        prompt, MODELS[role], os.environ[f"SQL_RSI_{role.upper()}_URL"], "SQL_RSI_API_KEY",
        reasoning_effort="none" if role == "deepseek" else None,
        stream=role == "deepseek", disable_thinking=role == "qwen",
    )


def retry_api(role, prompt):
    for attempt in range(3):
        started = time.monotonic()
        try:
            text, usage, finish, served = api(role, prompt)
            return {"response": text, "usage": usage, "finish": finish, "served_model": served,
                    "seconds": round(time.monotonic() - started, 3), "transport_attempts": attempt + 1}
        except (HTTPError, URLError, TimeoutError, ValueError, KeyError) as error:
            if isinstance(error, HTTPError) and error.code in (400, 401, 403, 404):
                raise RuntimeError(f"{role}: HTTP {error.code}") from None
            if attempt == 2:
                raise RuntimeError(f"{role}: {type(error).__name__}") from None
            time.sleep(2 ** attempt)


def ladder(root, candidates):
    unique = {task["id"]: task for task in candidates}

    def one(role, task):
        path = root / "responses" / role / f"{task['id']}.json"
        if path.exists():
            return
        result = retry_api(role, task["prompt"])
        put(path, {"id": task["id"], "role": role, "status": score(task, result["response"]), **result})

    with ThreadPoolExecutor(max_workers=16) as pool:
        jobs = [pool.submit(one, role, task) for task in unique.values() for role in LADDER]
        for job in jobs:
            job.result()


def results(root, task, roles):
    return {role: get(root / "responses" / role / f"{task['id']}.json")["status"] for role in roles}


def candidates(root, parents, book, generation, arm):
    path = root / f"{arm}-g{generation}-candidates.json"
    if path.exists():
        return get(path)
    proposals = []
    for parent in parents:
        source = [Path(path).read_bytes() for path in parent["paths"]]
        parent_result = expected(parent)
        with closing(sqlite3.connect(":memory:")) as db:
            db.deserialize(source[0])
            usage = tasks.read_set(db, parent["reference_sql"], parent["distractors"])
        used = set()
        for slot in range(SLOTS):
            rng = seeded(parent["qid"], generation, slot)
            available = [operator for operator in tasks.OPERATORS if operator not in used]
            operator = rng.choices(available, weights=[book["weights"][op] for op in available])[0]
            used.add(operator)
            attempts = []
            built = None
            seen = set()
            for _ in range(ATTEMPTS):
                change = None
                try:
                    change = tasks.proposal(usage, rng, operator, book, generation)
                    if repr(change) in seen:
                        attempts.append({"change": change, "reject": "duplicate operator proposal"})
                        continue
                    seen.add(repr(change))
                    built = tasks.build_candidate(parent, source, parent_result, change,
                                                  operator, generation, root / "databases")
                    attempts.append({"change": change, "reject": None})
                    break
                except (tasks.Rejected, sqlite3.Error) as error:
                    attempts.append({"change": change, "reject": str(error)})
            proposals.append({"qid": parent["qid"], "slot": slot, "operator": operator,
                              "attempts": attempts, "task": built})
        print(f"{arm} G{generation}: built lineage {parent['qid']}", flush=True)
    put(path, proposals)
    return proposals


def select(root, parents, proposals):
    eligible = defaultdict(list)
    parent_by_id = {task["qid"]: task for task in parents}
    for entry in proposals:
        task = entry["task"]
        if task is None:
            continue
        observed = results(root, task, LADDER)
        parent = parent_by_id[task["qid"]]
        # A deterministic candidate is always faithful after the reference-equivalence gate.
        metrics = score_task(observed["qwen"] == "pass", observed["deepseek"] == "pass", 1.0, 0.0)
        entry.update(outcomes=observed, fitness=metrics.fitness, slope=metrics.slope)
        eligible[parent["qid"]].append((entry["fitness"], -entry["slot"], task))
    return [max(eligible[p["qid"]])[2] if eligible[p["qid"]] else p for p in parents]


def telemetry(proposals, selected):
    chosen = {task["id"] for task in selected}
    buckets = defaultdict(list)
    for entry in proposals:
        buckets[entry["operator"]].append(entry)
    summary = {}
    for operator in tasks.OPERATORS:
        entries = buckets[operator]
        accepted = [entry for entry in entries if entry["task"]]
        summary[operator] = {
            "slots": len(entries), "gate_pass": len(accepted),
            "gate_rejects": dict(Counter(attempt["reject"] for entry in entries
                                       for attempt in entry["attempts"] if attempt["reject"])),
            "chosen": sum(entry["task"]["id"] in chosen for entry in accepted),
            "ladder_outcomes": {role: dict(Counter(entry["outcomes"][role] for entry in accepted))
                                for role in LADDER},
            "separates_in_intended_direction": sum(entry["slope"] > 0 for entry in accepted),
            "inverse_separation": sum(entry["slope"] < 0 for entry in accepted),
        }
    return summary


def validate_book(value):
    if not isinstance(value, dict) or set(value) != {*P0, "rationale"}:
        raise ValueError("missing or extra playbook fields")
    weights = value["weights"]
    if not isinstance(weights, dict) or set(weights) != set(tasks.OPERATORS):
        raise ValueError("invalid operators")
    if any(type(weight) is not int or not 1 <= weight <= 5 for weight in weights.values()):
        raise ValueError("weights must be integers 1–5")
    if value["rename_scope"] not in ("table", "column", "both"):
        raise ValueError("invalid rename scope")
    if type(value["rename_columns"]) is not int or not 1 <= value["rename_columns"] <= 3:
        raise ValueError("rename_columns must be 1–3")
    if type(value["decoy_keep"]) is not int or not 25 <= value["decoy_keep"] <= 85:
        raise ValueError("decoy_keep must be 25–85")
    if value["distractor_style"] not in tasks.STYLES:
        raise ValueError("invalid distractor style")
    if not isinstance(value["rationale"], str) or not value["rationale"].strip():
        raise ValueError("missing rationale")
    return value


def rewrite(root, book, stats, arm, generation):
    path = root / f"{arm}-g{generation}-rewrite.json"
    if path.exists():
        return get(path)["proposal"]
    instruction = (
        "You are the Meta-Evolver for a controlled text-to-SQL benchmark. Rewrite the structured "
        "task-generation playbook for the next generation. Optimize for DeepSeek passing tasks Qwen "
        "fails, while keeping a high executable gate yield and retaining all three operators. "
        "The ladder failure categories report execution diagnostics; result_mismatch can include "
        "wrong joins, values, or sources and does not uniquely identify a root cause. A lower "
        "decoy_keep makes the synthetic table smaller and may create degenerate distractors. "
        "Only propose changes supported by the observed aggregate telemetry. Keep the current "
        "configuration where the evidence is weak. Give brief evidence-based rationale. "
        "Return only JSON, with the same keys as the current playbook plus rationale (string). "
        "weights keys rename,distractor,combined: integers 1–5; rename_scope: table,column,both; "
        "rename_columns: integer 1–3; decoy_keep: integer 25–85; distractor_style: sample,forecast,staging. "
        "Generation budget and score rules are fixed.\n\n"
        + json.dumps({"current_playbook": book, "telemetry": stats}, ensure_ascii=False)
    )
    tries = []
    for _ in range(3):
        response = retry_api("deepseek", instruction)
        tries.append(response)
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", response["response"].strip(), flags=re.I)
        try:
            chosen = validate_book(json.loads(text))
        except (ValueError, TypeError) as error:
            instruction += f"\nThe previous reply was invalid ({error}). Return the requested object."
            continue
        proposal = {key: chosen[key] for key in P0}
        put(path, {"proposal": proposal, "rationale": chosen["rationale"], "attempts": tries,
                   "applied": arm == "adaptive"})
        return proposal
    put(root / f"{arm}-g{generation}-rewrite-error.json", tries)
    raise RuntimeError(f"{arm} G{generation}: no valid meta-playbook")


def run(root, data):
    g0 = preflight(root, data)
    ladder(root, g0)
    prior = dict.fromkeys(ARMS, g0)
    book = dict.fromkeys(ARMS, P0)
    for generation in range(1, GENERATIONS + 1):
        pending = {}
        for arm in ARMS:
            if generation == 1 and arm == "frozen":
                pending[arm] = pending["adaptive"]
            else:
                pending[arm] = candidates(root, prior[arm], book[arm], generation, arm)
        ladder(root, [entry["task"] for proposals in pending.values()
                      for entry in proposals if entry["task"]])
        for arm in ARMS:
            selection = select(root, prior[arm], pending[arm])
            stats = telemetry(pending[arm], selection)
            put(root / f"{arm}-g{generation}.json", {
                "selected": selection, "telemetry": stats, "playbook": book[arm],
                "candidates": pending[arm],
            })
            prior[arm] = selection
            print(f"{arm} G{generation}: selected {len(selection)} with {sum(s['gate_pass'] for s in stats.values())} "
                  f"valid candidates out of {SLOTS * len(selection)} slots", flush=True)
        if generation < GENERATIONS:
            # G1 telemetry and P0 are identical, so share the counterfactual proposal.
            for arm in ARMS:
                if generation == 1 and arm == "frozen":
                    shadow = get(root / "adaptive-g1-rewrite.json")
                    put(root / "frozen-g1-rewrite.json", {**shadow, "applied": False, "shared": True})
                    continue
                stats = get(root / f"{arm}-g{generation}.json")["telemetry"]
                updated = rewrite(root, book[arm], stats, arm, generation)
                if arm == "adaptive":
                    book[arm] = updated
    put(root / "complete.json", {"arms": ARMS, "generations": GENERATIONS})


def showcases(root):
    store = {task["id"]: task for task in get(root / "g0.json")}
    for generation in range(1, GENERATIONS + 1):
        for arm in ARMS:
            path = root / f"{arm}-g{generation}.json"
            if path.exists():
                store.update({task["id"]: task for task in get(path)["selected"]})
    return store


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run", "heldout-queue", "heldout-import"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--key-stdin", action="store_true")
    args = parser.parse_args()
    if args.mode in ("prepare", "run") and args.data is None:
        parser.error("--data is required to prepare or run")
    root = args.root.resolve()
    if args.key_stdin:
        os.environ["SQL_RSI_API_KEY"] = sys.stdin.readline().strip()
    if args.mode == "prepare":
        initial = preflight(root, args.data.resolve())
        print(len(initial), "seed tasks frozen")
    elif args.mode == "run":
        run(root, args.data.resolve())
    elif args.mode == "heldout-queue":
        for task_id, task in showcases(root).items():
            if not (root / "responses" / "codex" / f"{task_id}.json").exists():
                print(json.dumps({"id": task_id, "prompt": task["prompt"]}, ensure_ascii=True))
    else:
        selected = showcases(root)
        for line in sys.stdin:
            answer = json.loads(line)
            task = selected[answer["id"]]
            output = root / "responses" / "codex" / f"{task['id']}.json"
            if not output.exists():
                put(output, {**answer, "role": "codex", "status": score(task, answer["response"])})


if __name__ == "__main__":
    main()
