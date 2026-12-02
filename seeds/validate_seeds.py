#!/usr/bin/env python3
"""Standalone validator for RSI-Bench G0 seed tasks (SPEC.md Sections 3 & 4)."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

SEEDS_PATH = Path(__file__).resolve().parent / "seeds_g0.json"

VALID_TRACKS = ("code", "math", "logic", "agent_ops")
ALLOWED_IMPORTS = frozenset(
    {
        "math",
        "fractions",
        "json",
        "re",
        "itertools",
        "collections",
        "heapq",
        "bisect",
        "functools",
        "decimal",
        "random",
        "typing",
        "ast",
        "copy",
        "statistics",
        "datetime",
    }
)
FORBIDDEN_IMPORTS = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "socket",
        "urllib",
        "http",
        "shutil",
        "pathlib",
        "ctypes",
        "importlib",
        "builtins",
        "io",
        "pickle",
        "marshal",
        "multiprocessing",
        "threading",
        "signal",
        "tempfile",
        "glob",
        "inspect",
        "runpy",
        "pty",
        "fcntl",
        "resource",
    }
)
FORBIDDEN_CALLS = frozenset({"open", "eval", "__import__", "compile", "breakpoint", "input"})
TRIVIAL_INPUTS = ("", "0", "{}", "pass")
EXEC_TIMEOUT_SEC = 5


def static_safety_check(code: str, *, allow_exec: bool, require_verify_def: bool) -> list[str]:
    """Check Python code with AST for forbidden imports, dangerous calls, and syntax."""
    errors: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"SyntaxError: {exc}"]

    has_verify = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "verify":
            has_verify = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS or root not in ALLOWED_IMPORTS:
                    errors.append(f"Disallowed import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module is None:
                errors.append("Relative import is not allowed")
            else:
                root = node.module.split(".")[0]
                if root in FORBIDDEN_IMPORTS or root not in ALLOWED_IMPORTS:
                    errors.append(f"Disallowed from-import: {node.module}")
        elif isinstance(node, ast.Call):
            func_name: str | None = None
            if isinstance(node.func, ast.Name):
                func_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                func_name = node.func.attr
            if func_name in FORBIDDEN_CALLS:
                errors.append(f"Forbidden call: {func_name}")
            if func_name == "exec" and not allow_exec:
                errors.append("Forbidden call: exec (only allowed in code-track verifier_code)")

    if require_verify_def and not has_verify:
        errors.append("verifier_code must define top-level function verify(candidate: str) -> tuple[bool, str]")

    return errors


def run_verify_in_subprocess(verifier_code: str, candidate: str) -> tuple[bool, str, str | None]:
    """Execute verifier_code's verify(candidate) in an isolated subprocess.

    Returns (passed, reason, error_message_if_crash).
    """
    harness = """
import json, sys

payload = json.loads(sys.stdin.read())
verifier_code = payload["verifier_code"]
candidate = payload["candidate"]

ns = {}
exec(verifier_code, ns)
verify_fn = ns.get("verify")
if not callable(verify_fn):
    print(json.dumps({"error": "verify is not callable"}))
    sys.exit(0)

res = verify_fn(candidate)
if not (isinstance(res, tuple) and len(res) == 2 and isinstance(res[0], bool) and isinstance(res[1], str)):
    print(json.dumps({"error": f"verify() returned invalid type: {type(res).__name__} {res!r}"}))
    sys.exit(0)

print(json.dumps({"ok": res[0], "reason": res[1]}))
"""
    payload = json.dumps({"verifier_code": verifier_code, "candidate": candidate})
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", harness],
            input=payload,
            text=True,
            capture_output=True,
            timeout=EXEC_TIMEOUT_SEC,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return (False, "", f"verify() timed out after {EXEC_TIMEOUT_SEC}s")

    if proc.returncode != 0:
        return (False, "", f"Subprocess exited {proc.returncode}: {proc.stderr.strip()}")

    stdout = proc.stdout.strip()
    if not stdout:
        return (False, "", f"Empty output from verifier harness; stderr={proc.stderr.strip()}")
    try:
        data = json.loads(stdout.splitlines()[-1])
    except json.JSONDecodeError as exc:
        return (False, "", f"Non-JSON harness output: {stdout!r} ({exc})")

    if "error" in data:
        return (False, "", data["error"])
    return (bool(data["ok"]), str(data["reason"]), None)


def run_solver_in_subprocess(solver_code: str) -> tuple[str | None, str | None]:
    """Run reference_solver_code in an isolated subprocess and return (stdout, error)."""
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", solver_code],
            text=True,
            capture_output=True,
            timeout=EXEC_TIMEOUT_SEC,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return (None, f"reference_solver_code timed out after {EXEC_TIMEOUT_SEC}s")

    if proc.returncode != 0:
        return (None, f"reference_solver_code exited {proc.returncode}: {proc.stderr.strip()}")

    return (proc.stdout.strip(), None)


def validate_task(task: dict[str, Any]) -> list[str]:
    """Validate a single task object against SPEC.md Sections 3 & 4."""
    errors: list[str] = []
    required_keys = [
        "task_id",
        "seed_id",
        "track",
        "generation",
        "arm",
        "parent_id",
        "operator_used",
        "capability_tag",
        "capability_invariants",
        "prompt",
        "response_format",
        "reference_solution",
        "reference_solver_code",
        "verifier_code",
        "decoy_wrong_answers",
    ]
    for key in required_keys:
        if key not in task:
            errors.append(f"Missing required field: {key}")
    if errors:
        return errors

    track = task["track"]
    if track not in VALID_TRACKS:
        errors.append(f"Invalid track: {track!r}")

    if task["generation"] != 0:
        errors.append(f"Expected generation == 0 for G0 seed, got {task['generation']!r}")
    if task["arm"] != "seed":
        errors.append(f"Expected arm == 'seed', got {task['arm']!r}")
    if task["parent_id"] is not None:
        errors.append(f"Expected parent_id is None, got {task['parent_id']!r}")
    if task["operator_used"] != "seed":
        errors.append(f"Expected operator_used == 'seed', got {task['operator_used']!r}")
    if task["task_id"] != f"{task['seed_id']}_g0":
        errors.append(f"task_id {task['task_id']!r} does not match '{task['seed_id']}_g0'")

    expected_fmt = "python_code" if track == "code" else "json_answer"
    if task["response_format"] != expected_fmt:
        errors.append(f"Expected response_format == {expected_fmt!r}, got {task['response_format']!r}")

    for str_field in ("task_id", "seed_id", "capability_tag", "prompt", "reference_solution", "verifier_code"):
        val = task[str_field]
        if not isinstance(val, str) or not val.strip():
            errors.append(f"Field {str_field!r} must be a non-empty string")

    invariants = task["capability_invariants"]
    if not isinstance(invariants, list) or len(invariants) < 2 or not all(isinstance(x, str) and x.strip() for x in invariants):
        errors.append("capability_invariants must be a list of at least 2 non-empty strings")

    decoys = task["decoy_wrong_answers"]
    if not isinstance(decoys, list) or len(decoys) < 2 or not all(isinstance(x, str) and x.strip() for x in decoys):
        errors.append("decoy_wrong_answers must be a list of at least 2 non-empty strings")

    solver_code = task["reference_solver_code"]
    if not isinstance(solver_code, str):
        errors.append("reference_solver_code must be a string")
    elif track == "code":
        if solver_code != "":
            errors.append("code track should have reference_solver_code == ''")
    else:
        if not solver_code.strip():
            errors.append(f"{track} track requires non-empty reference_solver_code")

    if errors:
        return errors

    # 2. Static safety checks
    ver_safety = static_safety_check(
        task["verifier_code"],
        allow_exec=(track == "code"),
        require_verify_def=True,
    )
    for err in ver_safety:
        errors.append(f"verifier_code safety: {err}")

    if solver_code.strip():
        sol_safety = static_safety_check(
            solver_code,
            allow_exec=False,
            require_verify_def=False,
        )
        for err in sol_safety:
            errors.append(f"reference_solver_code safety: {err}")

    if errors:
        return errors

    # 3. Reference solution check
    ok, reason, err = run_verify_in_subprocess(task["verifier_code"], task["reference_solution"])
    if err:
        errors.append(f"verify(reference_solution) crashed: {err}")
    elif not ok:
        errors.append(f"verify(reference_solution) returned False: {reason}")

    # 4. Reference solver check
    if solver_code.strip():
        solver_out, solver_err = run_solver_in_subprocess(solver_code)
        if solver_err:
            errors.append(solver_err)
        elif not solver_out:
            errors.append("reference_solver_code produced empty stdout")
        else:
            if solver_out != task["reference_solution"]:
                errors.append(
                    f"reference_solver_code stdout {solver_out!r} != reference_solution {task['reference_solution']!r}"
                )
            ok_s, reason_s, err_s = run_verify_in_subprocess(task["verifier_code"], solver_out)
            if err_s:
                errors.append(f"verify(solver_stdout) crashed: {err_s}")
            elif not ok_s:
                errors.append(f"verify(solver_stdout) returned False: {reason_s}")

    # 5. Trivial rejection checks
    for trivial in TRIVIAL_INPUTS:
        ok_t, reason_t, err_t = run_verify_in_subprocess(task["verifier_code"], trivial)
        if err_t:
            errors.append(f"verify({trivial!r}) crashed: {err_t}")
        elif ok_t:
            errors.append(f"verify({trivial!r}) unexpectedly returned True ({reason_t})")

    # 6. Decoy rejection checks
    for idx, decoy in enumerate(decoys):
        ok_d, reason_d, err_d = run_verify_in_subprocess(task["verifier_code"], decoy)
        if err_d:
            errors.append(f"verify(decoy[{idx}]) crashed: {err_d}")
        elif ok_d:
            errors.append(f"verify(decoy[{idx}]) unexpectedly returned True ({reason_d})")

    return errors


def main() -> int:
    if not SEEDS_PATH.exists():
        print(f"ERROR: {SEEDS_PATH} does not exist.", file=sys.stderr)
        return 1

    try:
        tasks = json.loads(SEEDS_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        print(f"ERROR: Invalid JSON in {SEEDS_PATH}: {exc}", file=sys.stderr)
        return 1

    if not isinstance(tasks, list):
        print("ERROR: seeds_g0.json must contain a JSON list.", file=sys.stderr)
        return 1

    global_errors: list[str] = []
    if len(tasks) != 20:
        global_errors.append(f"Expected exactly 20 seed tasks, found {len(tasks)}")

    track_counts = {t: 0 for t in VALID_TRACKS}
    seen_task_ids: set[str] = set()
    seen_seed_ids: set[str] = set()

    passed_count = 0
    for i, task in enumerate(tasks):
        if not isinstance(task, dict):
            global_errors.append(f"Task index {i} is not a JSON object")
            continue
        tid = task.get("task_id", f"<index {i}>")
        sid = task.get("seed_id", f"<index {i}>")
        trk = task.get("track")
        if trk in track_counts:
            track_counts[trk] += 1
        if tid in seen_task_ids:
            global_errors.append(f"Duplicate task_id: {tid}")
        seen_task_ids.add(tid)
        if sid in seen_seed_ids:
            global_errors.append(f"Duplicate seed_id: {sid}")
        seen_seed_ids.add(sid)

        errs = validate_task(task)
        if errs:
            print(f"[FAIL] {tid} ({trk}):")
            for e in errs:
                print(f"       - {e}")
        else:
            passed_count += 1
            print(
                f"[PASS] {tid:16s} | track={trk:9s} | tag={task['capability_tag']:34s} | decoys={len(task['decoy_wrong_answers'])}"
            )

    for trk, cnt in track_counts.items():
        if cnt != 5:
            global_errors.append(f"Track {trk!r} has {cnt} tasks, expected 5")

    print("-" * 92)
    if global_errors:
        print("GLOBAL ERRORS:")
        for ge in global_errors:
            print(f"  - {ge}")

    total = len(tasks)
    print(f"Summary: {passed_count}/{total} tasks passed validation; {len(global_errors)} global errors.")
    return 0 if (passed_count == 20 and not global_errors) else 1


if __name__ == "__main__":
    raise SystemExit(main())
