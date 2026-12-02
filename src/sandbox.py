"""Execute benchmark code in a bounded subprocess."""

import ast
import builtins
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
import importlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


ALLOWED_MODULES = frozenset({
    "math", "fractions", "json", "re", "itertools", "collections", "collections.abc",
    "heapq", "bisect", "functools", "decimal", "random", "typing", "ast", "copy",
    "statistics", "datetime",
})
FORBIDDEN_NAMES = frozenset({
    "os", "sys", "subprocess", "socket", "urllib", "http", "shutil", "pathlib",
    "ctypes", "importlib", "open", "__import__", "eval", "compile", "input",
    "breakpoint", "getattr", "setattr", "delattr", "globals", "locals", "vars",
    "get_type_hints", "ForwardRef",
})
SAFE_DUNDER_NAMES = frozenset({
    "__name__", "__init__", "__repr__", "__str__", "__eq__", "__lt__", "__le__",
    "__gt__", "__ge__", "__hash__", "__len__", "__iter__", "__next__", "__getitem__",
    "__setitem__", "__contains__", "__bool__", "__slots__",
})
MEMORY_LIMIT = 512 * 1024 * 1024
OUTPUT_LIMIT = 64 * 1024


@dataclass(frozen=True)
class VerifierOutcome:
    passed: bool
    reason: str
    completed: bool


def check_safety(source: str, *, allow_exec: bool = False,
                 require_verify: bool = False) -> tuple[bool, str]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, TypeError, ValueError, RecursionError) as exc:
        return False, f"Invalid Python: {exc}"

    if require_verify and not any(
        isinstance(node, ast.FunctionDef) and node.name == "verify" for node in tree.body
    ):
        return False, "verifier_code must define verify(candidate)"

    allowed_exec_calls = set()
    if allow_exec:
        allowed_exec_calls = {
            node.func for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "exec"
        }
    imported_aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in ALLOWED_MODULES:
                    return False, f"Disallowed import: {alias.name}"
                imported_aliases.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                return False, f"Disallowed import: {node.module}"
            if node.module == "__future__":
                for alias in node.names:
                    if alias.name != "annotations":
                        return False, f"Disallowed import member: {alias.name}"
                continue
            if node.module not in ALLOWED_MODULES:
                return False, f"Disallowed import: {node.module}"
            for alias in node.names:
                if alias.name == "*" or alias.name.startswith("_") or alias.name in FORBIDDEN_NAMES:
                    return False, f"Disallowed import member: {alias.name}"
                imported_aliases.add(alias.asname or alias.name)

    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES or (
                node.id.startswith("__") and node.id not in SAFE_DUNDER_NAMES
            ):
                return False, f"Disallowed name: {node.id}"
            if node.id == "exec" and node not in allowed_exec_calls:
                return False, "Disallowed call or reference: exec"
        elif isinstance(node, ast.Attribute):
            is_dunder = node.attr.startswith("__") and node.attr not in SAFE_DUNDER_NAMES
            is_mod_private = (
                node.attr.startswith("_")
                and isinstance(node.value, ast.Name)
                and node.value.id in imported_aliases
            )
            if is_dunder or is_mod_private or node.attr in FORBIDDEN_NAMES or node.attr == "exec":
                return False, f"Disallowed attribute: {node.attr}"
    return True, ""


class _LimitedOutput(io.StringIO):
    def write(self, data: str) -> int:
        if self.tell() + len(data) > OUTPUT_LIMIT:
            raise ValueError("Sandbox output exceeded 64 KiB")
        return super().write(data)


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "__future__" and level == 0 and set(fromlist or ()).issubset({"annotations"}):
        return builtins.__import__(name, globals, locals, fromlist, level)
    if level or name not in ALLOWED_MODULES:
        raise ImportError(f"Disallowed import: {name}")
    return builtins.__import__(name, globals, locals, fromlist, level)


def _namespace(*, allow_exec: bool = False) -> dict:
    safe_builtins = {
        name: value for name, value in vars(builtins).items()
        if not name.startswith("_") and name not in FORBIDDEN_NAMES
        and name not in {"exec", "help", "exit", "quit", "license", "credits", "copyright"}
    }
    safe_builtins.update(__import__=_safe_import, __build_class__=builtins.__build_class__)
    if allow_exec:
        safe_builtins["exec"] = _exec_candidate
    return {"__builtins__": safe_builtins, "__name__": "__main__"}


def _exec_candidate(source: str, globals=None, locals=None) -> None:
    safe, reason = check_safety(source)
    if not safe:
        raise ValueError(reason)
    namespace = {} if globals is None else globals
    namespace.update(_namespace())
    exec(compile(source, "<candidate>", "exec"), namespace, locals)


def _deny_external_access(event: str, args: tuple) -> None:
    if event == "open" or event.startswith(("os.", "socket.", "subprocess.", "ctypes.")):
        raise PermissionError(f"Sandbox denied {event}")


def _child() -> None:
    request = json.load(sys.stdin)
    if sys.platform == "linux":
        import resource

        cpu = math.ceil(request["timeout"]) + 1
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
        resource.setrlimit(resource.RLIMIT_AS, (MEMORY_LIMIT, MEMORY_LIMIT))

    # Standard library imports must finish before denying file access.
    for name in (*sorted(ALLOWED_MODULES), "_strptime", "__future__"):
        importlib.import_module(name)
    sys.addaudithook(_deny_external_access)

    source = request["source"]
    verifying = request["mode"] == "verifier"
    allow_exec = verifying and request["track"] == "code"
    stdout = _LimitedOutput()
    try:
        safe, reason = check_safety(source, allow_exec=allow_exec, require_verify=verifying)
        if not safe:
            raise ValueError(reason)
        namespace = _namespace(allow_exec=allow_exec)
        with redirect_stdout(stdout), redirect_stderr(_LimitedOutput()):
            exec(compile(source, "<verifier>" if verifying else "<solver>", "exec"), namespace)
            if verifying:
                verify = namespace.get("verify")
                if not callable(verify):
                    raise ValueError("Verifier must define verify(candidate)")
                result = verify(request["candidate"])
                if (type(result) is not tuple or len(result) != 2
                        or type(result[0]) is not bool or not isinstance(result[1], str)):
                    raise ValueError("verify() must return (bool, str)")
                passed, reason = result
            else:
                passed, reason = True, stdout.getvalue()
        outcome = dict(passed=passed, reason=reason[:OUTPUT_LIMIT], completed=True)
    except BaseException as exc:
        outcome = dict(passed=False, reason=f"{type(exc).__name__}: {str(exc)[:500]}",
                       completed=False)
    print(json.dumps(outcome))


def _execute(mode: str, source: str, timeout: float, **request) -> VerifierOutcome:
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    venv_python = Path(__file__).resolve().parents[1] / ".venv" / "bin" / "python"
    executable = str(venv_python) if venv_python.is_file() else sys.executable
    try:
        with TemporaryDirectory(prefix="rsi-bench-") as cwd:
            result = subprocess.run(
                [executable, "-I", "-B", str(Path(__file__).resolve())],
                input=json.dumps(dict(mode=mode, source=source, timeout=timeout, **request)),
                env={"PATH": os.defpath, "LANG": "C.UTF-8"},
                cwd=cwd, capture_output=True, text=True, encoding="utf-8", timeout=timeout,
            )
    except subprocess.TimeoutExpired:
        return VerifierOutcome(False, f"Sandbox timed out after {timeout:g}s", False)
    except OSError as exc:
        return VerifierOutcome(False, f"Sandbox subprocess failed: {exc}", False)
    if result.returncode:
        detail = result.stderr.strip().splitlines()
        reason = f"Sandbox subprocess exited with status {result.returncode}"
        if detail:
            reason += f": {detail[-1][:500]}"
        return VerifierOutcome(False, reason, False)
    try:
        return VerifierOutcome(**json.loads(result.stdout))
    except (ValueError, TypeError):
        return VerifierOutcome(False, "Invalid sandbox response", False)


def verifier_outcome(verifier_code: str, candidate: str, track: str,
                     timeout: float = 5.0) -> VerifierOutcome:
    return _execute("verifier", verifier_code, timeout, candidate=candidate, track=track)


def run_verifier(verifier_code: str, candidate: str, track: str,
                 timeout: float = 5.0) -> tuple[bool, str]:
    outcome = verifier_outcome(verifier_code, candidate, track, timeout)
    return outcome.passed, outcome.reason


def run_solver(solver_code: str, timeout: float = 5.0) -> tuple[bool, str]:
    outcome = _execute("solver", solver_code, timeout)
    return outcome.passed, outcome.reason


if __name__ == "__main__":
    _child()
