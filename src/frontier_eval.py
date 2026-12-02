"""Evaluate held-out frontier models (Codex & Gemini) via headless CLI."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

from .evaluator import extract_candidate
from .sandbox import run_verifier
from .schema import Task, write_json


NO_TOOL_PREFIX = (
    "Answer purely from your own reasoning without invoking any tools, shell commands, "
    "file reads, or code execution. Follow the exact output format requested below.\n\n"
)


_CODEX_FAST_FLAGS = [
    "-c", "service_tier=fast",
    "-c", 'web_search="disabled"',
    "-c", "project_doc_max_bytes=0",
    "--disable", "remote_plugin",
    "--enable", "skip_host_skill_discovery",
]


def _call_codex(prompt: str, model: str, effort: str, timeout: float) -> tuple[str, str]:
    with TemporaryDirectory(prefix="rsi-codex-") as tmpdir:
        out_path = Path(tmpdir) / "final.txt"
        cmd = [
            "codex", "exec",
            "-m", model,
            "-s", "read-only",
            "--ephemeral",
            "--skip-git-repo-check",
            "--disable", "shell_tool",
            *_CODEX_FAST_FLAGS,
            "-c", f'model_reasoning_effort="{effort}"',
            "-o", str(out_path),
            NO_TOOL_PREFIX + prompt,
        ]
        try:
            proc = subprocess.run(
                cmd, cwd=tmpdir, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return "", f"codex timed out after {timeout:g}s"
        if out_path.is_file():
            text = out_path.read_text(encoding="utf-8", errors="replace").strip()
            if text:
                return text, ""
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip().splitlines()
            return "", f"codex exit {proc.returncode}: {err[-1][:200] if err else 'unknown'}"
        return proc.stdout.strip(), ""


def _call_codex_evolver(prompt: str, model: str, effort: str = "medium",
                        timeout: float = 180.0) -> tuple[str, str]:
    """Run Codex as a Solve-First benchmark evolver in an isolated temp workspace."""
    with TemporaryDirectory(prefix="rsi-codex-evolver-") as tmpdir:
        out_path = Path(tmpdir) / "final.txt"
        cmd = [
            "codex", "exec",
            "-m", model,
            "-s", "workspace-write",
            "--ephemeral",
            "--skip-git-repo-check",
            *_CODEX_FAST_FLAGS,
            "-c", f'model_reasoning_effort="{effort}"',
            "-o", str(out_path),
            prompt,
        ]
        try:
            proc = subprocess.run(
                cmd, cwd=tmpdir, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return "", f"codex-evolver timed out after {timeout:g}s"
        if out_path.is_file():
            text = out_path.read_text(encoding="utf-8", errors="replace").strip()
            if text:
                return text, ""
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip().splitlines()
            return "", f"codex-evolver exit {proc.returncode}: {err[-1][:200] if err else 'unknown'}"
        return proc.stdout.strip(), ""


def _call_gemini(prompt: str, model: str, effort: str, timeout: float) -> tuple[str, str]:
    with TemporaryDirectory(prefix="rsi-gemini-") as tmpdir:
        cmd = [
            "agy",
            "--model", model,
            "--effort", effort,
            "--disable-slash-commands",
            "--print-timeout", f"{int(timeout)}s",
            "-p", NO_TOOL_PREFIX + prompt,
        ]
        try:
            proc = subprocess.run(
                cmd, cwd=tmpdir, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=timeout + 15,
            )
        except subprocess.TimeoutExpired:
            return "", f"agy timed out after {timeout:g}s"
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip().splitlines()
            return "", f"agy exit {proc.returncode}: {err[-1][:200] if err else 'unknown'}"
        return proc.stdout.strip(), ""


def _load_tasks(path: Path) -> list[Task]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return [Task.from_dict(item) for item in raw]
    if isinstance(raw, dict) and "tasks" in raw:
        items = raw["tasks"]
        return [Task.from_dict(item["task"] if "task" in item else item) for item in items]
    raise ValueError(f"Unsupported task file format: {path}")


def _eval_one(task: Task, provider: str, model: str, effort: str, timeout: float) -> dict:
    label = f"{provider}/{model}"
    t0 = perf_counter()
    if provider == "codex":
        reply, err = _call_codex(task.prompt, model, effort, timeout)
    elif provider == "gemini":
        reply, err = _call_gemini(task.prompt, model, effort, timeout)
    else:
        raise ValueError(f"Unknown provider: {provider}")
    latency = round(perf_counter() - t0, 2)
    if err:
        return {
            "task_id": task.task_id,
            "seed_id": task.seed_id,
            "track": task.track,
            "model": label,
            "passed": False,
            "reason": err,
            "candidate": "",
            "error": True,
            "latency_seconds": latency,
        }
    candidate = extract_candidate(reply, task.response_format)
    if not candidate:
        return {
            "task_id": task.task_id,
            "seed_id": task.seed_id,
            "track": task.track,
            "model": label,
            "passed": False,
            "reason": "No candidate answer extracted",
            "candidate": "",
            "error": False,
            "latency_seconds": latency,
        }
    passed, reason = run_verifier(task.verifier_code, candidate, task.track)
    return {
        "task_id": task.task_id,
        "seed_id": task.seed_id,
        "track": task.track,
        "model": label,
        "passed": passed,
        "reason": reason,
        "candidate": candidate[:2000],
        "error": False,
        "latency_seconds": latency,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("g0", "rsi_g3", "static_g3"))
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--codex-model", default="gpt-6.2-sol")
    parser.add_argument("--gemini-model", default="gemini-4-neon")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--timeout", type=float, default=150.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--providers", nargs="+", choices=("codex", "gemini"),
                        default=["codex", "gemini"])
    args = parser.parse_args(argv)

    tasks = _load_tasks(args.tasks)
    if args.out.is_file():
        store = json.loads(args.out.read_text(encoding="utf-8"))
    else:
        store = {"models": [], "g0": [], "rsi_g3": []}

    provider_specs = []
    if "codex" in args.providers:
        provider_specs.append(("codex", args.codex_model))
    if "gemini" in args.providers:
        provider_specs.append(("gemini", args.gemini_model))

    for p, m in provider_specs:
        lbl = f"{p}/{m}"
        if lbl not in store["models"]:
            store["models"].append(lbl)

    existing = {
        (row["task_id"], row["model"]): row
        for row in store.get(args.stage, [])
        if not row.get("error")
    }

    jobs = [
        (task, provider, model)
        for task in tasks
        for provider, model in provider_specs
        if (task.task_id, f"{provider}/{model}") not in existing
    ]
    print(f"[frontier {args.stage}] {len(jobs)} jobs to run ({len(existing)} cached)...", flush=True)

    def _run_job(job):
        task, provider, model = job
        res = _eval_one(task, provider, model, args.effort, args.timeout)
        mark = "PASS" if res["passed"] else ("ERR" if res["error"] else "FAIL")
        print(
            f"  [{args.stage}] {res['model']:22s} {task.task_id:20s} ({task.track:9s}): "
            f"{mark} ({res['latency_seconds']}s)",
            flush=True,
        )
        return res

    if jobs:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for res in pool.map(_run_job, jobs):
                existing[(res["task_id"], res["model"])] = res

    ordered = []
    seen = set()
    for task in tasks:
        for provider, model in provider_specs:
            key = (task.task_id, f"{provider}/{model}")
            if key in existing:
                ordered.append(existing[key])
                seen.add(key)
    for key, row in existing.items():
        if key not in seen:
            ordered.append(row)
    store[args.stage] = ordered
    write_json(args.out, store)

    # Print summary
    for provider, model in provider_specs:
        lbl = f"{provider}/{model}"
        rows = [r for r in ordered if r["model"] == lbl]
        acc = sum(r["passed"] for r in rows) / max(1, len(rows))
        print(f"SUMMARY [{args.stage}] {lbl}: {sum(r['passed'] for r in rows)}/{len(rows)} ({acc:.1%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
