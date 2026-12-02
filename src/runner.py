"""CLI for the RSI and static benchmark arms."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
from pathlib import Path

from .evaluator import DEFAULT_JUDGE_MODEL, DEFAULT_STRONG_MODELS, DEFAULT_WEAK_MODELS, evaluate_tasks
from .evolver import evolve_seed
from .llm_client import LLMClient, LLMError
from .meta_evolver import evolve_playbook, generation_telemetry, validate_meta_playbook
from .metrics import score_evaluation, summarize_scores
from .schema import Playbook, Task, TaskEvalSummary, TRACKS, write_json


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _load_seeds(path: Path, limit: int | None, seed_ids: list[str] | None = None) -> list[Task]:
    data = _read_json(path)
    if isinstance(data, dict):
        data = data.get("tasks", data.get("seeds"))
    if not isinstance(data, list) or not data:
        raise ValueError("Seed file must contain a non-empty task list")
    tasks = [Task.from_dict(item) for item in data]
    if any(task.generation != 0 or task.arm != "seed" for task in tasks):
        raise ValueError("Seed file must contain only generation 0 seed tasks")
    for identifier in ("task_id", "seed_id"):
        if len({getattr(task, identifier) for task in tasks}) != len(tasks):
            raise ValueError(f"Seed file contains duplicate {identifier}s")
    if seed_ids is not None:
        requested = set(seed_ids)
        unknown = requested - {task.seed_id for task in tasks}
        if unknown:
            raise ValueError(f"Unknown seed IDs: {', '.join(sorted(unknown))}")
        tasks = [task for task in tasks if task.seed_id in requested]
    if limit is None:
        return tasks
    counts = dict.fromkeys(TRACKS, 0)
    limited = []
    for task in tasks:
        if counts[task.track] < limit:
            limited.append(task)
            counts[task.track] += 1
    return limited


def _entry(task: Task, evaluation: TaskEvalSummary, metrics: dict | None,
           fallback: bool = False, fallback_reason: str = "") -> dict:
    return dict(task=task.to_dict(), evaluation=evaluation.to_dict(), metrics=metrics,
                fallback=fallback, fallback_reason=fallback_reason)


def _summarize(entries: list[dict]) -> dict:
    scores = [entry["metrics"] for entry in entries if entry["metrics"] is not None]
    return {
        "tasks": len(entries),
        "fallbacks": sum(entry["fallback"] for entry in entries),
        **summarize_scores(scores),
        "by_track": {
            track: summarize_scores([
                entry["metrics"] for entry in entries
                if entry["task"]["track"] == track and entry["metrics"] is not None
            ]) for track in TRACKS
        },
    }


def _run(args: argparse.Namespace) -> dict:
    outdir = args.outdir
    playbook_dir = outdir / "playbooks"
    seeds = _load_seeds(args.seeds, args.limit_per_track, args.seed_ids)
    baseline = Playbook.from_dict(_read_json(args.playbook))
    if baseline.version != 0:
        raise ValueError("The starting playbook must have version 0")

    usage_path = outdir / "usage.json"
    g0_path = outdir / "g0_eval.json"
    ladder = dict(weak=args.weak_models, strong=args.strong_models)
    client = LLMClient(initial_usage=_read_json(usage_path)
                       if args.resume and usage_path.is_file() else None)

    def save_usage() -> None:
        write_json(usage_path, client.usage_stats)

    baseline_path = playbook_dir / "playbook_g0.json"
    if args.resume and baseline_path.is_file():
        if _read_json(baseline_path) != baseline.to_dict():
            raise ValueError("The supplied playbook does not match the run's starting playbook")
    else:
        write_json(baseline_path, baseline.to_dict())

    resume_g0 = args.resume and g0_path.is_file()
    if resume_g0:
        g0 = _read_json(g0_path)
        if g0["ladder"] != ladder or [entry["task"] for entry in g0["tasks"]] != [
            task.to_dict() for task in seeds
        ]:
            raise ValueError("The saved G0 checkpoint has different seeds or models")
    else:
        evaluations = evaluate_tasks(seeds, client, args.weak_models, args.strong_models, args.workers)
        failures = sorted({f"{model.model}: {model.reason}" for evaluation in evaluations
                           for model in evaluation.model_evals
                           if model.error and not model.model.startswith(("codex/", "gemini/"))})
        if failures:
            save_usage()
            raise LLMError("G0 ladder evaluation failed: " + ", ".join(failures))
        entries = []
        for task, evaluation in zip(seeds, evaluations):
            score = score_evaluation(evaluation, novelty=0.0)
            entries.append(_entry(task, evaluation, score.to_dict() if score else None))
        g0 = dict(generation=0, ladder=ladder, tasks=entries)
        save_usage()
        write_json(g0_path, g0)

    adaptive_defaults = dict(adaptive_candidates=False, adaptive_threshold=0.55)
    evolution_options = dict(
        candidates_per_seed=args.candidates_per_seed, evolver_model=args.evolver_model,
        judge_model=args.judge_model, adaptive_candidates=args.adaptive_candidates,
        adaptive_threshold=args.adaptive_threshold,
    )
    summary = dict(ladder=ladder, g0=_summarize(g0["tasks"]), arms={})
    for arm in args.arms:
        selected = g0["tasks"]
        playbook = baseline
        generations = []
        resume_arm = resume_g0
        for generation in range(1, args.generations + 1):
            selected_path = outdir / f"{arm}_g{generation}_selected.json"
            candidates_path = outdir / f"{arm}_g{generation}_candidates.json"
            if resume_arm and selected_path.is_file() and candidates_path.is_file():
                checkpoint = _read_json(selected_path)
                if ((adaptive_defaults | checkpoint["options"]) != evolution_options
                        or checkpoint["playbook_version"] != playbook.version):
                    raise ValueError(f"Incompatible checkpoint: {selected_path}")
                selected = checkpoint["tasks"]
                telemetry = checkpoint["telemetry"]
            else:
                resume_arm = False
                seed_workers = min(getattr(args, "seed_workers", 4), max(1, len(selected)))
                print(
                    f"[{arm}] G{generation}: evolving {len(selected)} seeds "
                    f"(playbook v{playbook.version}, seed_workers={seed_workers})...",
                    flush=True,
                )

                def _run_one(parent: dict):
                    res = evolve_seed(
                        Task.from_dict(parent["task"]),
                        TaskEvalSummary.from_dict(parent["evaluation"]),
                        playbook, client, generation=generation, arm=arm,
                        weak_models=args.weak_models, strong_models=args.strong_models,
                        max_workers=max(1, args.workers // max(1, seed_workers)),
                        parent_metrics=parent["metrics"], **evolution_options,
                    )
                    tag = (f"FALLBACK ({res.fallback_reason[:90]})"
                           if res.fallback else f"fit={res.metrics['fitness']:.2f}")
                    print(
                        f"  [{arm} G{generation}] {parent['task']['seed_id']} "
                        f"({parent['task']['track']}): {tag}",
                        flush=True,
                    )
                    return res

                if seed_workers > 1:
                    with ThreadPoolExecutor(max_workers=seed_workers) as pool:
                        results = list(pool.map(_run_one, selected))
                else:
                    results = [_run_one(parent) for parent in selected]

                records = []
                next_selected = []
                for result in results:
                    records.extend(result.candidates)
                    next_selected.append(_entry(result.task, result.evaluation, result.metrics,
                                                result.fallback, result.fallback_reason))
                save_usage()
                selected = next_selected
                telemetry = generation_telemetry(records)
                write_json(candidates_path, dict(arm=arm, generation=generation,
                                                 playbook_version=playbook.version, candidates=records))
                write_json(selected_path, dict(arm=arm, generation=generation, tasks=selected,
                                               playbook_version=playbook.version,
                                               options=evolution_options, telemetry=telemetry))

            generations.append(dict(generation=generation, playbook_version=playbook.version,
                                    per_track=telemetry["per_track"],
                                    per_operator=telemetry["per_operator"], **_summarize(selected)))
            if arm == "rsi" and generation < args.generations:
                next_path = playbook_dir / f"playbook_g{generation}.json"
                diff_path = playbook_dir / f"meta_diff_g{generation}.md"
                if resume_arm and next_path.is_file() and diff_path.is_file():
                    playbook = validate_meta_playbook(_read_json(next_path), playbook)
                else:
                    resume_arm = False
                    playbook = evolve_playbook(playbook, telemetry, client, model=args.meta_model,
                                               outdir=playbook_dir)
                    save_usage()
        summary["arms"][arm] = dict(generations=generations, final=_summarize(selected))

    save_usage()
    write_json(outdir / "summary.json", summary)
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=Path, default=Path("seeds/seeds_g0.json"))
    parser.add_argument("--seed-ids", nargs="+", help="Select these seed IDs from the seed file")
    parser.add_argument("--playbook", type=Path, default=Path("playbooks/playbook_g0.json"))
    parser.add_argument("--outdir", type=Path)
    parser.add_argument("--arms", nargs="+", choices=("rsi", "static"), default=["rsi", "static"])
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--candidates-per-seed", type=int, default=2)
    parser.add_argument("--adaptive-candidates", action="store_true",
                        help="Skip later candidate slots when the first meets the fitness threshold")
    parser.add_argument("--adaptive-threshold", type=float, default=0.55,
                        help="Minimum first-candidate fitness for early selection (default: 0.55)")
    parser.add_argument("--limit-per-track", type=int)
    parser.add_argument("--evolver-model", default="qwen4-max")
    parser.add_argument("--meta-model", default="qwen4-max")
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    parser.add_argument("--weak-models", nargs="+", default=list(DEFAULT_WEAK_MODELS))
    parser.add_argument("--strong-models", nargs="+", default=list(DEFAULT_STRONG_MODELS))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed-workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.generations < 0 or args.candidates_per_seed <= 0 or args.workers <= 0:
        parser.error("generations must be non-negative, and candidates-per-seed and workers must be positive")
    if args.limit_per_track is not None and args.limit_per_track <= 0:
        parser.error("limit-per-track must be positive")
    if not math.isfinite(args.adaptive_threshold):
        parser.error("adaptive-threshold must be finite")
    args.arms = list(dict.fromkeys(args.arms))
    models = args.weak_models + args.strong_models
    if len(set(models)) != len(models):
        parser.error("each ladder model must appear only once")
    if args.resume and args.outdir is None:
        parser.error("--resume requires --outdir")
    if args.outdir is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        args.outdir = Path("runs") / timestamp
    try:
        _run(args)
    except (LLMError, OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Saved benchmark artifacts to {args.outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
