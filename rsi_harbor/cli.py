"""Unified CLI for Harbor-native RSI-Bench (`python -m rsi_harbor ...`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from .adapters import ADAPTER_REGISTRY, ExternalHarborAdapter
from .audit import export_blind_audit_pack, score_blind_audit
from .engine import (
    DeterministicMockEvolver,
    EngineConfig,
    LLMEvolver,
    LadderModel,
    SUPPORTED_ARMS,
    run_evolution,
)
from .gate import run_coupled_gate, run_naive_gate
from .playbook import HarborPlaybook, build_default_playbook
from .runtime import ExecutionBackend, HarborCLIBackend, LocalSandboxBackend
from .task_format import discover_tasks, materialize_task, write_dataset_manifest


def _make_backend(name: str, env_type: str | None = None) -> ExecutionBackend:
    if name == "local":
        return LocalSandboxBackend()
    if name == "harbor-cli":
        return HarborCLIBackend(environment_type=env_type)
    raise ValueError(f"Unknown backend: {name}")


def cmd_init_seeds(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    domains = args.domains or sorted(ADAPTER_REGISTRY.keys())
    materialized: list[Path] = []
    for domain in domains:
        if domain not in ADAPTER_REGISTRY:
            raise ValueError(f"Unknown built-in domain {domain!r}; available: {sorted(ADAPTER_REGISTRY)}")
        adapter = ADAPTER_REGISTRY[domain]
        for spec in adapter.build_starter_seeds():
            task_dir = materialize_task(spec, out_dir, overwrite=True)
            materialized.append(task_dir)
    manifest = write_dataset_manifest(out_dir, args.name, materialized)
    pb = build_default_playbook(domains)
    pb_path = out_dir / "playbook_g0.json"
    pb.save(pb_path)
    print(f"Materialized {len(materialized)} Harbor starter tasks in {out_dir}")
    print(f"  Manifest : {manifest}")
    print(f"  Playbook : {pb_path}")
    return 0


def cmd_import_harbor(args: argparse.Namespace) -> int:
    adapter = ExternalHarborAdapter(domain_name=args.domain)
    imported = adapter.import_dataset(Path(args.source), Path(args.out), limit=args.limit)
    write_dataset_manifest(Path(args.out), args.domain, [t.path for t in imported])
    print(f"Imported {len(imported)} Harbor tasks into {args.out} (domain={args.domain})")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    backend = _make_backend(args.backend, args.env_type)
    tasks = discover_tasks(Path(args.dataset))
    if not tasks:
        print(f"No Harbor tasks found under {args.dataset}", file=sys.stderr)
        return 1
    passed = 0
    for task in tasks:
        report = (
            run_naive_gate(task.path, backend)
            if args.naive
            else run_coupled_gate(
                task.path,
                backend,
                min_decoys=args.min_decoys,
                require_determinism_repeat=not args.no_repeat,
            )
        )
        status = "PASS" if report.passed else f"FAIL ({report.failed_stage})"
        print(f"[{status:28s}] {task.task_id:24s} | domain={task.domain:14s} | {report.details}")
        if report.passed:
            passed += 1
    print(f"Summary: {passed}/{len(tasks)} tasks passed {('naive' if args.naive else 'coupled')} gate.")
    return 0 if passed == len(tasks) else 1


def _mock_agent_runner(task, workspace, model: str) -> dict[str, Any]:
    """Deterministic offline mock ladder: strong solves more evolved gens than weak."""
    import hashlib
    import subprocess

    tier_prob = 0.85 if "strong" in model else 0.30
    if task.generation == 0:
        tier_prob = 1.0  # Simulate saturated G0 seeds!
    h = int(hashlib.sha256(f"{task.task_id}:{model}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if h < tier_prob:
        # Execute oracle inside isolated workspace to simulate a solving agent
        subprocess.run(["bash", str(task.solve_script_path.resolve())], cwd=str(workspace), check=False)
        return {"mock_solved": True}
    return {"mock_solved": False}


def cmd_run(args: argparse.Namespace) -> int:
    backend = _make_backend(args.backend, args.env_type)
    playbook = HarborPlaybook.load(Path(args.playbook)) if args.playbook else None

    if args.mock:
        evolver = DeterministicMockEvolver()
        ladder = [
            LadderModel(model_id="mock-weak-a", tier="weak", agent="llm"),
            LadderModel(model_id="mock-weak-b", tier="weak", agent="llm"),
            LadderModel(model_id="mock-strong-a", tier="strong", agent="llm"),
            LadderModel(model_id="mock-strong-b", tier="strong", agent="llm"),
        ]
        agent_runner = _mock_agent_runner
    else:
        from src.llm_client import LLMClient

        client = LLMClient()
        evolver = LLMEvolver(client, model=args.evolver_model)
        ladder = [
            *[LadderModel(model_id=m, tier="weak", agent=args.agent) for m in args.weak_models],
            *[LadderModel(model_id=m, tier="strong", agent=args.agent) for m in args.strong_models],
        ]
        agent_runner = None

    cfg = EngineConfig(
        arm=args.arm,
        generations=args.generations,
        candidates_per_seed=args.candidates_per_seed,
        max_repairs=args.max_repairs,
        adaptive_candidates=not args.no_adaptive,
        adaptive_threshold=args.adaptive_threshold,
        seed=args.seed,
    )
    summary = run_evolution(
        dataset_dir=Path(args.dataset),
        outdir=Path(args.outdir),
        backend=backend,
        evolver=evolver,
        ladder=ladder,
        config=cfg,
        playbook=playbook,
        agent_runner=agent_runner,
    )
    print(json.dumps(summary, indent=2))
    return 0


def cmd_export_audit(args: argparse.Namespace) -> int:
    arm_dirs = {}
    for pair in args.arm_dir:
        arm, path_str = pair.split("=", 1)
        arm_dirs[arm] = Path(path_str)
    res = export_blind_audit_pack(arm_dirs, Path(args.out), samples_per_arm=args.samples_per_arm, seed=args.seed)
    print(json.dumps(res, indent=2))
    return 0


def cmd_score_audit(args: argparse.Namespace) -> int:
    res = score_blind_audit(Path(args.key), Path(args.annotator_a), Path(args.annotator_b))
    print(json.dumps(res, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m rsi_harbor", description="Harbor-native RSI-Bench CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init-seeds", help="Materialize validated built-in Harbor starter seeds")
    p_init.add_argument("--out", required=True, help="Output dataset directory")
    p_init.add_argument("--name", default="rsi-harbor-pilot-g0", help="Dataset name for dataset.toml")
    p_init.add_argument("--domains", nargs="*", help="Subset of built-in domains to include")
    p_init.set_defaults(func=cmd_init_seeds)

    p_imp = sub.add_parser("import-harbor", help="Import an existing external Harbor dataset directory")
    p_imp.add_argument("--source", required=True, help="External Harbor dataset directory")
    p_imp.add_argument("--out", required=True, help="Destination directory")
    p_imp.add_argument("--domain", default="harbor_external", help="Domain label")
    p_imp.add_argument("--limit", type=int, default=None, help="Max tasks to import")
    p_imp.set_defaults(func=cmd_import_harbor)

    p_val = sub.add_parser("validate", help="Run the 7-stage coupled adversarial gate on a Harbor dataset")
    p_val.add_argument("--dataset", required=True, help="Harbor task or dataset directory")
    p_val.add_argument("--backend", choices=("local", "harbor-cli"), default="local")
    p_val.add_argument("--env-type", default=None, help="Harbor CLI env type (docker/daytona/modal)")
    p_val.add_argument("--min-decoys", type=int, default=2)
    p_val.add_argument("--no-repeat", action="store_true", help="Skip stage 7 determinism recheck")
    p_val.add_argument("--naive", action="store_true", help="Run uncoupled naive gate baseline")
    p_val.set_defaults(func=cmd_validate)

    p_run = sub.add_parser("run", help="Run a multi-generation evolution arm on a Harbor dataset")
    p_run.add_argument("--dataset", required=True, help="Input G0 Harbor dataset directory")
    p_run.add_argument("--outdir", required=True, help="Output run directory")
    p_run.add_argument("--arm", choices=SUPPORTED_ARMS, default="rsi")
    p_run.add_argument("--backend", choices=("local", "harbor-cli"), default="local")
    p_run.add_argument("--env-type", default=None)
    p_run.add_argument("--playbook", default=None, help="Optional starting HarborPlaybook JSON")
    p_run.add_argument("--generations", type=int, default=2)
    p_run.add_argument("--candidates-per-seed", type=int, default=2)
    p_run.add_argument("--max-repairs", type=int, default=1)
    p_run.add_argument("--no-adaptive", action="store_true")
    p_run.add_argument("--adaptive-threshold", type=float, default=0.55)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--mock", action="store_true", help="Run zero-API offline deterministic mock evolution")
    p_run.add_argument("--evolver-model", default="codex-evolver/gpt-6.2-sol:medium")
    p_run.add_argument("--agent", default="codex", help="Harbor CLI agent name for real runs")
    p_run.add_argument("--weak-models", nargs="*", default=[])
    p_run.add_argument("--strong-models", nargs="*", default=[])
    p_run.set_defaults(func=cmd_run)

    p_exp = sub.add_parser("export-audit", help="Export double-blind human audit packet across arms")
    p_exp.add_argument("--arm-dir", action="append", required=True, help="arm=/path/to/g3_selected")
    p_exp.add_argument("--out", required=True, help="Output audit directory")
    p_exp.add_argument("--samples-per-arm", type=int, default=20)
    p_exp.add_argument("--seed", type=int, default=42)
    p_exp.set_defaults(func=cmd_export_audit)

    p_sc = sub.add_parser("score-audit", help="Unseal and score double-blind annotator ratings + Cohen's kappa")
    p_sc.add_argument("--key", required=True, help="sealed_answer_key.json")
    p_sc.add_argument("--annotator-a", required=True)
    p_sc.add_argument("--annotator-b", required=True)
    p_sc.set_defaults(func=cmd_score_audit)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
