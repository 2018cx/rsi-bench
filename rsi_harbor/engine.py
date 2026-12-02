"""Unified 5-arm dual-loop evolution engine over Harbor tasks.

Supported experimental arms (for controlled ICML ablations):
  - rsi          : Weighted operators + 7-stage Coupled Gate + Outer-Loop Meta-Evolver
  - static       : Frozen G0 Playbook + 7-stage Coupled Gate (no Meta-Evolver)
  - naive        : Frozen Playbook + Uncoupled NaiveGate (Goodhart Cascade baseline)
  - perturbation : Fixed single perturbation operator + 7-stage Coupled Gate (DyVal-style)
  - best_of_n    : Uniform random operators + 7-stage Coupled Gate (no Meta-Evolver)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import shutil
from statistics import mean
from typing import Any

from src.metrics import TaskMetrics, prompt_novelty, score_task

from .adapters import get_adapter
from .gate import HarborGateReport, run_coupled_gate, run_naive_gate
from .playbook import HarborOperator, HarborPlaybook, build_default_playbook
from .runtime import AgentRunnerFn, ExecutionBackend, TrialResult
from .task_format import (
    HarborTaskDir,
    HarborTaskSpec,
    discover_tasks,
    load_task_dir,
    materialize_task,
    write_dataset_manifest,
)


SUPPORTED_ARMS = ("rsi", "static", "naive", "perturbation", "best_of_n")


@dataclass
class LadderModel:
    model_id: str
    tier: str  # "weak" | "strong" | "held_out"
    agent: str = "llm"  # "llm" for LocalSandboxBackend, or "claude-code"/"codex" for HarborCLIBackend

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BaseEvolver(ABC):
    """Generates an evolved HarborTaskSpec from a parent task and selected operator."""

    @abstractmethod
    def evolve(
        self,
        parent: HarborTaskDir,
        operator: HarborOperator,
        playbook: HarborPlaybook,
        generation: int,
        arm: str,
        candidate_idx: int,
        repair_feedback: str = "",
    ) -> HarborTaskSpec:
        """Return a candidate HarborTaskSpec."""


class BaseMetaEvolver(ABC):
    """Rewrites a HarborPlaybook from live generation telemetry."""

    @abstractmethod
    def update_playbook(
        self,
        current: HarborPlaybook,
        telemetry: list[dict[str, Any]],
        generation: int,
    ) -> HarborPlaybook:
        """Return version + 1 HarborPlaybook."""


class TelemetryHeuristicMetaEvolver(BaseMetaEvolver):
    """Deterministic telemetry-driven Meta-Evolver (zero-API fallback & reproducible baseline).

    Upweights operators with high gate yield and discrimination slope, downweights
    failing or saturated operators, and appends guardrails when specific gate stages fail.
    """

    def update_playbook(
        self,
        current: HarborPlaybook,
        telemetry: list[dict[str, Any]],
        generation: int,
    ) -> HarborPlaybook:
        stats: dict[tuple[str, str], list[dict[str, Any]]] = {}
        failed_stages: dict[str, int] = {}
        for rec in telemetry:
            stats.setdefault((rec["domain"], rec["operator"]), []).append(rec)
            stage = rec.get("failed_stage")
            if stage:
                failed_stages[stage] = failed_stages.get(stage, 0) + 1

        new_domains = {}
        notes = []
        for domain, dp in current.domains.items():
            updated_ops = []
            for op in dp.operators:
                recs = stats.get((domain, op.name), [])
                new_weight = op.weight
                if recs:
                    yield_rate = mean(1.0 if r["gate_passed"] else 0.0 for r in recs)
                    fits = [r["metrics"]["fitness"] for r in recs if r.get("metrics")]
                    mean_fit = mean(fits) if fits else 0.0
                    multiplier = 0.5 + yield_rate * (0.5 + mean_fit)
                    new_weight = round(max(0.2, min(4.0, op.weight * multiplier)), 3)
                    notes.append(f"{domain}.{op.name}: {op.weight:.2f}->{new_weight:.2f} (yield={yield_rate:.2f}, fit={mean_fit:.2f})")
                updated_ops.append(
                    HarborOperator(
                        name=op.name,
                        weight=new_weight,
                        description=op.description,
                        instructions=op.instructions,
                        verifier_pattern=op.verifier_pattern,
                    )
                )
            new_domains[domain] = type(dp)(operators=updated_ops, difficulty_guidance=dp.difficulty_guidance)

        guardrails = list(current.global_guardrails)
        if failed_stages:
            top_stage = max(failed_stages.items(), key=lambda kv: kv[1])[0]
            rule = f"Gen-{generation} telemetry guardrail: prevent recurring `{top_stage}` gate failures ({failed_stages[top_stage]}x)."
            if rule not in guardrails:
                guardrails.append(rule)

        next_pb = HarborPlaybook(
            version=current.version + 1,
            parent_version=current.version,
            global_guardrails=guardrails,
            domains=new_domains,
            changelog=f"G{generation} Meta-Evolver update: " + ("; ".join(notes) if notes else "weights retained."),
        )
        next_pb.validate()
        return next_pb


class LLMEvolver(BaseEvolver):
    """LLM-powered Harbor Task + Oracle + Verifier co-evolver (reuses src.llm_client)."""

    def __init__(self, llm_client: Any, model: str):
        self.client = llm_client
        self.model = model

    def evolve(
        self,
        parent: HarborTaskDir,
        operator: HarborOperator,
        playbook: HarborPlaybook,
        generation: int,
        arm: str,
        candidate_idx: int,
        repair_feedback: str = "",
    ) -> HarborTaskSpec:
        adapter = get_adapter(parent.domain)
        context = adapter.build_evolver_context(parent)
        guardrails = "\n".join(f"- {g}" for g in playbook.global_guardrails)
        repair_block = (
            f"\n## Repair Feedback (Fix this gate failure!)\n{repair_feedback}\n"
            if repair_feedback
            else ""
        )
        prompt = (
            "You are an expert Harbor benchmark co-evolver. Evolve the parent Harbor task into a harder, "
            "cleanly verifiable next-generation task that tests deeper capability WITHOUT prompt bloat.\n\n"
            f"## Selected Operator\nName: {operator.name}\nDescription: {operator.description}\n"
            f"Instructions: {operator.instructions}\nVerifier Pattern: {operator.verifier_pattern}\n\n"
            f"## Domain Guidance\n{playbook.domains[parent.domain].difficulty_guidance}\n\n"
            f"## Global Guardrails\n{guardrails}\n\n"
            f"## Parent Task ({parent.task_id})\n"
            f"### instruction.md\n{parent.instruction}\n\n"
            f"{context}\n"
            f"{repair_block}\n"
            "Return ONLY a single valid JSON object with keys:\n"
            "  instruction (str),\n"
            "  workspace_files (dict[rel_path, content]),\n"
            "  solve_script (str, executable bash script),\n"
            "  test_script (str, executable bash writing 0.0/1.0 to ${VERIFIER_LOG_DIR:-/logs/verifier}/reward.txt),\n"
            "  decoys (dict[name.sh, bash_script], at least 2 plausible wrong scripts),\n"
            "  capability_invariants (list[str]).\n"
            "CRITICAL: The parent's solve.sh MUST fail your new tests/test.sh, while your new solve_script MUST pass!"
        )
        raw = self.client.complete_json(self.model, prompt)
        parent_spec = parent.to_spec()
        task_id = f"{parent.seed_id}_{arm}_g{generation}_c{candidate_idx}"
        merged_ws = dict(parent_spec.workspace_files)
        if isinstance(raw.get("workspace_files"), dict):
            merged_ws.update(raw["workspace_files"])
        spec = HarborTaskSpec(
            task_id=task_id,
            seed_id=parent.seed_id,
            domain=parent.domain,
            generation=generation,
            arm=arm,
            parent_id=parent.task_id,
            operator_used=operator.name,
            capability_tag=parent.capability_tag,
            capability_invariants=list(raw.get("capability_invariants") or parent_spec.capability_invariants),
            instruction=str(raw["instruction"]),
            workspace_files=merged_ws,
            dockerfile=parent_spec.dockerfile,
            solve_script=str(raw["solve_script"]),
            test_script=str(raw["test_script"]),
            decoys=dict(raw["decoys"]),
            verifier_timeout_sec=parent_spec.verifier_timeout_sec,
            agent_timeout_sec=parent_spec.agent_timeout_sec,
            docker_image=parent_spec.docker_image,
        )
        spec.validate()
        return spec


class DeterministicMockEvolver(BaseEvolver):
    """Offline deterministic evolver for CI/smoke testing all 5 arms with zero API cost.

    Evolves each parent Harbor task by adding a concrete, verifiable generation-specific
    state requirement so the parent's `solve.sh` genuinely fails while the evolved oracle passes.
    """

    def evolve(
        self,
        parent: HarborTaskDir,
        operator: HarborOperator,
        playbook: HarborPlaybook,
        generation: int,
        arm: str,
        candidate_idx: int,
        repair_feedback: str = "",
    ) -> HarborTaskSpec:
        del playbook, repair_feedback
        base = parent.to_spec()
        marker_name = f"gen_{generation}_c{candidate_idx}_proof.txt"
        expected_token = f"{parent.seed_id}:{arm}:g{generation}:{operator.name}:c{candidate_idx}"
        task_id = f"{parent.seed_id}_{arm}_g{generation}_c{candidate_idx}"

        evolved_instruction = (
            base.instruction
            + f"\n\n[Evolution G{generation} · operator={operator.name}]\n"
            + f"In addition to the core task requirements, write the exact verification token "
            + f"`{expected_token}` to `{marker_name}` in the workspace."
        )
        evolved_solve = (
            base.solve_script.rstrip()
            + f"\nprintf '%s\\n' '{expected_token}' > \"${{WORKSPACE_DIR:-$PWD}}/{marker_name}\"\n"
        )
        # Wrap parent verifier: first verify original task invariants, then verify new G(t) requirement!
        evolved_test = (
            base.test_script.rstrip()
            + "\n"
            + 'LOG_DIR="${VERIFIER_LOG_DIR:-/logs/verifier}"\n'
            + 'WS="${WORKSPACE_DIR:-$PWD}"\n'
            + 'if [ "$(cat "$LOG_DIR/reward.txt" 2>/dev/null | tail -n 1)" = "1.0" ] || [ "$(cat "$LOG_DIR/reward.txt" 2>/dev/null | tail -n 1)" = "1" ]; then\n'
            + f'  if [ ! -f "$WS/{marker_name}" ] || [ "$(cat "$WS/{marker_name}")" != "{expected_token}" ]; then\n'
            + '    echo "0.0" > "$LOG_DIR/reward.txt"\n'
            + '  fi\n'
            + "fi\n"
        )
        evolved_decoys = dict(base.decoys)
        evolved_decoys[f"decoy_g{generation}_wrong_token.sh"] = (
            base.solve_script.rstrip()
            + f"\nprintf '%s\\n' 'WRONG_TOKEN' > \"${{WORKSPACE_DIR:-$PWD}}/{marker_name}\"\n"
        )
        return HarborTaskSpec(
            task_id=task_id,
            seed_id=base.seed_id,
            domain=base.domain,
            generation=generation,
            arm=arm,
            parent_id=parent.task_id,
            operator_used=operator.name,
            capability_tag=base.capability_tag,
            capability_invariants=list(base.capability_invariants),
            instruction=evolved_instruction,
            workspace_files=dict(base.workspace_files),
            dockerfile=base.dockerfile,
            solve_script=evolved_solve,
            test_script=evolved_test,
            decoys=evolved_decoys,
            verifier_timeout_sec=base.verifier_timeout_sec,
            agent_timeout_sec=base.agent_timeout_sec,
            docker_image=base.docker_image,
        )


def evaluate_task_on_ladder(
    task_dir: Path,
    ladder: list[LadderModel],
    backend: ExecutionBackend,
    agent_runner: AgentRunnerFn | None = None,
) -> list[dict[str, Any]]:
    """Evaluate a Harbor task across all weak/strong ladder models via the exact same backend."""
    results = []
    for lm in ladder:
        trial: TrialResult = backend.run_trial(
            task_dir=task_dir,
            agent=lm.agent,
            model=lm.model_id,
            agent_runner=agent_runner,
        )
        results.append({
            "model": lm.model_id,
            "tier": lm.tier,
            "agent": lm.agent,
            "reward": trial.reward,
            "passed": trial.passed,
            "latency_seconds": trial.latency_seconds,
            "error": trial.error,
            "error_reason": trial.error_reason,
        })
    return results


def compute_ladder_metrics(
    evals: list[dict[str, Any]],
    novelty: float,
    fidelity: float = 1.0,
) -> TaskMetrics | None:
    weak = [e["passed"] for e in evals if e["tier"] == "weak"]
    strong = [e["passed"] for e in evals if e["tier"] == "strong"]
    if not weak or not strong or any(e["error"] for e in evals if e["tier"] in ("weak", "strong")):
        return None
    return score_task(mean(weak), mean(strong), fidelity=fidelity, novelty=novelty)


@dataclass
class EngineConfig:
    arm: str = "rsi"
    generations: int = 2
    candidates_per_seed: int = 2
    max_repairs: int = 1
    adaptive_candidates: bool = True
    adaptive_threshold: float = 0.55
    seed: int = 42


def run_evolution(
    dataset_dir: Path,
    outdir: Path,
    backend: ExecutionBackend,
    evolver: BaseEvolver,
    ladder: list[LadderModel],
    config: EngineConfig,
    meta_evolver: BaseMetaEvolver | None = None,
    playbook: HarborPlaybook | None = None,
    agent_runner: AgentRunnerFn | None = None,
) -> dict[str, Any]:
    """Execute one full multi-generation evolution run for any of the 5 supported arms."""
    if config.arm not in SUPPORTED_ARMS:
        raise ValueError(f"Unsupported arm {config.arm!r}; expected one of {SUPPORTED_ARMS}")

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    playbooks_dir = outdir / "playbooks"
    telemetry_path = outdir / "telemetry.jsonl"
    rng = random.Random(config.seed)

    g0_tasks = discover_tasks(dataset_dir)
    if not g0_tasks:
        raise ValueError(f"No Harbor tasks discovered in {dataset_dir}")

    domains = sorted({t.domain for t in g0_tasks})
    active_playbook = playbook or build_default_playbook(domains)
    active_playbook.save(playbooks_dir / "playbook_g0.json")
    meta = meta_evolver or TelemetryHeuristicMetaEvolver()

    # Copy G0 tasks into outdir/g0_selected and evaluate on ladder
    g0_dir = outdir / "g0_selected"
    g0_dir.mkdir(parents=True, exist_ok=True)
    current_tasks: list[HarborTaskDir] = []
    g0_eval_records = []
    for t in g0_tasks:
        dest = g0_dir / t.path.name
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(t.path, dest)
        loaded = load_task_dir(dest)
        current_tasks.append(loaded)
        evals = evaluate_task_on_ladder(loaded.path, ladder, backend, agent_runner)
        metrics = compute_ladder_metrics(evals, novelty=0.0)
        g0_eval_records.append({
            "task_id": loaded.task_id,
            "seed_id": loaded.seed_id,
            "domain": loaded.domain,
            "generation": 0,
            "arm": "seed",
            "evals": evals,
            "metrics": metrics.to_dict() if metrics else None,
        })
    write_dataset_manifest(g0_dir, f"{config.arm}_g0", [t.path for t in current_tasks])
    (outdir / "g0_eval.json").write_text(
        json.dumps({"generation": 0, "arm": config.arm, "tasks": g0_eval_records}, indent=2) + "\n",
        encoding="utf-8",
    )

    summary: dict[str, Any] = {
        "arm": config.arm,
        "seed": config.seed,
        "generations": config.generations,
        "ladder": [m.to_dict() for m in ladder],
        "by_generation": {
            "g0": _summarize_gen_records(g0_eval_records),
        },
    }

    for gen in range(1, config.generations + 1):
        cand_root = outdir / f"g{gen}_candidates"
        sel_root = outdir / f"g{gen}_selected"
        cand_root.mkdir(parents=True, exist_ok=True)
        sel_root.mkdir(parents=True, exist_ok=True)

        gen_telemetry: list[dict[str, Any]] = []
        next_tasks: list[HarborTaskDir] = []
        gen_selected_records: list[dict[str, Any]] = []

        for parent in current_tasks:
            best_cand_dir: Path | None = None
            best_evals: list[dict[str, Any]] | None = None
            best_metrics: TaskMetrics | None = None
            best_operator = ""

            for c_idx in range(1, config.candidates_per_seed + 1):
                if config.arm == "perturbation":
                    operator = active_playbook.domains[parent.domain].operators[0]
                elif config.arm == "best_of_n":
                    operator = active_playbook.sample_operator(parent.domain, rng, uniform=True)
                else:
                    operator = active_playbook.sample_operator(parent.domain, rng, uniform=False)

                repair_feedback = ""
                gate_report: HarborGateReport | None = None
                cand_dir: Path | None = None

                for attempt in range(config.max_repairs + 1):
                    try:
                        spec = evolver.evolve(
                            parent=parent,
                            operator=operator,
                            playbook=active_playbook,
                            generation=gen,
                            arm=config.arm,
                            candidate_idx=c_idx,
                            repair_feedback=repair_feedback,
                        )
                        cand_dir = materialize_task(spec, cand_root, overwrite=True)
                    except Exception as exc:
                        gate_report = HarborGateReport(
                            passed=False,
                            gate_mode="naive" if config.arm == "naive" else "coupled",
                            failed_stage="evolver_schema",
                            details=str(exc),
                            checks={"schema_structure": False},
                        )
                        repair_feedback = f"Schema error: {exc}"
                        continue

                    if config.arm == "naive":
                        gate_report = run_naive_gate(cand_dir, backend)
                    else:
                        gate_report = run_coupled_gate(
                            cand_dir,
                            backend,
                            parent_task_dir=parent.path,
                            require_determinism_repeat=True,
                        )
                    if gate_report.passed:
                        break
                    repair_feedback = f"Failed stage `{gate_report.failed_stage}`: {gate_report.details}"

                assert gate_report is not None
                evals = None
                metrics = None
                if gate_report.passed and cand_dir is not None:
                    loaded_cand = load_task_dir(cand_dir)
                    evals = evaluate_task_on_ladder(loaded_cand.path, ladder, backend, agent_runner)
                    nov = prompt_novelty(parent.instruction, loaded_cand.instruction)
                    metrics = compute_ladder_metrics(evals, novelty=nov)

                    if metrics is not None and (best_metrics is None or metrics.fitness > best_metrics.fitness):
                        best_cand_dir = cand_dir
                        best_evals = evals
                        best_metrics = metrics
                        best_operator = operator.name

                rec = {
                    "generation": gen,
                    "arm": config.arm,
                    "seed_id": parent.seed_id,
                    "parent_id": parent.task_id,
                    "domain": parent.domain,
                    "candidate_idx": c_idx,
                    "operator": operator.name,
                    "gate_mode": gate_report.gate_mode,
                    "gate_passed": gate_report.passed,
                    "failed_stage": gate_report.failed_stage,
                    "gate_details": gate_report.details,
                    "metrics": metrics.to_dict() if metrics else None,
                }
                gen_telemetry.append(rec)
                with telemetry_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

                # Adaptive candidate budget: stop early once slot 1 clears threshold and is non-saturated.
                if (
                    config.adaptive_candidates
                    and config.arm != "best_of_n"
                    and metrics is not None
                    and not metrics.saturated
                    and metrics.fitness >= config.adaptive_threshold
                ):
                    break

            if best_cand_dir is not None and best_evals is not None and best_metrics is not None:
                selected_dest = sel_root / best_cand_dir.name
                if selected_dest.exists():
                    shutil.rmtree(selected_dest)
                shutil.copytree(best_cand_dir, selected_dest)
                sel_task = load_task_dir(selected_dest)
                fallback = False
            else:
                selected_dest = sel_root / parent.path.name
                if selected_dest.exists():
                    shutil.rmtree(selected_dest)
                shutil.copytree(parent.path, selected_dest)
                sel_task = load_task_dir(selected_dest)
                best_evals = evaluate_task_on_ladder(sel_task.path, ladder, backend, agent_runner)
                best_metrics = compute_ladder_metrics(best_evals, novelty=0.0)
                best_operator = "fallback"
                fallback = True

            next_tasks.append(sel_task)
            gen_selected_records.append({
                "task_id": sel_task.task_id,
                "seed_id": sel_task.seed_id,
                "domain": sel_task.domain,
                "generation": gen,
                "arm": config.arm,
                "operator_used": best_operator,
                "fallback": fallback,
                "evals": best_evals,
                "metrics": best_metrics.to_dict() if best_metrics else None,
            })

        write_dataset_manifest(sel_root, f"{config.arm}_g{gen}", [t.path for t in next_tasks])
        (outdir / f"g{gen}_eval.json").write_text(
            json.dumps({"generation": gen, "arm": config.arm, "tasks": gen_selected_records}, indent=2) + "\n",
            encoding="utf-8",
        )
        summary["by_generation"][f"g{gen}"] = {
            **_summarize_gen_records(gen_selected_records),
            "candidates_evaluated": len(gen_telemetry),
            "gate_yield": round(mean(1.0 if r["gate_passed"] else 0.0 for r in gen_telemetry), 4)
            if gen_telemetry
            else 0.0,
        }

        # Outer-loop Meta-Evolver updates Playbook ONLY for the `rsi` arm!
        if config.arm == "rsi" and gen < config.generations:
            active_playbook = meta.update_playbook(active_playbook, gen_telemetry, gen)
            active_playbook.save(playbooks_dir / f"playbook_g{gen}.json")

        current_tasks = next_tasks

    (outdir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _summarize_gen_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r["metrics"] for r in records if r.get("metrics")]
    if not scored:
        return {"tasks": len(records), "scored": 0, "mean_fitness": None, "mean_slope": None, "saturation_rate": None}
    return {
        "tasks": len(records),
        "scored": len(scored),
        "fallbacks": sum(1 for r in records if r.get("fallback")),
        "mean_fitness": round(mean(m["fitness"] for m in scored), 4),
        "mean_slope": round(mean(m["slope"] for m in scored), 4),
        "saturation_rate": round(mean(1.0 if m["saturated"] else 0.0 for m in scored), 4),
    }
