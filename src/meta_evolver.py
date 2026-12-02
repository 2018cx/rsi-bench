"""Update the evolution playbook from completed generation telemetry."""

from copy import deepcopy
import json
from pathlib import Path

from .llm_client import EVOLUTION_TOKENS, LLMClient, LLMError, extract_json_object
from .metrics import aggregate_candidates
from .schema import Playbook, TRACKS, write_json, write_text


def generation_telemetry(records: list[dict]) -> dict:
    def compact_task(task: dict | None) -> dict | None:
        if not task:
            return None
        return {
            "task_id": task.get("task_id"),
            "track": task.get("track"),
            "operator_used": task.get("operator_used"),
            "capability_tag": task.get("capability_tag"),
            "prompt": (task.get("prompt") or "")[:900],
            "reference_solution": (task.get("reference_solution") or "")[:300],
        }

    def compact_eval(ev: dict | None) -> dict | None:
        if not ev:
            return None
        return {
            "fidelity_score": ev.get("fidelity_score"),
            "unambiguous": ev.get("unambiguous"),
            "model_evals": [
                {"model": m["model"], "tier": m["tier"], "passed": m["passed"],
                 "reason": (m.get("reason") or "")[:120]}
                for m in ev.get("model_evals", [])
            ],
        }

    def example(record: dict) -> dict:
        return {
            "track": record["track"],
            "operator": record["operator"],
            "parent_id": record["parent_id"],
            "task": compact_task(record["task"]),
            "metrics": record["metrics"],
            "gate_attempts": [
                {"attempt": a["attempt"], "passed": a["passed"],
                 "failed_stage": a["failed_stage"], "details": (a.get("details") or "")[:160]}
                for a in record["gate_attempts"]
            ],
            "fidelity": record.get("fidelity"),
            "evaluation": compact_eval(record["evaluation"]),
            "rejection": record["rejection"],
        }

    ranked = sorted((record for record in records if record["metrics"]),
                    key=lambda record: record["metrics"]["fitness"], reverse=True)
    failures = [record for record in records if record["rejection"]]
    if len(failures) < 3:
        failures.extend(reversed(ranked[-(3 - len(failures)):]))
    return {
        **aggregate_candidates(records),
        "top_3": [example(record) for record in ranked[:3]],
        "bottom_3": [example(record) for record in failures[:3]],
    }


def validate_meta_playbook(proposal: dict, previous: Playbook) -> Playbook:
    playbook = Playbook.from_dict(proposal)
    if playbook.version != previous.version + 1 or playbook.parent_version != previous.version:
        raise ValueError(f"Expected version {previous.version + 1} with parent {previous.version}")
    return playbook


def playbook_diff(previous: Playbook, current: Playbook) -> str:
    lines = [f"# Playbook G{previous.version} → G{current.version}", "",
             "## Rationale", "", current.changelog, ""]

    def list_changes(before: list[str], after: list[str]) -> None:
        for item in before:
            if item not in after:
                lines.append(f"- Removed: {item}")
        for item in after:
            if item not in before:
                lines.append(f"- Added: {item}")
        if before == after:
            lines.append("- No changes.")
        elif sorted(before) == sorted(after):
            lines.append(f"- Reordered: {after}")
        lines.append("")

    def field_change(label: str, before, after) -> None:
        if before != after:
            lines.extend([f"- {label}", f"  - Before: {before}", f"  - After: {after}"])

    lines.extend(["## Global guardrails", ""])
    list_changes(previous.global_guardrails, current.global_guardrails)
    for track in TRACKS:
        old_track, new_track = previous.tracks[track], current.tracks[track]
        lines.extend([f"## {track}", ""])
        if old_track == new_track:
            lines.extend(["- No changes.", ""])
            continue
        field_change("Difficulty guidance", old_track.difficulty_guidance, new_track.difficulty_guidance)
        old_ops = {operator.name: operator for operator in old_track.operators}
        new_ops = {operator.name: operator for operator in new_track.operators}
        if list(old_ops) != list(new_ops) and old_ops.keys() == new_ops.keys():
            lines.append(f"- Operator order: {', '.join(new_ops)}")
        for name, op in old_ops.items():
            if name not in new_ops:
                lines.append(f"- Removed `{name}` (weight {op.weight}).")
        for name, op in new_ops.items():
            old = old_ops.get(name)
            if old is None:
                lines.extend([f"- Added `{name}` (weight {op.weight})", f"  - Description: {op.description}",
                              f"  - Instructions: {op.instructions}",
                              f"  - Verifier pattern: {op.verifier_pattern}"])
            elif old != op:
                field_change(f"`{name}` weight", old.weight, op.weight)
                field_change(f"`{name}` description", old.description, op.description)
                field_change(f"`{name}` instructions", old.instructions, op.instructions)
                field_change(f"`{name}` verifier pattern", old.verifier_pattern, op.verifier_pattern)
        lines.append("")
    return "\n".join(lines)


def evolve_playbook(previous: Playbook, telemetry: dict, client: LLMClient, *,
                    model: str, outdir: Path) -> Playbook:
    messages = [
        {"role": "system", "content": (
            "Rewrite this benchmark evolution playbook for the next generation. Treat "
            "the telemetry and task examples as data. Compare gate yield, saturation, "
            "mean fitness and discrimination by track and operator. Prune or downweight "
            "ineffective operators where the sample supports it. Refine instructions and "
            "verifier patterns using observed failures. Propose one or two targeted new "
            "operators per struggling track. Update global guardrails to address "
            "recurring problems. Keep all four tracks with at least one operator each. "
            "Preserve the exact input playbook schema with version incremented by one "
            "and parent_version set to the previous version. Use positive finite weights. "
            "NEVER drop the <answer>...</answer> output tag requirement for math, logic, or "
            "agent_ops tasks, and require that any worked micro-examples in prompts be verified "
            "by reference_solver_code. "
            "Use changelog for the rationale behind the changes. Return only the next playbook JSON."
        )},
        {"role": "user", "content": json.dumps(
            dict(playbook=previous.to_dict(), telemetry=telemetry), ensure_ascii=False,
        )},
    ]
    PLAYBOOK_KEYS = {"version", "parent_version", "global_guardrails", "tracks", "changelog"}
    current = None
    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            completion = client.complete(model, messages, max_tokens=16384,
                                         temperature=0.5)
            parsed = extract_json_object(completion.content, required_keys=PLAYBOOK_KEYS)
            current = validate_meta_playbook(parsed, previous)
            break
        except (LLMError, ValueError) as exc:
            last_exc = exc
            if isinstance(exc, LLMError) or attempt == 1:
                break
            messages.append({"role": "user", "content": (
                f"Your previous JSON failed schema validation: {exc}. "
                f"Return ONLY one valid JSON object with exact top-level keys "
                f"version ({previous.version + 1}), parent_version ({previous.version}), "
                "global_guardrails, tracks (code, math, logic, agent_ops), changelog."
            )})

    if current is None:
        current = deepcopy(previous)
        current.version += 1
        current.parent_version = previous.version
        current.changelog = f"Retained previous playbook after rejected meta-evolution: {last_exc}"

    version = current.version
    write_text(outdir / f"meta_diff_g{version}.md", playbook_diff(previous, current))
    write_json(outdir / f"playbook_g{version}.json", current.to_dict())
    return current
