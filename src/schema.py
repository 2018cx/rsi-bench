"""JSON records shared by the benchmark pipeline."""

from dataclasses import asdict, dataclass, fields
import json
import math
import re
from sys import float_info
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, TypeVar


TRACKS = ("code", "math", "logic", "agent_ops")
ARMS = ("seed", "rsi", "static")
T = TypeVar("T", bound="JsonRecord")


class JsonRecord:
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls: type[T], data: dict[str, Any]) -> T:
        require_fields(data, {field.name for field in fields(cls)}, cls.__name__)
        return cls(**data)


def require_fields(data: Any, expected: set[str], label: str) -> None:
    if not isinstance(data, dict):
        raise ValueError(f"{label} must be an object")
    missing, extra = expected - data.keys(), data.keys() - expected
    if missing or extra:
        raise ValueError(
            f"{label} fields: missing {sorted(missing)}, unexpected {sorted(map(str, extra))}"
        )


def require_text(value: Any, label: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")


def require_text_list(value: Any, minimum: int, label: str) -> None:
    if not isinstance(value, list) or len(value) < minimum:
        raise ValueError(f"{label} must be a list of at least {minimum} strings")
    for item in value:
        require_text(item, label)


@dataclass
class Task(JsonRecord):
    task_id: str
    seed_id: str
    track: str
    generation: int
    arm: str
    parent_id: str | None
    operator_used: str
    capability_tag: str
    capability_invariants: list[str]
    prompt: str
    response_format: str
    reference_solution: str
    reference_solver_code: str
    verifier_code: str
    decoy_wrong_answers: list[str]

    def validate(self) -> None:
        if self.track not in TRACKS:
            raise ValueError("track must be code, math, logic, or agent_ops")
        if type(self.generation) is not int or self.generation < 0:
            raise ValueError("generation must be a non-negative integer")
        if self.arm not in ARMS:
            raise ValueError("arm must be seed, rsi, or static")
        if self.generation == 0:
            if self.parent_id is not None:
                raise ValueError("parent_id must be null for generation 0")
        else:
            require_text(self.parent_id, "parent_id")

        for name in ("task_id", "seed_id", "operator_used", "capability_tag", "prompt",
                     "reference_solution", "verifier_code"):
            require_text(getattr(self, name), name)
        if not re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*", self.capability_tag):
            raise ValueError("capability_tag must be snake_case")
        require_text_list(self.capability_invariants, 1, "capability_invariants")
        require_text_list(self.decoy_wrong_answers, 2, "decoy_wrong_answers")
        expected_format = "python_code" if self.track == "code" else "json_answer"
        if self.response_format != expected_format:
            raise ValueError(f"{self.track} requires response_format={expected_format}")
        if not isinstance(self.reference_solver_code, str):
            raise ValueError("reference_solver_code must be a string")
        if self.track != "code" or self.reference_solver_code:
            require_text(self.reference_solver_code, "reference_solver_code")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Task":
        task = super().from_dict(data)
        task.validate()
        return task


@dataclass
class GateResult(JsonRecord):
    passed: bool
    failed_stage: str
    details: str
    checks: dict[str, bool | None]


@dataclass
class ModelEval(JsonRecord):
    model: str
    tier: str
    passed: bool
    reason: str
    candidate: str = ""
    error: bool = False
    latency_seconds: float | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelEval":
        if isinstance(data, dict) and "latency_seconds" not in data:
            data = {"latency_seconds": None, **data}
        return super().from_dict(data)


@dataclass
class TaskEvalSummary(JsonRecord):
    task_id: str
    model_evals: list[ModelEval]
    fidelity_score: float = 1.0
    unambiguous: bool = True
    fidelity_reason: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaskEvalSummary":
        summary = super().from_dict(data)
        summary.model_evals = [ModelEval.from_dict(item) for item in summary.model_evals]
        return summary


@dataclass
class Operator(JsonRecord):
    name: str
    weight: float
    description: str
    instructions: str
    verifier_pattern: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Operator":
        operator = super().from_dict(data)
        for name in ("name", "description", "instructions", "verifier_pattern"):
            require_text(getattr(operator, name), name)
        weight = operator.weight
        if (type(weight) not in (int, float) or weight <= 0
                or weight > float_info.max
                or not math.isfinite(weight)):
            raise ValueError(f"{operator.name} weight must be positive and finite")
        return operator


@dataclass
class TrackPlaybook:
    operators: list[Operator]
    difficulty_guidance: str


@dataclass
class Playbook(JsonRecord):
    version: int
    parent_version: int | None
    global_guardrails: list[str]
    tracks: dict[str, TrackPlaybook]
    changelog: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Playbook":
        require_fields(data, {field.name for field in fields(cls)}, cls.__name__)
        version, parent_version = data["version"], data["parent_version"]
        if type(version) is not int or version < 0:
            raise ValueError("version must be a non-negative integer")
        if version == 0 and parent_version is not None:
            raise ValueError("version 0 requires a null parent_version")
        if version > 0 and (type(parent_version) is not int or parent_version != version - 1):
            raise ValueError("parent_version must be version - 1")
        require_text_list(data["global_guardrails"], 1, "global_guardrails")
        require_text(data["changelog"], "changelog")
        require_fields(data["tracks"], set(TRACKS), "tracks")
        tracks = {}
        for track, entry in data["tracks"].items():
            require_fields(entry, {"operators", "difficulty_guidance"}, track)
            require_text(entry["difficulty_guidance"], f"{track}.difficulty_guidance")
            if not isinstance(entry["operators"], list) or not entry["operators"]:
                raise ValueError(f"{track}.operators must be a non-empty list")
            operators = [Operator.from_dict(item) for item in entry["operators"]]
            names = {operator.name for operator in operators}
            if len(names) != len(operators):
                raise ValueError(f"{track} contains duplicate operator names")
            tracks[track] = TrackPlaybook(operators, entry["difficulty_guidance"])
        return cls(version, parent_version, data["global_guardrails"], tracks, data["changelog"])


def write_text(path: Path, content: str) -> None:
    """Publish complete checkpoints even if the runner is interrupted."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", errors="backslashreplace",
                            dir=path.parent, delete=False) as temp:
        temporary_path = Path(temp.name)
        try:
            temp.write(content)
            temp.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def write_json(path: Path, data: Any) -> None:
    write_text(path, json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
