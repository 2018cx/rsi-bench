"""Domain-extensible Evolution Playbook for Harbor-native RSI-Bench."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
from typing import Any

from .adapters import get_adapter


@dataclass
class HarborOperator:
    name: str
    weight: float
    description: str
    instructions: str
    verifier_pattern: str

    def validate(self) -> None:
        for field_name in ("name", "description", "instructions", "verifier_pattern"):
            val = getattr(self, field_name)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"Operator.{field_name} must be non-empty")
        if type(self.weight) not in (int, float) or not math.isfinite(self.weight) or self.weight <= 0:
            raise ValueError(f"Operator {self.name!r} weight must be positive and finite")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HarborOperator":
        op = cls(**data)
        op.validate()
        return op


@dataclass
class DomainPlaybook:
    operators: list[HarborOperator]
    difficulty_guidance: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "operators": [op.to_dict() for op in self.operators],
            "difficulty_guidance": self.difficulty_guidance,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DomainPlaybook":
        ops = [HarborOperator.from_dict(o) for o in data["operators"]]
        if not ops:
            raise ValueError("DomainPlaybook must contain at least one operator")
        names = [o.name for o in ops]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate operator names: {names}")
        guidance = data["difficulty_guidance"]
        if not isinstance(guidance, str) or not guidance.strip():
            raise ValueError("difficulty_guidance must be non-empty")
        return cls(operators=ops, difficulty_guidance=guidance)


@dataclass
class HarborPlaybook:
    version: int
    parent_version: int | None
    global_guardrails: list[str]
    domains: dict[str, DomainPlaybook]
    changelog: str

    def validate(self) -> None:
        if type(self.version) is not int or self.version < 0:
            raise ValueError("version must be a non-negative integer")
        if self.version == 0 and self.parent_version is not None:
            raise ValueError("version 0 requires parent_version=None")
        if self.version > 0 and self.parent_version != self.version - 1:
            raise ValueError("parent_version must equal version - 1")
        if not self.global_guardrails:
            raise ValueError("global_guardrails must be non-empty")
        if not self.domains:
            raise ValueError("domains must be non-empty")

    def sample_operator(self, domain: str, rng: random.Random, uniform: bool = False) -> HarborOperator:
        dp = self.domains[domain]
        if uniform:
            return rng.choice(dp.operators)
        weights = [op.weight for op in dp.operators]
        return rng.choices(dp.operators, weights=weights, k=1)[0]

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "parent_version": self.parent_version,
            "global_guardrails": list(self.global_guardrails),
            "domains": {k: v.to_dict() for k, v in self.domains.items()},
            "changelog": self.changelog,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HarborPlaybook":
        pb = cls(
            version=data["version"],
            parent_version=data["parent_version"],
            global_guardrails=list(data["global_guardrails"]),
            domains={k: DomainPlaybook.from_dict(v) for k, v in data["domains"].items()},
            changelog=data["changelog"],
        )
        pb.validate()
        return pb

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "HarborPlaybook":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


DEFAULT_GLOBAL_GUARDRAILS = [
    "Every evolved task MUST preserve valid Harbor format (task.toml, instruction.md, environment/, solution/solve.sh, tests/test.sh).",
    "solution/solve.sh MUST NEVER read tests/ or write reward.txt directly.",
    "tests/test.sh MUST write deterministic scalar reward (0.0 or 1.0) to ${VERIFIER_LOG_DIR:-/logs/verifier}/reward.txt.",
    "Increase reasoning/policy/systems depth rather than prompt length or repetitive mechanical grind.",
    "Ship at least 2 realistic decoy scripts that fail tests/test.sh, and ensure the parent solve.sh fails the evolved tests/test.sh.",
]


def build_default_playbook(domains: list[str]) -> HarborPlaybook:
    """Build a G0 HarborPlaybook automatically from registered domain adapters."""
    domain_map: dict[str, DomainPlaybook] = {}
    for domain in sorted(set(domains)):
        adapter = get_adapter(domain)
        ops = [HarborOperator.from_dict(o) for o in adapter.default_operators()]
        domain_map[domain] = DomainPlaybook(
            operators=ops,
            difficulty_guidance=adapter.default_difficulty_guidance(),
        )
    pb = HarborPlaybook(
        version=0,
        parent_version=None,
        global_guardrails=list(DEFAULT_GLOBAL_GUARDRAILS),
        domains=domain_map,
        changelog="Initial G0 HarborPlaybook generated from registered domain adapters.",
    )
    pb.validate()
    return pb
