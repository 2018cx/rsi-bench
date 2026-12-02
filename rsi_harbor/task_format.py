"""Standard Harbor task directory specification, validation, and atomic materialization.

Every task directory emitted or consumed by `rsi_harbor` conforms to Harbor's
standard layout (`harbor-framework/harbor` schema_version = "1.4"):

    <task_id>/
    ├── task.toml
    ├── instruction.md
    ├── environment/
    │   ├── Dockerfile
    │   └── workspace/...
    ├── solution/
    │   └── solve.sh
    ├── tests/
    │   └── test.sh
    ├── rsi_meta.json
    └── decoys/
        ├── decoy_01.sh
        └── decoy_02.sh
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import tomllib
from typing import Any


HARBOR_SCHEMA_VERSION = "1.4"
ARMS = ("seed", "rsi", "static", "naive", "perturbation", "best_of_n")
DEFAULT_DOCKERFILE = """FROM python:3.12-slim
RUN mkdir -p /workspace /logs/verifier /solution /tests \\
    && chmod -R 777 /workspace /logs /solution /tests
WORKDIR /workspace
COPY workspace/ /workspace/
CMD ["tail", "-f", "/dev/null"]
"""


def _toml_quote(value: str) -> str:
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    return f'"{escaped}"'


def _safe_rel_path(rel_path: str, label: str = "path") -> Path:
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ValueError(f"{label} must be a non-empty relative path")
    p = Path(rel_path)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"Unsafe {label} (path traversal or absolute path): {rel_path!r}")
    normalized = Path(*[part for part in p.parts if part not in ("", ".")])
    if not normalized.parts:
        raise ValueError(f"Empty normalized {label}: {rel_path!r}")
    return normalized


def _normalize_decoy_name(name: str) -> str:
    safe = _safe_rel_path(name, "decoy name")
    if len(safe.parts) != 1:
        raise ValueError(f"decoy name must be a flat filename, got {name!r}")
    if safe.suffix != ".sh":
        safe = safe.with_suffix(".sh")
    return safe.name


def _validate_identifier(value: str, label: str) -> None:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", value):
        raise ValueError(f"{label} must match [A-Za-z0-9][A-Za-z0-9._-]{{0,127}}, got {value!r}")


@dataclass
class HarborTaskSpec:
    """In-memory representation of a Harbor-compatible RSI-Bench task."""

    task_id: str
    seed_id: str
    domain: str
    generation: int
    arm: str
    parent_id: str | None
    operator_used: str
    capability_tag: str
    capability_invariants: list[str]
    instruction: str
    solve_script: str
    test_script: str
    decoys: dict[str, str]
    workspace_files: dict[str, str] = field(default_factory=dict)
    extra_environment_bytes: dict[str, bytes] = field(default_factory=dict)
    extra_test_bytes: dict[str, bytes] = field(default_factory=dict)
    dockerfile: str = DEFAULT_DOCKERFILE
    verifier_timeout_sec: float = 30.0
    agent_timeout_sec: float = 120.0
    build_timeout_sec: float = 600.0
    docker_image: str | None = None
    cpus: int = 1
    memory_mb: int = 1024
    fallback: bool = False
    extra_metadata: dict[str, Any] = field(default_factory=dict)

    def normalized_decoys(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for name, script in self.decoys.items():
            norm = _normalize_decoy_name(name)
            if norm in out:
                raise ValueError(f"Duplicate normalized decoy filename: {norm!r}")
            out[norm] = script
        return out

    def validate(self) -> None:
        _validate_identifier(self.task_id, "task_id")
        _validate_identifier(self.seed_id, "seed_id")
        _validate_identifier(self.domain, "domain")
        if type(self.generation) is not int or self.generation < 0:
            raise ValueError("generation must be a non-negative int")
        if self.arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}, got {self.arm!r}")
        if self.generation == 0 and self.parent_id is not None:
            raise ValueError("parent_id must be None for generation 0")
        if self.generation > 0 and (not isinstance(self.parent_id, str) or not self.parent_id.strip()):
            raise ValueError("parent_id must be non-empty for generation > 0")
        if not isinstance(self.operator_used, str) or not self.operator_used.strip():
            raise ValueError("operator_used must be non-empty")
        if not re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*", self.capability_tag):
            raise ValueError(f"capability_tag must be snake_case, got {self.capability_tag!r}")
        if not isinstance(self.capability_invariants, list) or not self.capability_invariants:
            raise ValueError("capability_invariants must contain at least 1 string")
        for inv in self.capability_invariants:
            if not isinstance(inv, str) or not inv.strip():
                raise ValueError("capability_invariants entries must be non-empty strings")
        for attr in ("instruction", "solve_script", "test_script", "dockerfile"):
            val = getattr(self, attr)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"{attr} must be a non-empty string")
        if not isinstance(self.decoys, dict) or len(self.decoys) < 2:
            raise ValueError("decoys must be a dict with at least 2 plausible wrong scripts")
        norm_decoys = self.normalized_decoys()
        for name, script in norm_decoys.items():
            if not isinstance(script, str) or not script.strip():
                raise ValueError(f"decoy {name!r} script must be non-empty")
        if not isinstance(self.workspace_files, dict):
            raise ValueError("workspace_files must be a dict[str, str]")
        for rel, content in self.workspace_files.items():
            _safe_rel_path(rel, "workspace file path")
            if not isinstance(content, str):
                raise ValueError(f"workspace file {rel!r} content must be a string")
        for rel, blob in self.extra_environment_bytes.items():
            _safe_rel_path(rel, "extra environment file path")
            if not isinstance(blob, (bytes, bytearray)):
                raise ValueError(f"extra environment file {rel!r} must be bytes")
        for rel, blob in self.extra_test_bytes.items():
            _safe_rel_path(rel, "extra test file path")
            if not isinstance(blob, (bytes, bytearray)):
                raise ValueError(f"extra test file {rel!r} must be bytes")
        if self.verifier_timeout_sec <= 0 or self.agent_timeout_sec <= 0 or self.build_timeout_sec <= 0:
            raise ValueError("timeouts must be positive")

    def render_task_toml(self) -> str:
        # Use Harbor's default shared verifier mode (tests/ are mounted only AFTER
        # the agent exits), so `tests/test.sh` inspects the agent's `/workspace` outputs.
        lines = [
            f"schema_version = {_toml_quote(HARBOR_SCHEMA_VERSION)}",
            "",
            "[task]",
            f"name = {_toml_quote(f'rsi-bench/{self.task_id}')}",
            "",
            "[metadata]",
            f"category = {_toml_quote(self.domain)}",
            f"seed_id = {_toml_quote(self.seed_id)}",
            f"generation = {self.generation}",
            f"arm = {_toml_quote(self.arm)}",
            f"capability_tag = {_toml_quote(self.capability_tag)}",
            f"operator_used = {_toml_quote(self.operator_used)}",
            "",
            "[verifier]",
            f"timeout_sec = {float(self.verifier_timeout_sec):.1f}",
            "",
            "[agent]",
            f"timeout_sec = {float(self.agent_timeout_sec):.1f}",
            "",
            "[environment]",
            f"build_timeout_sec = {float(self.build_timeout_sec):.1f}",
            f"cpus = {int(self.cpus)}",
            f"memory_mb = {int(self.memory_mb)}",
        ]
        if self.docker_image:
            lines.append(f"docker_image = {_toml_quote(self.docker_image)}")
        lines.append("")
        return "\n".join(lines)

    def render_rsi_meta(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "seed_id": self.seed_id,
            "domain": self.domain,
            "generation": self.generation,
            "arm": self.arm,
            "parent_id": self.parent_id,
            "operator_used": self.operator_used,
            "capability_tag": self.capability_tag,
            "capability_invariants": list(self.capability_invariants),
            "decoy_names": sorted(self.normalized_decoys().keys()),
            "fallback": bool(self.fallback),
            "extra_metadata": self.extra_metadata,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HarborTaskSpec":
        spec = cls(**data)
        spec.validate()
        return spec


@dataclass
class HarborTaskDir:
    """Handle to a materialized Harbor task directory on disk."""

    path: Path
    task_toml: dict[str, Any]
    rsi_meta: dict[str, Any]
    instruction: str
    solve_script_path: Path
    test_script_path: Path
    decoy_paths: list[Path]

    @property
    def task_id(self) -> str:
        return str(self.rsi_meta.get("task_id") or self.path.name)

    @property
    def seed_id(self) -> str:
        return str(self.rsi_meta.get("seed_id") or self.task_id)

    @property
    def domain(self) -> str:
        return str(
            self.rsi_meta.get("domain")
            or self.task_toml.get("metadata", {}).get("category")
            or "generic"
        )

    @property
    def generation(self) -> int:
        return int(self.rsi_meta.get("generation", 0))

    @property
    def arm(self) -> str:
        return str(self.rsi_meta.get("arm", "seed"))

    @property
    def parent_id(self) -> str | None:
        val = self.rsi_meta.get("parent_id")
        return str(val) if val else None

    @property
    def operator_used(self) -> str:
        return str(self.rsi_meta.get("operator_used", "seed"))

    @property
    def capability_tag(self) -> str:
        return str(self.rsi_meta.get("capability_tag", "general"))

    @property
    def capability_invariants(self) -> list[str]:
        invs = self.rsi_meta.get("capability_invariants")
        return list(invs) if isinstance(invs, list) else []

    @property
    def fallback(self) -> bool:
        return bool(self.rsi_meta.get("fallback", False))

    @property
    def verifier_timeout_sec(self) -> float:
        return float(self.task_toml.get("verifier", {}).get("timeout_sec", 30.0))

    @property
    def agent_timeout_sec(self) -> float:
        return float(self.task_toml.get("agent", {}).get("timeout_sec", 120.0))

    @property
    def build_timeout_sec(self) -> float:
        return float(self.task_toml.get("environment", {}).get("build_timeout_sec", 600.0))

    @property
    def workspace_dir(self) -> Path:
        return self.path / "environment" / "workspace"

    def to_spec(self) -> HarborTaskSpec:
        workspace_files: dict[str, str] = {}
        extra_env_bytes: dict[str, bytes] = {}
        extra_test_bytes: dict[str, bytes] = {}

        env_dir = self.path / "environment"
        ws_dir = self.workspace_dir
        if ws_dir.is_dir():
            for file_path in sorted(ws_dir.rglob("*")):
                if file_path.is_file():
                    rel = file_path.relative_to(ws_dir).as_posix()
                    raw = file_path.read_bytes()
                    try:
                        workspace_files[rel] = raw.decode("utf-8")
                    except UnicodeDecodeError:
                        extra_env_bytes[f"workspace/{rel}"] = raw

        if env_dir.is_dir():
            for file_path in sorted(env_dir.rglob("*")):
                if not file_path.is_file():
                    continue
                rel = file_path.relative_to(env_dir).as_posix()
                if rel == "Dockerfile" or rel.startswith("workspace/"):
                    continue
                extra_env_bytes[rel] = file_path.read_bytes()

        tests_dir = self.path / "tests"
        if tests_dir.is_dir():
            for file_path in sorted(tests_dir.rglob("*")):
                if not file_path.is_file():
                    continue
                rel = file_path.relative_to(tests_dir).as_posix()
                if rel == "test.sh":
                    continue
                extra_test_bytes[rel] = file_path.read_bytes()

        decoys = {
            p.name: p.read_text(encoding="utf-8", errors="replace")
            for p in sorted(self.decoy_paths)
        }
        dockerfile_path = env_dir / "Dockerfile"
        dockerfile = (
            dockerfile_path.read_text(encoding="utf-8")
            if dockerfile_path.is_file()
            else DEFAULT_DOCKERFILE
        )
        env_cfg = self.task_toml.get("environment", {})
        return HarborTaskSpec(
            task_id=self.task_id,
            seed_id=self.seed_id,
            domain=self.domain,
            generation=self.generation,
            arm=self.arm,
            parent_id=self.parent_id,
            operator_used=self.operator_used,
            capability_tag=self.capability_tag,
            capability_invariants=self.capability_invariants or ["preserve_core_capability"],
            instruction=self.instruction,
            solve_script=self.solve_script_path.read_text(encoding="utf-8"),
            test_script=self.test_script_path.read_text(encoding="utf-8"),
            decoys=decoys,
            workspace_files=workspace_files,
            extra_environment_bytes=extra_env_bytes,
            extra_test_bytes=extra_test_bytes,
            dockerfile=dockerfile,
            verifier_timeout_sec=self.verifier_timeout_sec,
            agent_timeout_sec=self.agent_timeout_sec,
            build_timeout_sec=self.build_timeout_sec,
            docker_image=env_cfg.get("docker_image"),
            cpus=int(env_cfg.get("cpus", 1)),
            memory_mb=int(env_cfg.get("memory_mb", 1024)),
            fallback=self.fallback,
            extra_metadata=dict(self.rsi_meta.get("extra_metadata", {})),
        )


def _write_executable(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = content.replace("\r\n", "\n")
    if not text.endswith("\n"):
        text += "\n"
    path.write_text(text, encoding="utf-8")
    os.chmod(path, 0o755)


def materialize_task(spec: HarborTaskSpec, parent_dir: Path, overwrite: bool = True) -> Path:
    """Atomically write a Harbor-compliant task directory to `<parent_dir>/<task_id>`."""
    spec.validate()
    parent_dir = Path(parent_dir)
    parent_dir.mkdir(parents=True, exist_ok=True)
    target_dir = parent_dir / spec.task_id

    if target_dir.exists() and not overwrite:
        raise FileExistsError(f"Task directory already exists: {target_dir}")

    staging = Path(tempfile.mkdtemp(prefix=f".staging_{spec.task_id}_", dir=parent_dir))
    try:
        (staging / "task.toml").write_text(spec.render_task_toml(), encoding="utf-8")
        (staging / "instruction.md").write_text(
            spec.instruction.rstrip() + "\n", encoding="utf-8"
        )

        env_dir = staging / "environment"
        ws_dir = env_dir / "workspace"
        ws_dir.mkdir(parents=True, exist_ok=True)
        (env_dir / "Dockerfile").write_text(
            spec.dockerfile.rstrip() + "\n", encoding="utf-8"
        )
        for rel, content in spec.workspace_files.items():
            safe_rel = _safe_rel_path(rel, "workspace file")
            dest = ws_dir / safe_rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")
        for rel, blob in spec.extra_environment_bytes.items():
            safe_rel = _safe_rel_path(rel, "extra environment file")
            dest = env_dir / safe_rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(bytes(blob))

        _write_executable(staging / "solution" / "solve.sh", spec.solve_script)
        _write_executable(staging / "tests" / "test.sh", spec.test_script)
        for rel, blob in spec.extra_test_bytes.items():
            safe_rel = _safe_rel_path(rel, "extra test file")
            dest = staging / "tests" / safe_rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(bytes(blob))

        decoy_dir = staging / "decoys"
        decoy_dir.mkdir(parents=True, exist_ok=True)
        for norm_name, script in sorted(spec.normalized_decoys().items()):
            _write_executable(decoy_dir / norm_name, script)

        (staging / "rsi_meta.json").write_text(
            json.dumps(spec.render_rsi_meta(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        if target_dir.exists():
            backup = Path(tempfile.mkdtemp(prefix=f".old_{spec.task_id}_", dir=parent_dir))
            backup.rmdir()
            target_dir.replace(backup)
            try:
                staging.replace(target_dir)
            except Exception:
                backup.replace(target_dir)
                raise
            finally:
                shutil.rmtree(backup, ignore_errors=True)
        else:
            staging.replace(target_dir)
        return target_dir
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def load_task_dir(task_dir: Path) -> HarborTaskDir:
    """Load and structurally validate a Harbor task directory."""
    task_dir = Path(task_dir)
    if not task_dir.is_dir():
        raise FileNotFoundError(f"Task directory not found: {task_dir}")

    toml_path = task_dir / "task.toml"
    instr_path = task_dir / "instruction.md"
    solve_path = task_dir / "solution" / "solve.sh"
    test_path = task_dir / "tests" / "test.sh"

    for required in (toml_path, instr_path, solve_path, test_path):
        if not required.is_file():
            raise ValueError(f"Missing required Harbor file: {required}")

    task_toml = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    instruction = instr_path.read_text(encoding="utf-8").strip()
    if not instruction:
        raise ValueError(f"instruction.md is empty in {task_dir}")

    meta_path = task_dir / "rsi_meta.json"
    if meta_path.is_file():
        rsi_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        meta_section = task_toml.get("metadata", {})
        rsi_meta = {
            "task_id": task_dir.name,
            "seed_id": meta_section.get("seed_id", task_dir.name),
            "domain": meta_section.get("category", "generic"),
            "generation": int(meta_section.get("generation", 0)),
            "arm": meta_section.get("arm", "seed"),
            "parent_id": None,
            "operator_used": meta_section.get("operator_used", "seed"),
            "capability_tag": meta_section.get("capability_tag", "imported_task"),
            "capability_invariants": ["preserve_core_capability"],
            "fallback": False,
        }

    decoy_dir = task_dir / "decoys"
    decoy_paths = sorted(p for p in decoy_dir.glob("*.sh") if p.is_file()) if decoy_dir.is_dir() else []

    return HarborTaskDir(
        path=task_dir,
        task_toml=task_toml,
        rsi_meta=rsi_meta,
        instruction=instruction,
        solve_script_path=solve_path,
        test_script_path=test_path,
        decoy_paths=decoy_paths,
    )


def discover_tasks(dataset_dir: Path) -> list[HarborTaskDir]:
    """Discover all Harbor task subdirectories inside a dataset directory."""
    dataset_dir = Path(dataset_dir)
    if (dataset_dir / "task.toml").is_file():
        return [load_task_dir(dataset_dir)]
    tasks = []
    for child in sorted(dataset_dir.iterdir()):
        if child.is_dir() and not child.name.startswith(".") and (child / "task.toml").is_file():
            tasks.append(load_task_dir(child))
    return tasks


def write_dataset_inventory(dataset_dir: Path, name: str, task_dirs: list[Path]) -> Path:
    """Write RSI-Bench's JSON dataset inventory (`rsi_dataset.json`).

    Uses a dedicated RSI filename rather than `dataset.toml` so Harbor's native
    `harbor run -p <dataset_dir>` discovers task directories cleanly without
    colliding with Harbor Hub's digest-pinned dataset manifest schema.
    """
    dataset_dir = Path(dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": HARBOR_SCHEMA_VERSION,
        "name": name,
        "tasks": [
            {
                "name": task_dir.name,
                "path": task_dir.relative_to(dataset_dir).as_posix(),
            }
            for task_dir in sorted(task_dirs, key=lambda p: p.name)
        ],
    }
    inv_path = dataset_dir / "rsi_dataset.json"
    inv_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return inv_path


# Backwards-compatible alias
write_dataset_manifest = write_dataset_inventory
