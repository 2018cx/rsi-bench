"""Base adapter contract for plugging any verifiable benchmark into RSI-Bench."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from ..task_format import HarborTaskDir, HarborTaskSpec


class BaseBenchmarkAdapter(ABC):
    """Interface each collaborator implements to onboard a benchmark vertical.

    Implementing a new benchmark vertical (e.g., tau2-bench, BFCL, BIRD-SQL,
    Terminal-Bench) only requires subclassing `BaseBenchmarkAdapter` and
    registering it in `ADAPTER_REGISTRY`.
    """

    domain: str = "generic"

    @abstractmethod
    def build_starter_seeds(self) -> list[HarborTaskSpec]:
        """Return validated G0 HarborTaskSpec starter seeds for this domain."""

    @abstractmethod
    def default_operators(self) -> list[dict[str, Any]]:
        """Return initial G0 structural evolution operators for this domain."""

    @abstractmethod
    def default_difficulty_guidance(self) -> str:
        """Return domain-specific guidance preventing grind/length inflation."""

    def build_evolver_context(self, task: HarborTaskDir) -> str:
        """Summarize workspace assets & verifier contracts for the Evolver."""
        files = []
        if task.workspace_dir.is_dir():
            for p in sorted(task.workspace_dir.rglob("*")):
                if p.is_file():
                    rel = p.relative_to(task.workspace_dir).as_posix()
                    content = p.read_text(encoding="utf-8", errors="replace")
                    preview = content[:1200] + ("\n...[truncated]" if len(content) > 1200 else "")
                    files.append(f"### workspace/{rel}\n```\n{preview}\n```")
        ws_block = "\n\n".join(files) if files else "(empty workspace)"
        solve_text = task.solve_script_path.read_text(encoding="utf-8", errors="replace")[:1500]
        test_text = task.test_script_path.read_text(encoding="utf-8", errors="replace")[:1500]
        return (
            f"Domain: {self.domain}\n"
            f"Capability tag: {task.capability_tag}\n"
            f"Invariants: {task.capability_invariants}\n\n"
            f"## Workspace Files\n{ws_block}\n\n"
            f"## Current Oracle (solution/solve.sh)\n```bash\n{solve_text}\n```\n\n"
            f"## Current Verifier (tests/test.sh)\n```bash\n{test_text}\n```"
        )

    def load_external_seeds(self, source_path: Path, limit: int | None = None) -> list[HarborTaskSpec]:
        """Optional hook for collaborators to convert an external benchmark repo into HarborTaskSpecs."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement load_external_seeds(); "
            f"use build_starter_seeds() or override load_external_seeds() for {source_path}."
        )
