"""Generic adapter for importing external Harbor datasets (e.g., terminal-bench@2.0)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
from typing import Any

from ..task_format import HarborTaskDir, HarborTaskSpec, discover_tasks, load_task_dir
from .base import BaseBenchmarkAdapter


class ExternalHarborAdapter(BaseBenchmarkAdapter):
    """Ingests any existing Harbor dataset directory into RSI-Bench."""

    domain = "harbor_external"

    def __init__(self, domain_name: str = "harbor_external"):
        self.domain = domain_name

    def build_starter_seeds(self) -> list[HarborTaskSpec]:
        return []

    def default_operators(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "compound_edge_constraint",
                "weight": 1.0,
                "description": "Add a realistic failure mode or edge invariant to the environment and test suite.",
                "instructions": (
                    "Evolve `instruction.md`, `environment/`, `solution/solve.sh`, and `tests/test.sh` jointly "
                    "so the parent `solve.sh` fails on the new edge invariant while the new oracle passes."
                ),
                "verifier_pattern": "Add deterministic assertions in tests/test.sh covering the new edge condition.",
            },
            {
                "name": "hidden_regression_case",
                "weight": 1.0,
                "description": "Augment tests/test.sh with non-hardcodable secondary test inputs.",
                "instructions": (
                    "Ensure the evolved verifier checks behavior on both visible and hidden inputs/states."
                ),
                "verifier_pattern": "Execute hidden test assertions inside tests/test.sh before emitting reward.txt.",
            },
        ]

    def default_difficulty_guidance(self) -> str:
        return (
            "Preserve the original Harbor task contract (`task.toml`, `instruction.md`, `solution/solve.sh`, "
            "`tests/test.sh` -> reward.txt) while deepening technical edge cases rather than prompt bloat."
        )

    def import_dataset(
        self,
        source_dir: Path,
        dest_dir: Path,
        limit: int | None = None,
    ) -> list[HarborTaskDir]:
        """Copy external Harbor task directories and attach RSI sidecar metadata."""
        source_tasks = discover_tasks(source_dir)
        if limit is not None:
            source_tasks = source_tasks[:limit]
        dest_dir.mkdir(parents=True, exist_ok=True)
        imported: list[HarborTaskDir] = []
        for task in source_tasks:
            target = dest_dir / task.path.name
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(task.path, target)
            meta_path = target / "rsi_meta.json"
            if not meta_path.is_file():
                meta = {
                    "task_id": target.name,
                    "seed_id": target.name,
                    "domain": self.domain,
                    "generation": 0,
                    "arm": "seed",
                    "parent_id": None,
                    "operator_used": "seed",
                    "capability_tag": "external_harbor_task",
                    "capability_invariants": ["preserve_original_harbor_capability"],
                    "decoy_names": [],
                    "extra_metadata": {"imported_from": str(task.path)},
                }
                meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            # Ensure default decoys dir exists (NOP-like decoy if none shipped)
            decoy_dir = target / "decoys"
            decoy_dir.mkdir(exist_ok=True)
            if not list(decoy_dir.glob("*.sh")):
                for idx, body in (
                    (1, "#!/usr/bin/env bash\nexit 0\n"),
                    (2, "#!/usr/bin/env bash\necho 'incomplete attempt' >&2\nexit 0\n"),
                ):
                    p = decoy_dir / f"decoy_0{idx}_stub.sh"
                    p.write_text(body, encoding="utf-8")
                    os.chmod(p, 0o755)
            imported.append(load_task_dir(target))
        return imported
