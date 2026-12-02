"""Generic adapter for importing external Harbor datasets (e.g., terminal-bench@2.0)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

from ..task_format import HarborTaskDir, HarborTaskSpec, discover_tasks, load_task_dir
from .base import BaseBenchmarkAdapter


def _paths_overlap(a: Path, b: Path) -> bool:
    ra, rb = a.resolve(), b.resolve()
    return ra == rb or ra in rb.parents or rb in ra.parents


class ExternalHarborAdapter(BaseBenchmarkAdapter):
    """Ingests any existing Harbor dataset directory into RSI-Bench safely and losslessly."""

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
            "`tests/test.sh` -> reward.txt/reward.json) while deepening technical edge cases rather than prompt bloat."
        )

    def import_dataset(
        self,
        source_dir: Path,
        dest_dir: Path,
        limit: int | None = None,
    ) -> list[HarborTaskDir]:
        """Copy external Harbor task directories atomically without aliasing/deleting source."""
        source_dir = Path(source_dir)
        dest_dir = Path(dest_dir)
        if _paths_overlap(source_dir, dest_dir):
            raise ValueError(
                f"Refusing to import: source ({source_dir}) and destination ({dest_dir}) overlap!"
            )

        source_tasks = discover_tasks(source_dir)
        if limit is not None:
            source_tasks = source_tasks[:limit]
        dest_dir.mkdir(parents=True, exist_ok=True)
        imported: list[HarborTaskDir] = []
        for task in source_tasks:
            target = dest_dir / task.path.name
            staging = Path(tempfile.mkdtemp(prefix=f".import_{task.path.name}_", dir=dest_dir))
            try:
                staging.rmdir()
                shutil.copytree(task.path, staging)

                decoy_dir = staging / "decoys"
                decoy_dir.mkdir(exist_ok=True)
                existing_decoys = sorted(p.name for p in decoy_dir.glob("*.sh") if p.is_file())
                stub_generated = False
                if not existing_decoys:
                    stub_generated = True
                    for idx, body in (
                        (1, "#!/usr/bin/env bash\nexit 0\n"),
                        (2, "#!/usr/bin/env bash\necho 'incomplete attempt' >&2\nexit 0\n"),
                    ):
                        p = decoy_dir / f"decoy_0{idx}_stub.sh"
                        p.write_text(body, encoding="utf-8")
                        os.chmod(p, 0o755)
                    existing_decoys = sorted(p.name for p in decoy_dir.glob("*.sh") if p.is_file())

                meta_path = staging / "rsi_meta.json"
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
                        "decoy_names": existing_decoys,
                        "fallback": False,
                        "extra_metadata": {
                            "imported_from": str(task.path),
                            "stub_decoys_generated": stub_generated,
                        },
                    }
                    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

                if target.exists():
                    shutil.rmtree(target)
                staging.replace(target)
                imported.append(load_task_dir(target))
            except Exception:
                shutil.rmtree(staging, ignore_errors=True)
                raise
        return imported
