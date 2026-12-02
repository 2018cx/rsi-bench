"""Double-blind human expert audit pack exporter and Cohen's kappa scorer."""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any

from .task_format import discover_tasks


VALID_VERDICTS = ("SOUND", "MINOR_ISSUE", "FLAWED")


def export_blind_audit_pack(
    arm_dirs: dict[str, Path],
    out_dir: Path,
    samples_per_arm: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Shuffle & anonymize evolved Harbor tasks across arms for double-blind expert review.

    Outputs:
      - `blind_review_sheet.json`: Annotator-facing template (arm/task_id stripped!)
      - `blind_review_packet.md`: Readable Markdown packet for human reviewers
      - `sealed_answer_key.json`: Private mapping from blind_id -> (arm, task_id, domain)
    """
    rng = random.Random(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pool: list[tuple[str, Any]] = []
    for arm_name, dir_path in sorted(arm_dirs.items()):
        tasks = discover_tasks(Path(dir_path))
        rng.shuffle(tasks)
        for task in tasks[:samples_per_arm]:
            pool.append((arm_name, task))

    rng.shuffle(pool)

    sealed_key: dict[str, dict[str, str]] = {}
    review_rows: list[dict[str, Any]] = []
    md_sections = [
        "# RSI-Bench Double-Blind Expert Audit Packet",
        "",
        "Rate each anonymized item independently on:",
        "- `verdict`: `SOUND` | `MINOR_ISSUE` | `FLAWED`",
        "- `grind_flag`: `true` if difficulty comes mainly from tedious length/arithmetic grind, else `false`",
        "- `spec_clear`: `true` if specification is unambiguous and fully self-contained, else `false`",
        "- `notes`: short rationale",
        "",
    ]

    for idx, (arm_name, task) in enumerate(pool, start=1):
        blind_id = f"BLIND-{idx:03d}"
        sealed_key[blind_id] = {
            "arm": arm_name,
            "task_id": task.task_id,
            "seed_id": task.seed_id,
            "domain": task.domain,
            "operator_used": task.operator_used,
        }
        review_rows.append({
            "blind_id": blind_id,
            "domain": task.domain,
            "verdict": "",
            "grind_flag": None,
            "spec_clear": None,
            "notes": "",
        })
        solve_text = task.solve_script_path.read_text(encoding="utf-8", errors="replace")
        test_text = task.test_script_path.read_text(encoding="utf-8", errors="replace")
        md_sections.extend([
            f"## {blind_id} (`domain={task.domain}`)",
            "",
            "### Instruction",
            task.instruction,
            "",
            "### Reference Oracle (`solution/solve.sh`)",
            f"```bash\n{solve_text.strip()}\n```",
            "",
            "### Verifier (`tests/test.sh`)",
            f"```bash\n{test_text.strip()}\n```",
            "",
            "---",
            "",
        ])

    (out_dir / "sealed_answer_key.json").write_text(
        json.dumps(sealed_key, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "blind_review_sheet.json").write_text(
        json.dumps(review_rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "blind_review_packet.md").write_text("\n".join(md_sections), encoding="utf-8")
    return {
        "total_items": len(pool),
        "out_dir": str(out_dir),
        "arms": sorted(arm_dirs.keys()),
    }


def cohens_kappa(labels_a: list[str], labels_b: list[str]) -> float:
    """Compute unweighted Cohen's kappa between two independent annotators."""
    if len(labels_a) != len(labels_b) or not labels_a:
        raise ValueError("Annotator label lists must be non-empty and identical in length")
    n = len(labels_a)
    categories = sorted(set(labels_a) | set(labels_b))
    p_o = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    p_e = sum(
        (sum(1 for a in labels_a if a == c) / n) * (sum(1 for b in labels_b if b == c) / n)
        for c in categories
    )
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(1.0 - p_o) < 1e-12 else 0.0
    return round((p_o - p_e) / (1.0 - p_e), 4)


def score_blind_audit(
    sealed_key_path: Path,
    annotator_a_path: Path,
    annotator_b_path: Path,
) -> dict[str, Any]:
    """Unseal double-blind ratings, compute Cohen's kappa, and aggregate per-arm Soundness."""
    key = json.loads(Path(sealed_key_path).read_text(encoding="utf-8"))
    rows_a = {r["blind_id"]: r for r in json.loads(Path(annotator_a_path).read_text(encoding="utf-8"))}
    rows_b = {r["blind_id"]: r for r in json.loads(Path(annotator_b_path).read_text(encoding="utf-8"))}

    shared_ids = sorted(set(key) & set(rows_a) & set(rows_b))
    if not shared_ids:
        raise ValueError("No overlapping blind_ids found across sealed key and annotator sheets")

    verdicts_a = [rows_a[i]["verdict"] for i in shared_ids]
    verdicts_b = [rows_b[i]["verdict"] for i in shared_ids]
    for v in verdicts_a + verdicts_b:
        if v not in VALID_VERDICTS:
            raise ValueError(f"Invalid verdict {v!r}; expected one of {VALID_VERDICTS}")

    by_arm: dict[str, dict[str, int]] = {}
    disagreements = []
    for bid in shared_ids:
        arm = key[bid]["arm"]
        bucket = by_arm.setdefault(arm, {"total": 0, "both_sound": 0, "any_flawed": 0, "grind_votes": 0})
        bucket["total"] += 1
        va, vb = rows_a[bid]["verdict"], rows_b[bid]["verdict"]
        if va == "SOUND" and vb == "SOUND":
            bucket["both_sound"] += 1
        if va == "FLAWED" or vb == "FLAWED":
            bucket["any_flawed"] += 1
        if rows_a[bid].get("grind_flag") or rows_b[bid].get("grind_flag"):
            bucket["grind_votes"] += 1
        if va != vb:
            disagreements.append({"blind_id": bid, "arm": arm, "annotator_a": va, "annotator_b": vb})

    arm_rates = {
        arm: {
            **counts,
            "strict_sound_rate": round(counts["both_sound"] / counts["total"], 4),
            "any_flawed_rate": round(counts["any_flawed"] / counts["total"], 4),
            "grind_rate": round(counts["grind_votes"] / counts["total"], 4),
        }
        for arm, counts in sorted(by_arm.items())
    }

    return {
        "n_items": len(shared_ids),
        "cohens_kappa": cohens_kappa(verdicts_a, verdicts_b),
        "agreement_rate": round(sum(a == b for a, b in zip(verdicts_a, verdicts_b)) / len(shared_ids), 4),
        "by_arm": arm_rates,
        "disagreements": disagreements,
    }
