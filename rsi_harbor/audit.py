"""Double-blind human expert audit pack exporter and Cohen's kappa scorer."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any

from .task_format import discover_tasks


VALID_VERDICTS = ("SOUND", "MINOR_ISSUE", "FLAWED")


def _scan_for_arm_leaks(text: str, arm_names: list[str]) -> list[str]:
    """Scan reviewer-facing text for accidental arm-label leakage."""
    warnings = []
    for arm in arm_names:
        patterns = [
            rf"[:_/\-\s]{re.escape(arm)}[:_/\-\s]",
            rf"_{re.escape(arm)}_g\d+",
        ]
        for pat in patterns:
            if re.search(pat, text, flags=re.IGNORECASE):
                warnings.append(f"Possible arm leak matching {pat!r}")
                break
    return warnings


def export_blind_audit_pack(
    arm_dirs: dict[str, Path],
    out_dir: Path,
    samples_per_arm: int = 20,
    seed: int = 42,
    exclude_fallbacks: bool = True,
    key_out_path: Path | None = None,
) -> dict[str, Any]:
    """Shuffle & anonymize evolved Harbor tasks across arms for double-blind expert review.

    Keeps reviewer-facing artifacts (`blind_review_sheet.json`, `blind_review_packet.md`)
    separate from `sealed_answer_key.json` (written to `key_out_path` or `<out_dir>/private/`),
    excludes fallback tasks by default, includes workspace file previews for soundness checks,
    and runs an automatic leak scan on reviewer-facing outputs.
    """
    rng = random.Random(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pool: list[tuple[str, Any]] = []
    excluded_fallbacks: dict[str, int] = {}
    for arm_name, dir_path in sorted(arm_dirs.items()):
        tasks = discover_tasks(Path(dir_path))
        if exclude_fallbacks:
            kept = [t for t in tasks if not t.fallback]
            excluded_fallbacks[arm_name] = len(tasks) - len(kept)
            tasks = kept
        else:
            excluded_fallbacks[arm_name] = 0
        rng.shuffle(tasks)
        for task in tasks[:samples_per_arm]:
            pool.append((arm_name, task))

    rng.shuffle(pool)

    packet_id = hashlib.sha256(
        f"{seed}:{sorted(arm_dirs.keys())}:{len(pool)}".encode("utf-8")
    ).hexdigest()[:10]
    sealed_key: dict[str, Any] = {"packet_id": packet_id, "items": {}}
    review_rows: list[dict[str, Any]] = []
    md_sections = [
        f"# RSI-Bench Double-Blind Expert Audit Packet (`packet_id={packet_id}`)",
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
        sealed_key["items"][blind_id] = {
            "arm": arm_name,
            "task_id": task.task_id,
            "seed_id": task.seed_id,
            "domain": task.domain,
            "generation": task.generation,
            "operator_used": task.operator_used,
            "fallback": task.fallback,
        }
        review_rows.append({
            "packet_id": packet_id,
            "blind_id": blind_id,
            "domain": task.domain,
            "verdict": "",
            "grind_flag": None,
            "spec_clear": None,
            "notes": "",
        })
        solve_text = task.solve_script_path.read_text(encoding="utf-8", errors="replace")
        test_text = task.test_script_path.read_text(encoding="utf-8", errors="replace")

        ws_sections = []
        if task.workspace_dir.is_dir():
            for fp in sorted(task.workspace_dir.rglob("*")):
                if fp.is_file():
                    rel = fp.relative_to(task.workspace_dir).as_posix()
                    body = fp.read_text(encoding="utf-8", errors="replace")
                    preview = body[:1500] + ("\n...[truncated]" if len(body) > 1500 else "")
                    ws_sections.append(f"#### `workspace/{rel}`\n```\n{preview.strip()}\n```")
        ws_md = "\n\n".join(ws_sections) if ws_sections else "_(empty workspace)_"

        md_sections.extend([
            f"## {blind_id} (`domain={task.domain}`)",
            "",
            "### Instruction",
            task.instruction,
            "",
            "### Workspace Assets",
            ws_md,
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

    key_dest = Path(key_out_path) if key_out_path else (out_dir / "private" / "sealed_answer_key.json")
    key_dest.parent.mkdir(parents=True, exist_ok=True)
    key_dest.write_text(json.dumps(sealed_key, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    sheet_json = json.dumps(review_rows, indent=2, ensure_ascii=False) + "\n"
    packet_md = "\n".join(md_sections)
    (out_dir / "blind_review_sheet.json").write_text(sheet_json, encoding="utf-8")
    (out_dir / "blind_review_packet.md").write_text(packet_md, encoding="utf-8")

    # Scan per-item body (skipping the static `# RSI-Bench ...` packet title header) + JSON sheet
    item_body_md = "\n".join(md_sections[9:])
    arm_list = sorted(arm_dirs.keys())
    leaks = _scan_for_arm_leaks(item_body_md + "\n" + sheet_json, arm_list)

    return {
        "packet_id": packet_id,
        "total_items": len(pool),
        "out_dir": str(out_dir),
        "sealed_key_path": str(key_dest),
        "arms": arm_list,
        "excluded_fallbacks": excluded_fallbacks,
        "leak_warnings": leaks,
    }


def cohens_kappa(labels_a: list[str], labels_b: list[str]) -> float | None:
    """Compute unweighted Cohen's kappa between two independent annotators.

    Returns `None` if chance agreement `p_e == 1.0` (degenerate single-category ratings)
    so degenerate agreement is reported transparently rather than masquerading as 1.0.
    """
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
        return None
    return round((p_o - p_e) / (1.0 - p_e), 4)


def _index_annotator_rows(rows: list[dict[str, Any]], label: str, expected_packet_id: str | None) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        bid = row.get("blind_id")
        if not isinstance(bid, str) or not bid:
            raise ValueError(f"{label} contains row missing blind_id")
        if bid in indexed:
            raise ValueError(f"{label} contains duplicate blind_id: {bid!r}")
        if expected_packet_id and row.get("packet_id") not in (None, expected_packet_id):
            raise ValueError(
                f"{label} packet_id mismatch for {bid}: expected {expected_packet_id!r}, got {row.get('packet_id')!r}"
            )
        if not isinstance(row.get("grind_flag"), bool):
            raise ValueError(f"{label} row {bid}: grind_flag must be a strict bool, got {row.get('grind_flag')!r}")
        if not isinstance(row.get("spec_clear"), bool):
            raise ValueError(f"{label} row {bid}: spec_clear must be a strict bool, got {row.get('spec_clear')!r}")
        if row.get("verdict") not in VALID_VERDICTS:
            raise ValueError(f"{label} row {bid}: invalid verdict {row.get('verdict')!r}")
        indexed[bid] = row
    return indexed


def score_blind_audit(
    sealed_key_path: Path,
    annotator_a_path: Path,
    annotator_b_path: Path,
) -> dict[str, Any]:
    """Unseal double-blind ratings with strict completeness, boolean validation, and Cohen's kappa."""
    raw_key = json.loads(Path(sealed_key_path).read_text(encoding="utf-8"))
    if "items" in raw_key and isinstance(raw_key["items"], dict):
        packet_id = raw_key.get("packet_id")
        key_items = raw_key["items"]
    else:
        packet_id = None
        key_items = raw_key

    rows_a = _index_annotator_rows(
        json.loads(Path(annotator_a_path).read_text(encoding="utf-8")), "annotator_a", packet_id
    )
    rows_b = _index_annotator_rows(
        json.loads(Path(annotator_b_path).read_text(encoding="utf-8")), "annotator_b", packet_id
    )

    expected_ids = set(key_items.keys())
    for label, got in (("annotator_a", set(rows_a)), ("annotator_b", set(rows_b))):
        missing = sorted(expected_ids - got)
        extra = sorted(got - expected_ids)
        if missing or extra:
            raise ValueError(f"{label} coverage mismatch: missing={missing}, extra={extra}")

    shared_ids = sorted(expected_ids)
    verdicts_a = [rows_a[i]["verdict"] for i in shared_ids]
    verdicts_b = [rows_b[i]["verdict"] for i in shared_ids]

    by_arm: dict[str, dict[str, int]] = {}
    disagreements = []
    for bid in shared_ids:
        arm = key_items[bid]["arm"]
        bucket = by_arm.setdefault(
            arm, {"total": 0, "both_sound": 0, "any_flawed": 0, "grind_votes": 0, "both_spec_clear": 0}
        )
        bucket["total"] += 1
        va, vb = rows_a[bid]["verdict"], rows_b[bid]["verdict"]
        if va == "SOUND" and vb == "SOUND":
            bucket["both_sound"] += 1
        if va == "FLAWED" or vb == "FLAWED":
            bucket["any_flawed"] += 1
        if rows_a[bid]["grind_flag"] or rows_b[bid]["grind_flag"]:
            bucket["grind_votes"] += 1
        if rows_a[bid]["spec_clear"] and rows_b[bid]["spec_clear"]:
            bucket["both_spec_clear"] += 1
        if va != vb:
            disagreements.append({"blind_id": bid, "arm": arm, "annotator_a": va, "annotator_b": vb})

    arm_rates = {
        arm: {
            **counts,
            "strict_sound_rate": round(counts["both_sound"] / counts["total"], 4),
            "any_flawed_rate": round(counts["any_flawed"] / counts["total"], 4),
            "grind_rate": round(counts["grind_votes"] / counts["total"], 4),
            "spec_clear_rate": round(counts["both_spec_clear"] / counts["total"], 4),
        }
        for arm, counts in sorted(by_arm.items())
    }

    return {
        "packet_id": packet_id,
        "n_items": len(shared_ids),
        "cohens_kappa": cohens_kappa(verdicts_a, verdicts_b),
        "agreement_rate": round(sum(a == b for a, b in zip(verdicts_a, verdicts_b)) / len(shared_ids), 4),
        "by_arm": arm_rates,
        "disagreements": disagreements,
    }
