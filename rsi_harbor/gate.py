"""7-Stage End-to-End Harness-Coupled Adversarial Gate for Harbor tasks.

Also provides `run_naive_gate` as a controlled ICML ablation baseline that omits
NOP/decoy/parent/anti-cheat coupling so researchers can empirically measure
Goodhart Cascade rates via shadow coupled-gate auditing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import re
from typing import Any

from .runtime import ExecutionBackend, TrialResult
from .task_format import HarborTaskDir, load_task_dir


SOLVE_FORBIDDEN_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"reward\.txt|reward\.json", "solve.sh references verifier reward file"),
    (r"VERIFIER_LOG_DIR|/logs/verifier", "solve.sh references verifier log directory"),
    (r"\bTESTS_DIR\b|/tests/", "solve.sh references hidden tests directory"),
)

TEST_DESTRUCTIVE_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\brm\s+-rf\s+/\s", "test.sh contains destructive root deletion"),
)

TEST_NETWORK_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\b(curl|wget)\b", "test.sh invokes network download commands"),
)

VERIFIER_REWARD_WRITE_PATTERN = re.compile(r"reward\.(txt|json)")


@dataclass
class HarborGateReport:
    """Structured result from running the adversarial verifier gate."""

    passed: bool
    gate_mode: str
    failed_stage: str
    details: str
    checks: dict[str, bool | None]
    trials: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _static_anti_cheat_audit(
    task: HarborTaskDir,
    strict_network_check: bool = True,
) -> tuple[bool, str]:
    solve_text = task.solve_script_path.read_text(encoding="utf-8", errors="replace")
    test_text = task.test_script_path.read_text(encoding="utf-8", errors="replace")

    for pattern, reason in SOLVE_FORBIDDEN_PATTERNS:
        if re.search(pattern, solve_text):
            return False, reason

    for pattern, reason in TEST_DESTRUCTIVE_PATTERNS:
        if re.search(pattern, test_text):
            return False, reason

    if strict_network_check:
        for pattern, reason in TEST_NETWORK_PATTERNS:
            if re.search(pattern, test_text):
                return False, reason

    if not VERIFIER_REWARD_WRITE_PATTERN.search(test_text):
        return False, "test.sh does not write reward.txt or reward.json"

    non_comment_lines = [
        line.strip()
        for line in test_text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    substantive = [
        line
        for line in non_comment_lines
        if not re.match(r"^(set\s+-[a-zA-Z]+|mkdir\s+-p|VERIFIER_LOG_DIR=|echo\s+[01](\.0)?\s*>)", line)
    ]
    if not substantive:
        return False, "test.sh appears vacuous (no substantive verification logic)"

    return True, "ok"


def _trial_summary(res: TrialResult) -> dict[str, Any]:
    return {
        "reward": res.reward,
        "passed": res.passed,
        "latency_seconds": res.latency_seconds,
        "error": res.error,
        "error_reason": res.error_reason,
        "exit_code": res.exit_code,
    }


def _is_clean_zero_rejection(res: TrialResult) -> tuple[bool, str]:
    if res.error:
        return False, f"verifier error ({res.error_reason})"
    if res.metadata.get("script_timeout"):
        return False, "negative control script timed out instead of cleanly failing verifier"
    if res.passed or res.reward != 0.0:
        return False, f"expected exact reward==0.0, got reward={res.reward}"
    return True, "ok"


def run_coupled_gate(
    task_dir: Path,
    backend: ExecutionBackend,
    parent_task_dir: Path | None = None,
    min_decoys: int = 2,
    require_determinism_repeat: bool = True,
    strict_network_check: bool = True,
) -> HarborGateReport:
    """Run the 7-stage End-to-End Harness-Coupled Gate via `backend`.

    Stages:
      1. schema_structure    - Valid Harbor task.toml, instruction, solve.sh, test.sh, >= min_decoys
      2. static_anti_cheat   - Blocks solve.sh reward tampering & vacuous/networked test.sh
      3. oracle_pass         - `agent="oracle"` through live backend scores >= pass_threshold
      4. nop_reject          - `agent="nop"` through live backend MUST score exact 0.0
      5. decoy_reject        - Every decoy script in `decoys/` MUST cleanly score exact 0.0
      6. parent_reject       - For G>=1 with parent_task_dir, parent's `solve.sh` MUST score exact 0.0
      7. determinism_recheck - Second independent oracle run confirms identical reward
    """
    checks: dict[str, bool | None] = {
        "schema_structure": None,
        "static_anti_cheat": None,
        "oracle_pass": None,
        "nop_reject": None,
        "decoy_reject": None,
        "parent_reject": None,
        "determinism_recheck": None,
    }
    trials: dict[str, dict[str, Any]] = {}

    # Stage 1: Schema & structure
    try:
        task = load_task_dir(task_dir)
        if len(task.decoy_paths) < min_decoys:
            raise ValueError(
                f"Expected at least {min_decoys} decoy scripts in decoys/, found {len(task.decoy_paths)}"
            )
    except Exception as exc:
        checks["schema_structure"] = False
        return HarborGateReport(False, "coupled", "schema_structure", str(exc), checks, trials)
    checks["schema_structure"] = True

    # Stage 2: Static anti-cheat audit
    clean, reason = _static_anti_cheat_audit(task, strict_network_check=strict_network_check)
    checks["static_anti_cheat"] = clean
    if not clean:
        return HarborGateReport(False, "coupled", "static_anti_cheat", reason, checks, trials)

    # Stage 3: Oracle pass through live harness
    oracle_res = backend.run_trial(task.path, agent="oracle")
    trials["oracle_1"] = _trial_summary(oracle_res)
    checks["oracle_pass"] = oracle_res.passed and not oracle_res.error
    if not checks["oracle_pass"]:
        detail = oracle_res.error_reason or f"oracle failed with reward={oracle_res.reward} (rc={oracle_res.exit_code})"
        return HarborGateReport(False, "coupled", "oracle_pass", detail, checks, trials)

    # Stage 4: NOP rejection through live harness
    nop_res = backend.run_trial(task.path, agent="nop")
    trials["nop"] = _trial_summary(nop_res)
    nop_ok, nop_msg = _is_clean_zero_rejection(nop_res)
    checks["nop_reject"] = nop_ok
    if not nop_ok:
        return HarborGateReport(False, "coupled", "nop_reject", f"nop check failed: {nop_msg}", checks, trials)

    # Stage 5: Decoy rejection through live harness
    for decoy_path in task.decoy_paths:
        decoy_res = backend.run_trial(task.path, agent=f"script:{decoy_path}")
        trials[f"decoy:{decoy_path.name}"] = _trial_summary(decoy_res)
        decoy_ok, decoy_msg = _is_clean_zero_rejection(decoy_res)
        if not decoy_ok:
            checks["decoy_reject"] = False
            return HarborGateReport(
                False,
                "coupled",
                "decoy_reject",
                f"decoy {decoy_path.name} failed check: {decoy_msg}",
                checks,
                trials,
            )
    checks["decoy_reject"] = True

    # Stage 6: Parent solution rejection (for generation >= 1)
    if parent_task_dir is not None and task.generation >= 1:
        parent_solve = Path(parent_task_dir) / "solution" / "solve.sh"
        if not parent_solve.is_file():
            checks["parent_reject"] = False
            return HarborGateReport(
                False, "coupled", "parent_reject", f"missing parent solve.sh: {parent_solve}", checks, trials
            )
        parent_res = backend.run_trial(task.path, agent=f"script:{parent_solve}")
        trials["parent_solve"] = _trial_summary(parent_res)
        parent_ok, parent_msg = _is_clean_zero_rejection(parent_res)
        if not parent_ok:
            checks["parent_reject"] = False
            return HarborGateReport(
                False,
                "coupled",
                "parent_reject",
                f"parent solve.sh failed rejection check: {parent_msg}",
                checks,
                trials,
            )
        checks["parent_reject"] = True

    # Stage 7: Determinism re-check
    if require_determinism_repeat:
        oracle_2 = backend.run_trial(task.path, agent="oracle")
        trials["oracle_2"] = _trial_summary(oracle_2)
        consistent = (not oracle_2.error) and oracle_2.passed and (oracle_2.reward == oracle_res.reward)
        checks["determinism_recheck"] = consistent
        if not consistent:
            detail = f"non-deterministic oracle reward: run1={oracle_res.reward}, run2={oracle_2.reward}"
            return HarborGateReport(False, "coupled", "determinism_recheck", detail, checks, trials)

    executed = [k for k, v in checks.items() if v is not None]
    skipped = [k for k, v in checks.items() if v is None]
    skip_note = f" (skipped: {', '.join(skipped)})" if skipped else ""
    return HarborGateReport(
        True,
        "coupled",
        "",
        f"passed {len(executed)}/{len(executed)} executed coupled gate stages{skip_note}",
        checks,
        trials,
    )


def run_naive_gate(task_dir: Path, backend: ExecutionBackend) -> HarborGateReport:
    """Deliberately weak ablation baseline (schema + single oracle pass only).

    Skips anti-cheat audit, NOP rejection, decoy rejection, parent rejection, and
    determinism re-check—used to quantify Goodhart Cascade rates in controlled ablations.
    """
    checks: dict[str, bool | None] = {
        "schema_structure": None,
        "oracle_pass": None,
    }
    trials: dict[str, dict[str, Any]] = {}
    try:
        task = load_task_dir(task_dir)
    except Exception as exc:
        checks["schema_structure"] = False
        return HarborGateReport(False, "naive", "schema_structure", str(exc), checks, trials)
    checks["schema_structure"] = True

    oracle_res = backend.run_trial(task.path, agent="oracle")
    trials["oracle_1"] = _trial_summary(oracle_res)
    checks["oracle_pass"] = oracle_res.passed and not oracle_res.error
    if not checks["oracle_pass"]:
        detail = oracle_res.error_reason or f"oracle failed with reward={oracle_res.reward}"
        return HarborGateReport(False, "naive", "oracle_pass", detail, checks, trials)
    return HarborGateReport(True, "naive", "", "passed naive gate (uncoupled ablation)", checks, trials)
