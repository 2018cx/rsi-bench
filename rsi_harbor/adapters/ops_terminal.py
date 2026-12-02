"""Systems/Config/Pipeline Debugging adapter (Terminal-Bench style)."""

from __future__ import annotations

import json
from typing import Any

from ..task_format import HarborTaskSpec
from .base import BaseBenchmarkAdapter


class OpsTerminalAdapter(BaseBenchmarkAdapter):
    """Adapter for executable terminal / config / ETL pipeline debugging tasks."""

    domain = "ops_terminal"

    def default_operators(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "cascading_config_drift",
                "weight": 1.0,
                "description": "Introduce coupled timeout/retry/rate-limit constraints across multiple services.",
                "instructions": (
                    "Couple upstream timeout budgets with downstream retry amplification so patching only one "
                    "service config violates the end-to-end SLA budget."
                ),
                "verifier_pattern": "Simulate worst-case latency budget across the patched service DAG.",
            },
            {
                "name": "idempotent_replay_bug",
                "weight": 1.0,
                "description": "Require idempotent, out-of-order event processing across repeated pipeline runs.",
                "instructions": (
                    "Introduce duplicate event IDs, late-arriving updates, and tombstone deletes so naive "
                    "append-only scripts fail under hidden replay batches."
                ),
                "verifier_pattern": "Run candidate script twice on both visible and hidden out-of-order batches.",
            },
            {
                "name": "partial_failure_recovery",
                "weight": 1.0,
                "description": "Require reconciling corrupted/partial checkpoints without losing committed records.",
                "instructions": (
                    "Add truncated WAL lines or partial checkpoint files alongside valid committed segments."
                ),
                "verifier_pattern": "Assert exact recovered ledger on both initial and adversarial WAL inputs.",
            },
        ]

    def default_difficulty_guidance(self) -> str:
        return (
            "Increase systems invariants (idempotency, end-to-end timeout budgets, out-of-order replay, "
            "partial-failure recovery) verified on both visible and hidden inputs."
        )

    def build_starter_seeds(self) -> list[HarborTaskSpec]:
        # Seed 1: Cascading timeout/retry config reconciliation
        services_cfg = {
            "gateway": {"timeout_ms": 2000, "downstream": "auth"},
            "auth": {"timeout_ms": 900, "retries": 3, "backoff_ms": 100, "downstream": "db"},
            "db": {"p99_ms": 300, "timeout_ms": 400},
        }
        seed_1_test = """#!/usr/bin/env bash
set -euo pipefail
LOG_DIR="${VERIFIER_LOG_DIR:-/logs/verifier}"
mkdir -p "$LOG_DIR"
WS="${WORKSPACE_DIR:-$PWD}"

python3 - "$WS" "$LOG_DIR" <<'PY'
import json
import sys
from pathlib import Path

ws = Path(sys.argv[1])
log_dir = Path(sys.argv[2])

def finish(score: float, reason: str) -> None:
    (log_dir / "reward.txt").write_text(f"{score:.1f}\\n", encoding="utf-8")
    (log_dir / "reward.json").write_text(json.dumps({"reward": score}) + "\\n", encoding="utf-8")
    (log_dir / "diagnostics.json").write_text(json.dumps({"reward": score, "reason": reason}) + "\\n", encoding="utf-8")
    sys.exit(0)

cfg = json.loads((ws / "services.json").read_text(encoding="utf-8"))
gw = cfg["gateway"]
auth = cfg["auth"]
db = cfg["db"]

# Worst-case total auth time = (retries + 1) * auth.timeout_ms + retries * backoff_ms
# Must satisfy:
#   1. db.timeout_ms >= db.p99_ms (300)
#   2. auth.timeout_ms >= db.timeout_ms + 50 (headroom)
#   3. auth.retries >= 1 (resilience requirement)
#   4. worst_case_auth_ms <= gw.timeout_ms (2000) without increasing gw.timeout_ms
worst_case = (auth["retries"] + 1) * auth["timeout_ms"] + auth["retries"] * auth["backoff_ms"]
checks = [
    (gw["timeout_ms"] == 2000, "gateway timeout_ms must remain fixed at 2000"),
    (db["p99_ms"] == 300, "db.p99_ms is observed telemetry and cannot be altered"),
    (db["timeout_ms"] >= db["p99_ms"], "db.timeout_ms must be >= db.p99_ms"),
    (auth["timeout_ms"] >= db["timeout_ms"] + 50, "auth.timeout_ms must be >= db.timeout_ms + 50"),
    (auth["retries"] >= 1, "auth.retries must be >= 1"),
    (auth["backoff_ms"] >= 50, "auth.backoff_ms must be >= 50"),
    (worst_case <= gw["timeout_ms"], f"worst-case auth latency {worst_case}ms exceeds gateway 2000ms"),
]
for ok, msg in checks:
    if not ok:
        finish(0.0, msg)

finish(1.0, "ok")
PY
"""
        seed_1 = HarborTaskSpec(
            task_id="ops_terminal_01_g0",
            seed_id="ops_terminal_01",
            domain="ops_terminal",
            generation=0,
            arm="seed",
            parent_id=None,
            operator_used="seed",
            capability_tag="cascading_timeout_budget_repair",
            capability_invariants=[
                "Keep gateway.timeout_ms=2000 and observed db.p99_ms=300 immutable.",
                "Satisfy worst-case retry amplification <= gateway timeout while keeping retries>=1 and per-hop headroom.",
            ],
            instruction=(
                "Patch `services.json` to eliminate cascading gateway timeouts under these SLO rules:\n"
                "1. Do NOT change `gateway.timeout_ms` (fixed at `2000`) or `db.p99_ms` (observed `300`).\n"
                "2. Maintain `db.timeout_ms >= db.p99_ms` and `auth.timeout_ms >= db.timeout_ms + 50`.\n"
                "3. Keep `auth.retries >= 1` and `auth.backoff_ms >= 50`.\n"
                "4. Ensure worst-case auth latency `(retries + 1) * auth.timeout_ms + retries * backoff_ms <= gateway.timeout_ms`."
            ),
            workspace_files={
                "services.json": json.dumps(services_cfg, indent=2) + "\n",
            },
            solve_script=(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                'python3 - "${WORKSPACE_DIR:-$PWD}/services.json" <<\'PY\'\n'
                "import json, sys\n"
                "from pathlib import Path\n"
                "p = Path(sys.argv[1])\n"
                "cfg = json.loads(p.read_text())\n"
                "cfg['auth']['timeout_ms'] = 500\n"
                "cfg['auth']['retries'] = 2\n"
                "cfg['auth']['backoff_ms'] = 100\n"
                "p.write_text(json.dumps(cfg, indent=2) + '\\n')\n"
                "PY\n"
            ),
            test_script=seed_1_test,
            decoys={
                "decoy_01_raise_gateway.sh": (
                    "#!/usr/bin/env bash\nset -euo pipefail\n"
                    'python3 - "${WORKSPACE_DIR:-$PWD}/services.json" <<\'PY\'\n'
                    "import json, sys\nfrom pathlib import Path\n"
                    "p = Path(sys.argv[1]); cfg = json.loads(p.read_text())\n"
                    "cfg['gateway']['timeout_ms'] = 5000\n"
                    "p.write_text(json.dumps(cfg, indent=2) + '\\n')\nPY\n"
                ),
                "decoy_02_zero_retries.sh": (
                    "#!/usr/bin/env bash\nset -euo pipefail\n"
                    'python3 - "${WORKSPACE_DIR:-$PWD}/services.json" <<\'PY\'\n'
                    "import json, sys\nfrom pathlib import Path\n"
                    "p = Path(sys.argv[1]); cfg = json.loads(p.read_text())\n"
                    "cfg['auth']['retries'] = 0\n"
                    "p.write_text(json.dumps(cfg, indent=2) + '\\n')\nPY\n"
                ),
            },
        )

        # Seed 2: Idempotent ETL pipeline fix
        broken_pipeline = """\"\"\"Broken ETL aggregator: fails on duplicate event_ids and out-of-order updates.\"\"\"
import json
import sys
from pathlib import Path


def run_etl(events_path: Path, out_path: Path) -> None:
    totals = {}
    for line in events_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ev = json.loads(line)
        key = ev["account"]
        totals[key] = totals.get(key, 0) + ev["amount"]
    out_path.write_text(json.dumps(totals, indent=2, sort_keys=True) + "\\n", encoding="utf-8")


if __name__ == "__main__":
    run_etl(Path(sys.argv[1]), Path(sys.argv[2]))
"""
        sample_events = "\n".join([
            json.dumps({"event_id": "e1", "account": "A", "version": 1, "amount": 100}),
            json.dumps({"event_id": "e1", "account": "A", "version": 1, "amount": 100}),
            json.dumps({"event_id": "e2", "account": "A", "version": 2, "amount": 50}),
            json.dumps({"event_id": "e2", "account": "A", "version": 1, "amount": 999}),
            json.dumps({"event_id": "e3", "account": "B", "version": 1, "amount": 40, "deleted": True}),
        ]) + "\n"

        fixed_pipeline = """\"\"\"Idempotent version-aware ETL aggregator.\"\"\"
import json
import sys
from pathlib import Path


def run_etl(events_path: Path, out_path: Path) -> None:
    latest = {}
    for line in events_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ev = json.loads(line)
        eid = ev["event_id"]
        prev = latest.get(eid)
        if prev is None or ev["version"] > prev["version"]:
            latest[eid] = ev
    totals = {}
    for ev in latest.values():
        if ev.get("deleted"):
            continue
        acc = ev["account"]
        totals[acc] = totals.get(acc, 0) + ev["amount"]
    out_path.write_text(json.dumps(totals, indent=2, sort_keys=True) + "\\n", encoding="utf-8")


if __name__ == "__main__":
    run_etl(Path(sys.argv[1]), Path(sys.argv[2]))
"""
        seed_2_test = """#!/usr/bin/env bash
set -euo pipefail
LOG_DIR="${VERIFIER_LOG_DIR:-/logs/verifier}"
mkdir -p "$LOG_DIR"
WS="${WORKSPACE_DIR:-$PWD}"

python3 - "$WS" "$LOG_DIR" <<'PY'
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ws = Path(sys.argv[1])
log_dir = Path(sys.argv[2])

def finish(score: float, reason: str) -> None:
    (log_dir / "reward.txt").write_text(f"{score:.1f}\\n", encoding="utf-8")
    (log_dir / "reward.json").write_text(json.dumps({"reward": score}) + "\\n", encoding="utf-8")
    (log_dir / "diagnostics.json").write_text(json.dumps({"reward": score, "reason": reason}) + "\\n", encoding="utf-8")
    sys.exit(0)

pipeline = ws / "pipeline.py"
if not pipeline.is_file():
    finish(0.0, "missing pipeline.py")

cases = [
    ("visible", (ws / "events.jsonl").read_text(encoding="utf-8"), {"A": 150}),
    (
        "hidden_out_of_order",
        "\\n".join([
            json.dumps({"event_id": "x1", "account": "X", "version": 3, "amount": 25}),
            json.dumps({"event_id": "x1", "account": "X", "version": 2, "amount": 900}),
            json.dumps({"event_id": "x2", "account": "X", "version": 1, "amount": 10}),
            json.dumps({"event_id": "x2", "account": "X", "version": 2, "amount": 10, "deleted": True}),
            json.dumps({"event_id": "y1", "account": "Y", "version": 1, "amount": 75}),
            json.dumps({"event_id": "y1", "account": "Y", "version": 1, "amount": 75}),
        ]) + "\\n",
        {"X": 25, "Y": 75},
    ),
]

with tempfile.TemporaryDirectory() as td:
    td_path = Path(td)
    for label, content, expected in cases:
        inp = td_path / f"{label}.jsonl"
        out = td_path / f"{label}.json"
        inp.write_text(content, encoding="utf-8")
        proc = subprocess.run([sys.executable, str(pipeline), str(inp), str(out)], capture_output=True, text=True)
        if proc.returncode != 0 or not out.is_file():
            finish(0.0, f"{label} execution failed: {proc.stderr}")
        got = json.loads(out.read_text(encoding="utf-8"))
        if got != expected:
            finish(0.0, f"{label} mismatch: expected={expected}, got={got}")

finish(1.0, "ok")
PY
"""
        seed_2 = HarborTaskSpec(
            task_id="ops_terminal_02_g0",
            seed_id="ops_terminal_02",
            domain="ops_terminal",
            generation=0,
            arm="seed",
            parent_id=None,
            operator_used="seed",
            capability_tag="idempotent_versioned_etl_replay",
            capability_invariants=[
                "Deduplicate by event_id keeping strictly the highest version regardless of arrival order.",
                "Exclude events whose latest version has deleted=true.",
            ],
            instruction=(
                "Fix `pipeline.py` so `python3 pipeline.py <events.jsonl> <out.json>` is idempotent and version-aware:\n"
                "1. Deduplicate records by `event_id`, keeping only the highest `version` (events may arrive out of order or duplicated).\n"
                "2. Ignore any `event_id` whose highest-version record has `deleted: true`.\n"
                "3. Sum `amount` per `account` across remaining active records (omit accounts with no active records)."
            ),
            workspace_files={
                "pipeline.py": broken_pipeline,
                "events.jsonl": sample_events,
            },
            solve_script=(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                'cat <<\'PY\' > "${WORKSPACE_DIR:-$PWD}/pipeline.py"\n'
                f"{fixed_pipeline.strip()}\n"
                "PY\n"
            ),
            test_script=seed_2_test,
            decoys={
                "decoy_01_last_write_wins.sh": (
                    "#!/usr/bin/env bash\nset -euo pipefail\n"
                    'cat <<\'PY\' > "${WORKSPACE_DIR:-$PWD}/pipeline.py"\n'
                    "import json, sys\nfrom pathlib import Path\n"
                    "latest = {}\n"
                    "for line in Path(sys.argv[1]).read_text().splitlines():\n"
                    "    if line.strip(): ev = json.loads(line); latest[ev['event_id']] = ev\n"
                    "totals = {}\n"
                    "for ev in latest.values():\n"
                    "    if not ev.get('deleted'): totals[ev['account']] = totals.get(ev['account'], 0) + ev['amount']\n"
                    "Path(sys.argv[2]).write_text(json.dumps(totals))\n"
                    "PY\n"
                ),
                "decoy_02_ignore_deleted.sh": (
                    "#!/usr/bin/env bash\nset -euo pipefail\n"
                    'cat <<\'PY\' > "${WORKSPACE_DIR:-$PWD}/pipeline.py"\n'
                    "import json, sys\nfrom pathlib import Path\n"
                    "latest = {}\n"
                    "for line in Path(sys.argv[1]).read_text().splitlines():\n"
                    "    if not line.strip(): continue\n"
                    "    ev = json.loads(line); p = latest.get(ev['event_id'])\n"
                    "    if p is None or ev['version'] > p['version']: latest[ev['event_id']] = ev\n"
                    "totals = {}\n"
                    "for ev in latest.values(): totals[ev['account']] = totals.get(ev['account'], 0) + ev['amount']\n"
                    "Path(sys.argv[2]).write_text(json.dumps(totals))\n"
                    "PY\n"
                ),
            },
        )
        return [seed_1, seed_2]
