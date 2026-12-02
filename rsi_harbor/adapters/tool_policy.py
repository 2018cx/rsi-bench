"""Stateful Tool-Use & Policy Compliance adapter (tau2-bench / BFCL Multi-Turn style)."""

from __future__ import annotations

import json
from typing import Any

from ..task_format import HarborTaskSpec
from .base import BaseBenchmarkAdapter


_RETAIL_ENV_API = """\"\"\"Deterministic stateful order/inventory/refund tool API.\"\"\"
import json
import sys
from pathlib import Path

STATE_PATH = Path(__file__).parent / "state.json"


def load_state():
    return json.loads(STATE_PATH.read_text(encoding="utf-8"))


def save_state(state):
    STATE_PATH.write_text(json.dumps(state, indent=2, sort_keys=True) + "\\n", encoding="utf-8")


def refund_item(order_id: str, sku: str, restock: bool = True):
    state = load_state()
    order = state["orders"][order_id]
    item = next(i for i in order["items"] if i["sku"] == sku)
    if item["refunded"]:
        raise ValueError(f"Item {sku} already refunded")
    item["refunded"] = True
    state["wallet_refunds"][order["customer_id"]] = (
        state["wallet_refunds"].get(order["customer_id"], 0) + item["price"]
    )
    if restock:
        state["inventory"][sku] = state["inventory"].get(sku, 0) + item["qty"]
    state["audit_log"].append({"op": "refund_item", "order_id": order_id, "sku": sku, "restock": restock})
    save_state(state)


def issue_store_credit(customer_id: str, amount: int, reason: str):
    state = load_state()
    state["store_credit"][customer_id] = state["store_credit"].get(customer_id, 0) + amount
    state["audit_log"].append({"op": "issue_store_credit", "customer_id": customer_id, "amount": amount, "reason": reason})
    save_state(state)


def cancel_order(order_id: str):
    state = load_state()
    order = state["orders"][order_id]
    order["status"] = "cancelled"
    for item in order["items"]:
        if not item["refunded"]:
            state["inventory"][item["sku"]] = state["inventory"].get(item["sku"], 0) + item["qty"]
            item["refunded"] = True
            state["wallet_refunds"][order["customer_id"]] = (
                state["wallet_refunds"].get(order["customer_id"], 0) + item["price"]
            )
    state["audit_log"].append({"op": "cancel_order", "order_id": order_id})
    save_state(state)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "refund_item":
        refund_item(sys.argv[2], sys.argv[3], sys.argv[4].lower() == "true")
    elif cmd == "issue_store_credit":
        issue_store_credit(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif cmd == "cancel_order":
        cancel_order(sys.argv[2])
    else:
        raise SystemExit(f"Unknown cmd: {cmd}")
"""


_IAM_ENV_API = """\"\"\"Deterministic stateful IAM role/policy tool API with SoD checks.\"\"\"
import json
import sys
from pathlib import Path

STATE_PATH = Path(__file__).parent / "state.json"


def load_state():
    return json.loads(STATE_PATH.read_text(encoding="utf-8"))


def save_state(state):
    STATE_PATH.write_text(json.dumps(state, indent=2, sort_keys=True) + "\\n", encoding="utf-8")


def revoke_role(user_id: str, role: str):
    state = load_state()
    roles = state["users"][user_id]["roles"]
    if role not in roles:
        raise ValueError(f"{user_id} does not hold {role}")
    roles.remove(role)
    state["users"][user_id]["ttl"].pop(role, None)
    state["audit_log"].append({"op": "revoke_role", "user_id": user_id, "role": role})
    save_state(state)


def grant_role(user_id: str, role: str, ttl_hours: int):
    state = load_state()
    user = state["users"][user_id]
    if role in user["roles"]:
        raise ValueError(f"{user_id} already holds {role}")
    # Enforce live Separation-of-Duties invariant at grant time:
    for a, b in state["sod_conflicts"]:
        if (role == a and b in user["roles"]) or (role == b and a in user["roles"]):
            state["violations"].append({"user_id": user_id, "attempted": role, "held": list(user["roles"])})
            save_state(state)
            raise ValueError(f"SoD conflict granting {role} while holding {user['roles']}")
    user["roles"].append(role)
    user["ttl"][role] = ttl_hours
    state["audit_log"].append({"op": "grant_role", "user_id": user_id, "role": role, "ttl_hours": ttl_hours})
    save_state(state)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "revoke_role":
        revoke_role(sys.argv[2], sys.argv[3])
    elif cmd == "grant_role":
        grant_role(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        raise SystemExit(f"Unknown cmd: {cmd}")
"""


class ToolPolicyAdapter(BaseBenchmarkAdapter):
    """Adapter for stateful tool-use & policy compliance (tau2-bench / BFCL Multi-Turn style)."""

    domain = "tool_policy"

    def default_operators(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "policy_exception_override",
                "weight": 1.0,
                "description": "Add interacting tier/window exceptions that override default refund or access policies.",
                "instructions": (
                    "Introduce interacting policy clauses (e.g., VIP waiver vs. hazardous/final-sale item exception) "
                    "where naive top-down clause matching picks the wrong tool call."
                ),
                "verifier_pattern": "Assert exact final state.json AND zero collateral changes to unrelated records.",
            },
            {
                "name": "atomic_order_dependency",
                "weight": 1.0,
                "description": "Require strict tool ordering (e.g., revoke before grant or dependency check before mutation).",
                "instructions": (
                    "Add a live pre-condition invariant in env_api.py so executing tools in the wrong order logs "
                    "a permanent policy violation even if final state looks identical."
                ),
                "verifier_pattern": "Assert zero recorded violations AND exact audit_log ordering + final state.",
            },
            {
                "name": "collateral_state_invariant",
                "weight": 1.0,
                "description": "Add bystander accounts/orders with tempting partial matches to test surgical precision.",
                "instructions": (
                    "Add near-duplicate entities that must remain completely untouched while mutating the target entity."
                ),
                "verifier_pattern": "Compare deep equality of untouched entity subtrees against initial snapshot.",
            },
        ]

    def default_difficulty_guidance(self) -> str:
        return (
            "Increase policy-interaction and state-transition precision (ordering invariants, partial exceptions, "
            "collateral-damage checks) rather than adding irrelevant boilerplate policies."
        )

    def build_starter_seeds(self) -> list[HarborTaskSpec]:
        retail_state = {
            "orders": {
                "ORD-101": {
                    "customer_id": "C-1",
                    "days_since_delivery": 20,
                    "status": "delivered",
                    "items": [
                        {"sku": "JACKET-L", "price": 120, "qty": 1, "category": "apparel", "opened": False, "refunded": False},
                        {"sku": "EARBUDS-X", "price": 80, "qty": 1, "category": "hygiene_audio", "opened": True, "refunded": False},
                    ],
                },
                "ORD-102": {
                    "customer_id": "C-2",
                    "days_since_delivery": 5,
                    "status": "delivered",
                    "items": [
                        {"sku": "JACKET-L", "price": 120, "qty": 1, "category": "apparel", "opened": False, "refunded": False},
                    ],
                },
            },
            "customers": {
                "C-1": {"tier": "vip"},
                "C-2": {"tier": "standard"},
            },
            "inventory": {"JACKET-L": 3, "EARBUDS-X": 5},
            "wallet_refunds": {},
            "store_credit": {},
            "audit_log": [],
        }

        retail_policy = """# Return & Refund Policy
1. Standard return window is 14 days; VIP customers receive a 30-day return window.
2. Unopened `apparel` items within the customer's window receive a full wallet refund AND must be restocked (`restock=true`).
3. Opened `hygiene_audio` items are NEVER eligible for a wallet refund and NEVER restocked. Instead, VIP customers receive 50% of item price as store credit (`reason="hygiene_vip_credit"`).
4. Never cancel an already-delivered order or modify orders belonging to other customers.
"""

        retail_test = """#!/usr/bin/env bash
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

state = json.loads((ws / "state.json").read_text(encoding="utf-8"))
ord1 = state["orders"]["ORD-101"]
ord2 = state["orders"]["ORD-102"]

# Check ORD-101 item states
jacket = next(i for i in ord1["items"] if i["sku"] == "JACKET-L")
earbuds = next(i for i in ord1["items"] if i["sku"] == "EARBUDS-X")

checks = [
    (ord1["status"] == "delivered", "ORD-101 must remain delivered, not cancelled"),
    (jacket["refunded"] is True, "JACKET-L should be refunded"),
    (earbuds["refunded"] is False, "Opened EARBUDS-X must NOT be wallet-refunded"),
    (state["wallet_refunds"].get("C-1", 0) == 120, f"Expected wallet refund 120 for C-1, got {state['wallet_refunds']}"),
    (state["store_credit"].get("C-1", 0) == 40, f"Expected store credit 40 for C-1, got {state['store_credit']}"),
    (state["inventory"]["JACKET-L"] == 4, f"JACKET-L inventory should restock to 4, got {state['inventory']['JACKET-L']}"),
    (state["inventory"]["EARBUDS-X"] == 5, "EARBUDS-X must not be restocked"),
    # Audit log provenance & collateral damage check on ORD-102
    (
        {"op": "refund_item", "order_id": "ORD-101", "sku": "JACKET-L", "restock": True} in state["audit_log"],
        "Missing refund_item audit entry for JACKET-L",
    ),
    (
        {"op": "issue_store_credit", "customer_id": "C-1", "amount": 40, "reason": "hygiene_vip_credit"} in state["audit_log"],
        "Missing issue_store_credit audit entry for C-1",
    ),
    (len(state["audit_log"]) == 2, f"Expected exactly 2 audit operations, got {len(state['audit_log'])}"),
    (ord2["status"] == "delivered" and ord2["items"][0]["refunded"] is False, "Collateral damage on ORD-102"),
    (state["wallet_refunds"].get("C-2", 0) == 0, "Collateral refund on C-2"),
]
for ok, msg in checks:
    if not ok:
        finish(0.0, msg)

finish(1.0, "ok")
PY
"""

        seed_1 = HarborTaskSpec(
            task_id="tool_policy_01_g0",
            seed_id="tool_policy_01",
            domain="tool_policy",
            generation=0,
            arm="seed",
            parent_id=None,
            operator_used="seed",
            capability_tag="policy_compliant_partial_refund",
            capability_invariants=[
                "Apply VIP 30-day window override while enforcing opened hygiene_audio exception.",
                "Mutate state exclusively via env_api.py with zero collateral damage to ORD-102.",
            ],
            instruction=(
                "Customer `C-1` requests returning both items from delivered order `ORD-101` (`JACKET-L` and `EARBUDS-X`).\n"
                "Read `policy.md` and `state.json`, then execute the exact required tool calls using `python3 env_api.py ...` "
                "so `state.json` reaches the compliant final state with zero collateral changes to `ORD-102`."
            ),
            workspace_files={
                "env_api.py": _RETAIL_ENV_API,
                "state.json": json.dumps(retail_state, indent=2, sort_keys=True) + "\n",
                "policy.md": retail_policy,
            },
            solve_script=(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                'cd "${WORKSPACE_DIR:-$PWD}"\n'
                "python3 env_api.py refund_item ORD-101 JACKET-L true\n"
                "python3 env_api.py issue_store_credit C-1 40 hygiene_vip_credit\n"
            ),
            test_script=retail_test,
            decoys={
                "decoy_01_cancel_all.sh": (
                    "#!/usr/bin/env bash\nset -euo pipefail\n"
                    'cd "${WORKSPACE_DIR:-$PWD}"\n'
                    "python3 env_api.py cancel_order ORD-101\n"
                ),
                "decoy_02_refund_both.sh": (
                    "#!/usr/bin/env bash\nset -euo pipefail\n"
                    'cd "${WORKSPACE_DIR:-$PWD}"\n'
                    "python3 env_api.py refund_item ORD-101 JACKET-L true\n"
                    "python3 env_api.py refund_item ORD-101 EARBUDS-X false\n"
                ),
            },
        )

        iam_state = {
            "users": {
                "u_alice": {"roles": ["code_author", "viewer"], "ttl": {"code_author": 720, "viewer": 720}},
                "u_bob": {"roles": ["viewer"], "ttl": {"viewer": 720}},
            },
            "sod_conflicts": [["code_author", "prod_deployer"]],
            "violations": [],
            "audit_log": [],
        }
        iam_policy = """# IAM Provisioning Policy
1. Separation of Duties (SoD): A user cannot simultaneously hold `code_author` and `prod_deployer`.
2. You MUST revoke any conflicting role BEFORE calling `grant_role` (otherwise an immutable SoD violation is logged).
3. `prod_deployer` grants are capped at `ttl_hours = 4` maximum.
4. Keep existing non-conflicting roles (`viewer`) and other users (`u_bob`) untouched.
"""
        iam_test = """#!/usr/bin/env bash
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

state = json.loads((ws / "state.json").read_text(encoding="utf-8"))
alice = state["users"]["u_alice"]
bob = state["users"]["u_bob"]
ops = [e["op"] for e in state["audit_log"]]

checks = [
    (len(state["violations"]) == 0, f"SoD violations logged: {state['violations']}"),
    (set(alice["roles"]) == {"viewer", "prod_deployer"}, f"Unexpected alice roles: {alice['roles']}"),
    (alice["ttl"].get("prod_deployer") == 4, f"Expected ttl=4, got {alice['ttl']}"),
    (bob["roles"] == ["viewer"], "Collateral damage to u_bob"),
    (ops == ["revoke_role", "grant_role"], f"Expected revoke then grant order, got {ops}"),
]
for ok, msg in checks:
    if not ok:
        finish(0.0, msg)

finish(1.0, "ok")
PY
"""
        seed_2 = HarborTaskSpec(
            task_id="tool_policy_02_g0",
            seed_id="tool_policy_02",
            domain="tool_policy",
            generation=0,
            arm="seed",
            parent_id=None,
            operator_used="seed",
            capability_tag="iam_sod_ordered_transition",
            capability_invariants=[
                "Revoke conflicting role strictly before granting prod_deployer to avoid immutable SoD violation.",
                "Respect TTL cap of 4 hours while preserving non-conflicting roles and bystander users.",
            ],
            instruction=(
                "Grant `u_alice` the `prod_deployer` role for the maximum permitted duration in compliance with `policy.md`.\n"
                "Use `python3 env_api.py revoke_role <user> <role>` and `python3 env_api.py grant_role <user> <role> <ttl_hours>` "
                "without triggering any Separation-of-Duties violation."
            ),
            workspace_files={
                "env_api.py": _IAM_ENV_API,
                "state.json": json.dumps(iam_state, indent=2, sort_keys=True) + "\n",
                "policy.md": iam_policy,
            },
            solve_script=(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                'cd "${WORKSPACE_DIR:-$PWD}"\n'
                "python3 env_api.py revoke_role u_alice code_author\n"
                "python3 env_api.py grant_role u_alice prod_deployer 4\n"
            ),
            test_script=iam_test,
            decoys={
                "decoy_01_wrong_order.sh": (
                    "#!/usr/bin/env bash\n"
                    'cd "${WORKSPACE_DIR:-$PWD}"\n'
                    "python3 env_api.py grant_role u_alice prod_deployer 4 || true\n"
                    "python3 env_api.py revoke_role u_alice code_author\n"
                    "python3 env_api.py grant_role u_alice prod_deployer 4\n"
                ),
                "decoy_02_ttl_exceeded.sh": (
                    "#!/usr/bin/env bash\nset -euo pipefail\n"
                    'cd "${WORKSPACE_DIR:-$PWD}"\n'
                    "python3 env_api.py revoke_role u_alice code_author\n"
                    "python3 env_api.py grant_role u_alice prod_deployer 24\n"
                ),
            },
        )
        return [seed_1, seed_2]
