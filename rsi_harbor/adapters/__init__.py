"""Domain adapter registry for Harbor-native RSI-Bench."""

from __future__ import annotations

from .base import BaseBenchmarkAdapter
from .bird_sql import BirdSQLAdapter
from .harbor_import import ExternalHarborAdapter
from .ops_terminal import OpsTerminalAdapter
from .tool_policy import ToolPolicyAdapter

ADAPTER_REGISTRY: dict[str, BaseBenchmarkAdapter] = {
    "bird_sql": BirdSQLAdapter(),
    "tool_policy": ToolPolicyAdapter(),
    "ops_terminal": OpsTerminalAdapter(),
}


def get_adapter(domain: str) -> BaseBenchmarkAdapter:
    if domain in ADAPTER_REGISTRY:
        return ADAPTER_REGISTRY[domain]
    return ExternalHarborAdapter(domain_name=domain)


__all__ = [
    "ADAPTER_REGISTRY",
    "BaseBenchmarkAdapter",
    "BirdSQLAdapter",
    "ToolPolicyAdapter",
    "OpsTerminalAdapter",
    "ExternalHarborAdapter",
    "get_adapter",
]
