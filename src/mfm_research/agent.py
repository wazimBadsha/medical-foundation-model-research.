from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any


@dataclass(frozen=True)
class MockTool:
    name: str
    required_permission: str
    handler: Callable[[dict[str, Any]], dict[str, Any]]


class MockToolRegistry:
    """Deterministic in-memory tool registry; deliberately has no network or shell tools."""

    def __init__(self) -> None:
        self._tools: dict[str, MockTool] = {}
        self.audit_events: list[dict[str, Any]] = []

    def register(self, tool: MockTool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def execute(
        self,
        name: str,
        arguments: dict[str, Any],
        granted_permissions: set[str] | None = None,
    ) -> dict[str, Any]:
        timestamp = datetime.now(timezone.utc).isoformat()
        tool = self._tools.get(name)
        if tool is None:
            self._record(timestamp, name, "denied", "unknown_tool")
            raise PermissionError(f"Tool is not registered: {name}")
        permissions = granted_permissions or set()
        if tool.required_permission not in permissions:
            self._record(timestamp, name, "denied", "missing_permission")
            raise PermissionError(
                f"Permission required for {name}: {tool.required_permission}"
            )
        if not isinstance(arguments, dict):
            self._record(timestamp, name, "denied", "invalid_arguments")
            raise TypeError("Tool arguments must be a dictionary")
        try:
            result = tool.handler(arguments)
        except Exception:
            self._record(timestamp, name, "error", "handler_error")
            raise
        self._record(timestamp, name, "completed", None)
        return result

    def _record(self, timestamp: str, name: str, status: str, reason: str | None) -> None:
        self.audit_events.append({
            "timestamp_utc": timestamp,
            "tool": name,
            "status": status,
            "reason": reason,
        })


def build_demo_registry(evidence: dict[str, str] | None = None) -> MockToolRegistry:
    """Create a tiny fixture-only registry for tests and local agent experiments."""
    fixture = evidence or {
        "SYNTH-001": "Synthetic fixture: the sample arithmetic result is four."
    }
    registry = MockToolRegistry()

    def lookup(arguments: dict[str, Any]) -> dict[str, Any]:
        source_id = arguments.get("source_id")
        if not isinstance(source_id, str) or not source_id:
            raise ValueError("source_id must be a non-empty string")
        if source_id not in fixture:
            return {"found": False, "source_id": source_id}
        return {"found": True, "source_id": source_id, "text": fixture[source_id]}

    registry.register(MockTool(
        name="lookup_mock_evidence",
        required_permission="research:evidence:read",
        handler=lookup,
    ))
    return registry
