import pytest

from mfm_research.agent import build_demo_registry


def test_mock_tool_requires_explicit_permission_and_audits_denial():
    registry = build_demo_registry()
    with pytest.raises(PermissionError):
        registry.execute("lookup_mock_evidence", {"source_id": "SYNTH-001"})
    assert registry.audit_events[-1]["status"] == "denied"


def test_mock_tool_returns_fixture_with_permission():
    registry = build_demo_registry()
    result = registry.execute(
        "lookup_mock_evidence",
        {"source_id": "SYNTH-001"},
        {"research:evidence:read"},
    )
    assert result["found"] is True
    assert "synthetic" in result["text"].lower()
    assert registry.audit_events[-1]["status"] == "completed"
