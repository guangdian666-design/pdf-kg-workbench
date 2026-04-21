from __future__ import annotations

from kg_tool.runtime_capabilities import RuntimeCapabilities, detect_runtime_capabilities


def test_detect_runtime_capabilities_shape() -> None:
    result = detect_runtime_capabilities()
    assert isinstance(result, RuntimeCapabilities)
    assert result.pdf_engine in {"docling", "pypdf", "unavailable"}
    assert result.fusion_engine in {"splink", "heuristic", "unavailable"}
    assert isinstance(result.issues, list)
