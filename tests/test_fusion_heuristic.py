from __future__ import annotations

from kg_tool.models import Evidence, ExtractedEntity, ExtractionPayload
from kg_tool.services.fusion import FusionService


def test_heuristic_fusion_groups_similar_entities() -> None:
    payload = ExtractionPayload(
        entities=[
            ExtractedEntity(
                mention_id="m1",
                ontology_class="Food",
                canonical_name="宫保鸡丁",
                aliases=["宫爆鸡丁"],
                properties={"FlavorProfile": "酸甜"},
                confidence=0.95,
                evidence=[Evidence(page_no=1, text_excerpt="宫保鸡丁是川菜。", chunk_id="p0001-c0001")],
                review_status="auto",
            ),
            ExtractedEntity(
                mention_id="m2",
                ontology_class="Food",
                canonical_name="宫爆鸡丁",
                aliases=["宫保鸡丁"],
                properties={"FlavorProfile": "酸甜"},
                confidence=0.93,
                evidence=[Evidence(page_no=2, text_excerpt="宫爆鸡丁流传甚广。", chunk_id="p0002-c0001")],
                review_status="confirmed",
            ),
        ]
    )
    result = FusionService().fuse(payload, "sample.pdf")
    assert result.metrics["fusion_engine"] in {"heuristic", "splink"}
    assert len(result.clusters) == 1
