from __future__ import annotations

from kg_tool.models import Evidence, ExtractedEntity
from kg_tool.services.extraction import ExtractionService


def test_under_extracted_chunk_detection() -> None:
    service = ExtractionService()
    entities = [
        ExtractedEntity(
            mention_id="i1",
            ontology_class="Ingredient",
            canonical_name="糯米",
            confidence=0.9,
            evidence=[Evidence(page_no=1, text_excerpt="糯米", chunk_id="p0001-c0001")],
        ),
        ExtractedEntity(
            mention_id="i2",
            ontology_class="Ingredient",
            canonical_name="豆沙",
            confidence=0.9,
            evidence=[Evidence(page_no=1, text_excerpt="豆沙", chunk_id="p0001-c0001")],
        ),
    ]
    assert service._is_under_extracted("卢威准备八宝饭，糯米和豆沙是原料。", entities) is True

