from __future__ import annotations

from kg_tool.services.extraction import ExtractionService


def test_normalize_llm_payload_accepts_alternative_field_names() -> None:
    service = ExtractionService()
    payload = service._normalize_llm_payload(
        {
            "entities": [
                {
                    "entity_id": "food-1",
                    "entity_label": "腌笃鲜",
                    "ontology_class": "Food",
                    "evidence": {
                        "page_no": 1,
                        "text_excerpt": "腌笃鲜是上海风味代表菜。",
                        "chunk_id": "p0001-c0001",
                    },
                },
                {
                    "entity_id": "person-1",
                    "entity_label": "卢威",
                    "ontology_class": "Person",
                    "confidence": "0.88",
                    "evidence": [
                        {
                            "page": 1,
                            "excerpt": "卢威准备上海风味年夜饭。",
                            "chunk": "p0001-c0001",
                        }
                    ],
                },
            ],
            "relations": [
                {
                    "relation_id": "rel-1",
                    "predicate": "CreatedOrPromoted",
                    "subject_id": "person-1",
                    "object_id": "food-1",
                    "evidence": {
                        "page_no": 1,
                        "text_excerpt": "卢威准备腌笃鲜。",
                        "chunk_id": "p0001-c0001",
                    },
                }
            ],
        }
    )

    assert len(payload.entities) == 2
    assert payload.entities[0].mention_id == "food-1"
    assert payload.entities[0].canonical_name == "腌笃鲜"
    assert payload.entities[1].confidence == 0.88
    assert payload.entities[1].evidence[0].chunk_id == "p0001-c0001"
    assert len(payload.relations) == 1
    assert payload.relations[0].source_mention_id == "person-1"
    assert payload.relations[0].target_mention_id == "food-1"
