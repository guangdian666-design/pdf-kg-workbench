from __future__ import annotations

from pathlib import Path

from kg_tool.models import Evidence, ExtractedEntity, ExtractedRelation, PromptTemplateConfig, ProviderConfig
from kg_tool.prompt_templates import build_builtin_prompt_config
from kg_tool.services.extraction import ExtractionService
from kg_tool.services.ontology import OntologyService
from kg_tool.services.pdf_parser import PDFParserService


def test_pypdf_chunking_splits_long_text_into_multiple_chunks() -> None:
    service = PDFParserService()
    text = (
        "第一段讲腌笃鲜和卢威在洛杉矶准备年夜饭。" * 20
        + "\n"
        + "第二段讲八宝饭、糯米、豆沙和上海老家。" * 20
    )
    pages = service._build_pages_with_chunks(
        [
            {
                "page_no": 1,
                "text": text,
                "markdown": text,
            }
        ]
    )
    chunks = pages[0]["chunks"]
    assert len(chunks) > 1
    assert all(chunk["chunk_id"].startswith("p0001-c") for chunk in chunks)


def test_extraction_post_process_deduplicates_entities_and_relations() -> None:
    service = ExtractionService()
    evidence = [Evidence(page_no=1, text_excerpt="腌笃鲜用了火腿。", chunk_id="p0001-c0001")]
    entities = [
        ExtractedEntity(
            mention_id="m1",
            ontology_class="Food",
            canonical_name="腌笃鲜",
            confidence=0.95,
            evidence=evidence,
        ),
        ExtractedEntity(
            mention_id="m2",
            ontology_class="Food",
            canonical_name="腌笃鲜",
            confidence=0.94,
            evidence=evidence,
        ),
        ExtractedEntity(
            mention_id="m3",
            ontology_class="Ingredient",
            canonical_name="火腿",
            confidence=0.92,
            evidence=evidence,
        ),
    ]
    relations = [
        ExtractedRelation(
            predicate="MadeFromIngredient",
            source_mention_id="m1",
            target_mention_id="m3",
            confidence=0.9,
            evidence=evidence,
        ),
        ExtractedRelation(
            predicate="MadeFromIngredient",
            source_mention_id="m1",
            target_mention_id="m3",
            confidence=0.88,
            evidence=evidence,
        ),
    ]
    deduped_entities, deduped_relations, relation_debug = service._post_process_chunk(
        entities,
        relations,
        "腌笃鲜用了火腿。",
    )
    assert len(deduped_entities) == 2
    assert len(deduped_relations) == 1
    assert relation_debug["auto_relation_count"] == 1


def test_extraction_post_process_merges_variant_food_names_and_drops_dangling_relations() -> None:
    service = ExtractionService()
    evidence = [Evidence(page_no=1, text_excerpt="年夜饭里有上海熏鱼。", chunk_id="p0001-c0001")]
    entities = [
        ExtractedEntity(
            mention_id="food-1",
            ontology_class="Food",
            canonical_name="上海熏鱼",
            aliases=["熏鱼"],
            confidence=0.95,
            evidence=evidence,
        ),
        ExtractedEntity(
            mention_id="food-2",
            ontology_class="Food",
            canonical_name="熏鱼",
            confidence=0.91,
            evidence=evidence,
        ),
    ]
    relations = [
        ExtractedRelation(
            predicate="BanquetFood",
            source_mention_id="banquet-1",
            target_mention_id="food-2",
            confidence=0.9,
            evidence=evidence,
        ),
    ]
    deduped_entities, deduped_relations, relation_debug = service._post_process_chunk(entities, relations, "年夜饭里有上海熏鱼。")
    assert len(deduped_entities) == 1
    assert "熏鱼" in deduped_entities[0].aliases
    assert deduped_relations == []
    assert relation_debug["dropped_predicates"] == ["BanquetFood"]


def test_extraction_metrics_include_multi_class_counts() -> None:
    service = ExtractionService(OntologyService())
    prompt = build_builtin_prompt_config()
    deduped_entities, deduped_relations = service._deduplicate_payload(
        [
            ExtractedEntity(
                mention_id="food-1",
                ontology_class="Food",
                canonical_name="腌笃鲜",
                confidence=0.95,
                evidence=[Evidence(page_no=1, text_excerpt="腌笃鲜", chunk_id="p0001-c0001")],
            ),
            ExtractedEntity(
                mention_id="person-1",
                ontology_class="Person",
                canonical_name="卢威",
                confidence=0.93,
                evidence=[Evidence(page_no=1, text_excerpt="卢威", chunk_id="p0001-c0001")],
            ),
            ExtractedEntity(
                mention_id="cuisine-1",
                ontology_class="RegionalCuisine",
                canonical_name="上海菜",
                confidence=0.9,
                evidence=[Evidence(page_no=1, text_excerpt="上海老家", chunk_id="p0001-c0001")],
            ),
            ExtractedEntity(
                mention_id="tech-1",
                ontology_class="ProductionTechnique",
                canonical_name="炖",
                confidence=0.88,
                evidence=[Evidence(page_no=1, text_excerpt="慢慢炖", chunk_id="p0001-c0001")],
            ),
        ],
        [
            ExtractedRelation(
                predicate="MadeFromIngredient",
                source_mention_id="food-1",
                target_mention_id="ingredient-1",
                confidence=0.9,
                evidence=[Evidence(page_no=1, text_excerpt="用了火腿", chunk_id="p0001-c0001")],
            )
        ],
    )
    assert len(deduped_entities) == 4
    assert len(deduped_relations) == 1
    assert prompt.system_prompt_template


def test_quality_summary_contains_core_quality_indicators() -> None:
    service = ExtractionService()
    summary = service._build_quality_summary(
        class_counter={"Food": 3, "Person": 1, "RegionalCuisine": 1, "Banquet": 1},
        relation_count=4,
        high_value_entity_count=6,
        relation_sparse_chunks=["p0001-c0001"],
        under_extracted_chunks=[],
        high_value_sparse_chunks=["p0002-c0001"],
        candidate_ok_but_weak_chunks=["p0002-c0002"],
        auto_relation_count=3,
        pending_relation_count=1,
        promoted_relation_count=2,
        dropped_relation_count=1,
    )
    assert summary["quality_gate_passed"] is True
    assert summary["relation_sparse_chunk_count"] == 1
    assert summary["major_class_distribution"]["Food"] == 3
    assert summary["relation_quality_gate_passed"] is True


def test_relation_confidence_is_promoted_for_clear_food_ingredient_evidence() -> None:
    service = ExtractionService()
    relation = ExtractedRelation(
        predicate="MadeFromIngredient",
        source_mention_id="food-1",
        target_mention_id="ingredient-1",
        confidence=0.68,
        evidence=[Evidence(page_no=1, text_excerpt="腌笃鲜用了火腿和冬笋。", chunk_id="p0001-c0001")],
    )
    source = ExtractedEntity(
        mention_id="food-1",
        ontology_class="Food",
        canonical_name="腌笃鲜",
        confidence=0.92,
        evidence=relation.evidence,
    )
    target = ExtractedEntity(
        mention_id="ingredient-1",
        ontology_class="Ingredient",
        canonical_name="火腿",
        confidence=0.9,
        evidence=relation.evidence,
    )
    calibrated = service._calibrate_relation_confidence(relation, source, target, "腌笃鲜用了火腿和冬笋。")
    assert calibrated >= 0.86


def test_relation_confidence_is_promoted_for_food_cuisine_evidence() -> None:
    service = ExtractionService()
    relation = ExtractedRelation(
        predicate="BelongsToRegionalCuisine",
        source_mention_id="food-1",
        target_mention_id="cuisine-1",
        confidence=0.7,
        evidence=[Evidence(page_no=1, text_excerpt="腌笃鲜是上海风味代表菜。", chunk_id="p0001-c0001")],
    )
    source = ExtractedEntity(
        mention_id="food-1",
        ontology_class="Food",
        canonical_name="腌笃鲜",
        confidence=0.91,
        evidence=relation.evidence,
    )
    target = ExtractedEntity(
        mention_id="cuisine-1",
        ontology_class="RegionalCuisine",
        canonical_name="上海风味",
        confidence=0.88,
        evidence=relation.evidence,
    )
    calibrated = service._calibrate_relation_confidence(relation, source, target, "腌笃鲜是上海风味代表菜。")
    assert calibrated >= 0.85


def test_generic_ingredient_relation_is_not_promoted() -> None:
    service = ExtractionService()
    relation = ExtractedRelation(
        predicate="MadeFromIngredient",
        source_mention_id="food-1",
        target_mention_id="ingredient-1",
        confidence=0.74,
        evidence=[Evidence(page_no=1, text_excerpt="年夜饭里有鱼。", chunk_id="p0001-c0001")],
    )
    source = ExtractedEntity(
        mention_id="food-1",
        ontology_class="Food",
        canonical_name="蒸鱼",
        confidence=0.9,
        evidence=relation.evidence,
    )
    target = ExtractedEntity(
        mention_id="ingredient-1",
        ontology_class="Ingredient",
        canonical_name="鱼",
        confidence=0.9,
        evidence=relation.evidence,
        review_status="pending",
    )
    calibrated = service._calibrate_relation_confidence(relation, source, target, "年夜饭里有鱼。")
    assert calibrated <= 0.74
