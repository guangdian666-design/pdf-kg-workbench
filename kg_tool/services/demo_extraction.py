from __future__ import annotations

from typing import Any

from kg_tool.models import (
    Evidence,
    ExtractedEntity,
    ExtractedRelation,
    ExtractionPayload,
    OntologyCatalog,
)


class DemoExtractionService:
    def extract(
        self,
        parsed_pdf: dict[str, Any],
        catalog: OntologyCatalog,
        pdf_name: str,
    ) -> ExtractionPayload:
        chunks = {
            chunk["chunk_id"]: chunk
            for page in parsed_pdf.get("pages", [])
            for chunk in page.get("chunks", [])
            if chunk.get("text")
        }
        entities = [
            ExtractedEntity(
                mention_id="food-kungpao-1",
                ontology_class="Food",
                canonical_name="宫保鸡丁",
                aliases=["宫爆鸡丁"],
                properties={"Alias": "宫爆鸡丁", "FlavorProfile": "香辣"},
                confidence=0.97,
                evidence=[self._evidence(chunks, "p0001-c0001")],
                review_status="auto",
            ),
            ExtractedEntity(
                mention_id="food-kungpao-2",
                ontology_class="Food",
                canonical_name="宫爆鸡丁",
                aliases=["宫保鸡丁"],
                properties={"Alias": "宫保鸡丁", "FlavorProfile": "香辣微甜"},
                confidence=0.91,
                evidence=[self._evidence(chunks, "p0001-c0004")],
                review_status="auto",
            ),
            ExtractedEntity(
                mention_id="food-mapo-1",
                ontology_class="Food",
                canonical_name="麻婆豆腐",
                aliases=[],
                properties={"FlavorProfile": "麻辣"},
                confidence=0.96,
                evidence=[self._evidence(chunks, "p0001-c0003")],
                review_status="auto",
            ),
            ExtractedEntity(
                mention_id="ingredient-chicken",
                ontology_class="Ingredient",
                canonical_name="鸡肉",
                aliases=[],
                properties={},
                confidence=0.98,
                evidence=[self._evidence(chunks, "p0001-c0002")],
                review_status="auto",
            ),
            ExtractedEntity(
                mention_id="ingredient-peanut",
                ontology_class="Ingredient",
                canonical_name="花生",
                aliases=[],
                properties={},
                confidence=0.98,
                evidence=[self._evidence(chunks, "p0001-c0002")],
                review_status="auto",
            ),
            ExtractedEntity(
                mention_id="ingredient-chili",
                ontology_class="Ingredient",
                canonical_name="干辣椒",
                aliases=[],
                properties={},
                confidence=0.97,
                evidence=[self._evidence(chunks, "p0001-c0002")],
                review_status="auto",
            ),
            ExtractedEntity(
                mention_id="ingredient-tofu",
                ontology_class="Ingredient",
                canonical_name="豆腐",
                aliases=[],
                properties={},
                confidence=0.97,
                evidence=[self._evidence(chunks, "p0001-c0003")],
                review_status="auto",
            ),
            ExtractedEntity(
                mention_id="ingredient-beef",
                ontology_class="Ingredient",
                canonical_name="牛肉末",
                aliases=[],
                properties={},
                confidence=0.95,
                evidence=[self._evidence(chunks, "p0001-c0003")],
                review_status="auto",
            ),
            ExtractedEntity(
                mention_id="cuisine-sichuan",
                ontology_class="RegionalCuisine",
                canonical_name="川菜",
                aliases=["四川菜"],
                properties={},
                confidence=0.99,
                evidence=[self._evidence(chunks, "p0001-c0004")],
                review_status="auto",
            ),
            ExtractedEntity(
                mention_id="technique-stirfry",
                ontology_class="ProductionTechnique",
                canonical_name="爆炒",
                aliases=[],
                properties={},
                confidence=0.94,
                evidence=[self._evidence(chunks, "p0001-c0002")],
                review_status="auto",
            ),
        ]
        relations = [
            self._relation("BelongsToRegionalCuisine", "food-kungpao-1", "cuisine-sichuan", 0.97, chunks, "p0001-c0004"),
            self._relation("BelongsToRegionalCuisine", "food-kungpao-2", "cuisine-sichuan", 0.89, chunks, "p0001-c0004"),
            self._relation("BelongsToRegionalCuisine", "food-mapo-1", "cuisine-sichuan", 0.96, chunks, "p0001-c0004"),
            self._relation("MadeFromIngredient", "food-kungpao-1", "ingredient-chicken", 0.96, chunks, "p0001-c0002"),
            self._relation("MadeFromIngredient", "food-kungpao-1", "ingredient-peanut", 0.95, chunks, "p0001-c0002"),
            self._relation("MadeFromIngredient", "food-kungpao-1", "ingredient-chili", 0.94, chunks, "p0001-c0002"),
            self._relation("UsesTechnique", "food-kungpao-1", "technique-stirfry", 0.93, chunks, "p0001-c0002"),
            self._relation("MadeFromIngredient", "food-mapo-1", "ingredient-tofu", 0.95, chunks, "p0001-c0003"),
            self._relation("MadeFromIngredient", "food-mapo-1", "ingredient-beef", 0.91, chunks, "p0001-c0003"),
        ]
        payload = ExtractionPayload(
            entities=entities,
            relations=relations,
            stage_metrics={
                "chunk_count": len(chunks),
                "entity_count": len(entities),
                "relation_count": len(relations),
                "failed_chunks": 0,
                "errors": [],
                "class_distribution": self._class_distribution(entities),
                "extraction_engine": "demo",
                "source_doc_name": pdf_name,
            },
        )
        return self._filter_by_catalog(payload, catalog)

    def _relation(
        self,
        predicate: str,
        source_mention_id: str,
        target_mention_id: str,
        confidence: float,
        chunks: dict[str, dict[str, Any]],
        chunk_id: str,
    ) -> ExtractedRelation:
        return ExtractedRelation(
            predicate=predicate,
            source_mention_id=source_mention_id,
            target_mention_id=target_mention_id,
            properties={},
            confidence=confidence,
            evidence=[self._evidence(chunks, chunk_id)],
            review_status="auto",
        )

    def _evidence(self, chunks: dict[str, dict[str, Any]], chunk_id: str) -> Evidence:
        chunk = chunks[chunk_id]
        return Evidence(
            page_no=chunk["page_no"],
            text_excerpt=chunk["text"],
            chunk_id=chunk_id,
        )

    def _class_distribution(self, entities: list[ExtractedEntity]) -> dict[str, int]:
        summary: dict[str, int] = {}
        for entity in entities:
            summary[entity.ontology_class] = summary.get(entity.ontology_class, 0) + 1
        return summary

    def _filter_by_catalog(
        self,
        payload: ExtractionPayload,
        catalog: OntologyCatalog,
    ) -> ExtractionPayload:
        allowed_classes = {item.local_name for item in catalog.classes}
        allowed_predicates = {item.local_name for item in catalog.object_properties}
        allowed_properties = {item.local_name for item in catalog.datatype_properties}

        payload.entities = [
            entity
            for entity in payload.entities
            if entity.ontology_class in allowed_classes
        ]
        for entity in payload.entities:
            entity.properties = {
                key: value
                for key, value in entity.properties.items()
                if key in allowed_properties
            }

        valid_mentions = {entity.mention_id for entity in payload.entities}
        payload.relations = [
            relation
            for relation in payload.relations
            if relation.predicate in allowed_predicates
            and relation.source_mention_id in valid_mentions
            and relation.target_mention_id in valid_mentions
        ]
        payload.stage_metrics["entity_count"] = len(payload.entities)
        payload.stage_metrics["relation_count"] = len(payload.relations)
        return payload
