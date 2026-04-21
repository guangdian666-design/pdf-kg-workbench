from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from pydantic import BaseModel, Field
from pydantic import ValidationError

from kg_tool.constants import EXTRACTION_LOW_CONFIDENCE
from kg_tool.models import (
    Evidence,
    ExtractedEntity,
    ExtractedRelation,
    ExtractionPayload,
    OntologyCatalog,
    PromptTemplateConfig,
    ProviderTestResult,
    ProviderConfig,
)
from kg_tool.prompt_templates import render_prompt_template, validate_prompt_template
from kg_tool.runtime_capabilities import detect_runtime_capabilities
from kg_tool.services.ontology import OntologyService
from kg_tool.utils import stable_id, truncate_text

HIGH_VALUE_CLASSES = {"Food", "Person", "RegionalCuisine", "Banquet", "FoodCustom", "Event", "ProductionTechnique"}
GENERIC_INGREDIENTS = {"鱼", "鸡", "肉", "菜"}
RELATION_TRIGGER_TERMS: dict[str, tuple[str, ...]] = {
    "MadeFromIngredient": ("用", "加入", "原料", "食材", "做成", "包", "馅", "配", "放入"),
    "BelongsToRegionalCuisine": ("风味", "菜", "属于", "家乡味", "代表菜", "老家"),
    "BanquetFood": ("年夜饭里有", "菜单包括", "年夜饭", "团圆饭", "宴席", "宴"),
    "FestivalFood": ("春节吃", "除夕吃", "过年吃", "新春吃", "节日里吃", "春节"),
    "CustomFood": ("习俗是", "食俗", "年俗", "讲究吃", "传统要吃"),
}


class _LLMEvidence(BaseModel):
    page_no: int
    text_excerpt: str
    chunk_id: str


class _LLMEntity(BaseModel):
    mention_id: str | None = None
    ontology_class: str
    canonical_name: str
    aliases: list[str] = Field(default_factory=list)
    properties: dict[str, Any] = Field(default_factory=dict)
    confidence: float = 0.0
    evidence: list[_LLMEvidence] = Field(default_factory=list)


class _LLMRelation(BaseModel):
    predicate: str
    source_mention_id: str
    target_mention_id: str
    properties: dict[str, Any] = Field(default_factory=dict)
    confidence: float = 0.0
    evidence: list[_LLMEvidence] = Field(default_factory=list)


class _LLMExtractionPayload(BaseModel):
    entities: list[_LLMEntity] = Field(default_factory=list)
    relations: list[_LLMRelation] = Field(default_factory=list)


class ExtractionService:
    def __init__(self, ontology_service: OntologyService | None = None):
        self.ontology_service = ontology_service or OntologyService()

    def extract(
        self,
        parsed_pdf: dict[str, Any],
        catalog: OntologyCatalog,
        provider: ProviderConfig,
        prompt_config: PromptTemplateConfig,
        progress_callback: Any | None = None,
    ) -> ExtractionPayload:
        capabilities = detect_runtime_capabilities()
        if not capabilities.llm_ready:
            raise RuntimeError("未检测到可用的抽取依赖，请先安装 openai 与 instructor。")
        validate_prompt_template(prompt_config)
        chunks = self._collect_chunks(parsed_pdf)
        entities: list[ExtractedEntity] = []
        relations: list[ExtractedRelation] = []
        errors: list[str] = []
        relation_sparse_chunks: list[str] = []
        under_extracted_chunks: list[str] = []
        subset_debug: list[dict[str, Any]] = []
        chunk_debug: list[dict[str, Any]] = []

        client, openai_client = self._build_clients(provider)
        engines_used: list[str] = []
        for chunk in chunks:
            try:
                subset = self.ontology_service.summarize_for_prompt(catalog, chunk["text"])
                subset_debug.append(
                    {
                        "chunk_id": chunk["chunk_id"],
                        "page_no": chunk["page_no"],
                        "chunk_preview": truncate_text(chunk["text"], 220),
                        "ontology_subset": subset,
                    }
                )
                response, engine_name = self._extract_chunk(
                    client,
                    openai_client,
                    provider,
                    chunk,
                    subset,
                    prompt_config,
                )
                engines_used.append(engine_name)
                chunk_entities, chunk_relations = self._convert_response(response, chunk)
                chunk_entities, chunk_relations, relation_debug = self._post_process_chunk(
                    chunk_entities=chunk_entities,
                    chunk_relations=chunk_relations,
                    chunk_text=chunk["text"],
                )
                if chunk_entities and not chunk_relations:
                    relation_sparse_chunks.append(chunk["chunk_id"])
                if self._is_under_extracted(chunk["text"], chunk_entities):
                    under_extracted_chunks.append(chunk["chunk_id"])
                chunk_debug.append(
                    {
                        "chunk_id": chunk["chunk_id"],
                        "page_no": chunk["page_no"],
                        "chunk_preview": truncate_text(chunk["text"], 220),
                        "entity_count": len(chunk_entities),
                        "relation_count": len(chunk_relations),
                        "entity_classes": [entity.ontology_class for entity in chunk_entities],
                        "relation_predicates": [relation.predicate for relation in chunk_relations],
                        "high_value_entity_count": sum(
                            1 for entity in chunk_entities if entity.ontology_class in HIGH_VALUE_CLASSES
                        ),
                        "candidate_class_names": [item["local_name"] for item in subset.get("candidate_classes", [])],
                        "candidate_relation_names": [item["local_name"] for item in subset.get("candidate_relations", [])],
                        "candidate_has_high_value_class": any(
                            item["local_name"] in HIGH_VALUE_CLASSES
                            for item in subset.get("candidate_classes", [])
                        ),
                        "auto_relation_count": relation_debug["auto_relation_count"],
                        "pending_relation_count": relation_debug["pending_relation_count"],
                        "promoted_predicates": relation_debug["promoted_predicates"],
                        "dropped_predicates": relation_debug["dropped_predicates"],
                        "under_extracted": chunk["chunk_id"] in under_extracted_chunks,
                        "failed": False,
                    }
                )
                if progress_callback is not None:
                    progress_callback(chunk["chunk_id"], "completed")
                entities.extend(chunk_entities)
                relations.extend(chunk_relations)
            except Exception as exc:
                errors.append(f"{chunk['chunk_id']}: {truncate_text(str(exc), 280)}")
                chunk_debug.append(
                    {
                        "chunk_id": chunk["chunk_id"],
                        "page_no": chunk["page_no"],
                        "chunk_preview": truncate_text(chunk["text"], 220),
                        "entity_count": 0,
                        "relation_count": 0,
                        "entity_classes": [],
                        "relation_predicates": [],
                        "under_extracted": False,
                        "failed": True,
                        "error": truncate_text(str(exc), 280),
                    }
                )
                if progress_callback is not None:
                    progress_callback(chunk["chunk_id"], "failed")

        entities, relations = self._deduplicate_payload(entities, relations)
        class_counter = Counter(entity.ontology_class for entity in entities)
        high_value_entity_count = sum(class_counter.get(name, 0) for name in HIGH_VALUE_CLASSES)
        high_value_sparse_chunks = [
            item["chunk_id"]
            for item in chunk_debug
            if item.get("high_value_entity_count", 0) > 0 and item.get("relation_count", 0) == 0 and not item.get("failed")
        ]
        candidate_ok_but_weak_chunks = [
            item["chunk_id"]
            for item in chunk_debug
            if item.get("candidate_has_high_value_class") and item.get("high_value_entity_count", 0) == 0 and not item.get("failed")
        ]
        relation_weak_chunks = [
            item["chunk_id"]
            for item in chunk_debug
            if item.get("pending_relation_count", 0) > 0 and item.get("auto_relation_count", 0) == 0 and not item.get("failed")
        ]
        auto_relation_count = sum(1 for relation in relations if relation.review_status in {"auto", "confirmed"})
        pending_relation_count = sum(1 for relation in relations if relation.review_status == "pending")
        promoted_relation_count = sum(len(item.get("promoted_predicates", [])) for item in chunk_debug)
        dropped_relation_count = sum(len(item.get("dropped_predicates", [])) for item in chunk_debug)
        quality_summary = self._build_quality_summary(
            class_counter=class_counter,
            relation_count=len(relations),
            high_value_entity_count=high_value_entity_count,
            relation_sparse_chunks=relation_sparse_chunks,
            under_extracted_chunks=under_extracted_chunks,
            high_value_sparse_chunks=high_value_sparse_chunks,
            candidate_ok_but_weak_chunks=candidate_ok_but_weak_chunks,
            auto_relation_count=auto_relation_count,
            pending_relation_count=pending_relation_count,
            promoted_relation_count=promoted_relation_count,
            dropped_relation_count=dropped_relation_count,
        )

        payload = ExtractionPayload(
            entities=entities,
            relations=relations,
            stage_metrics={
                "chunk_count": len(chunks),
                "entity_count": len(entities),
                "relation_count": len(relations),
                "failed_chunks": len(errors),
                "errors": errors,
                "class_distribution": dict(class_counter),
                "extraction_engine": self._summarize_engine(engines_used),
                "provider_name": provider.name,
                "model": provider.model,
                "prompt_version": prompt_config.version,
                "prompt_source": prompt_config.source,
                "relation_sparse_chunks": relation_sparse_chunks,
                "under_extracted_chunks": under_extracted_chunks,
                "high_value_sparse_chunks": high_value_sparse_chunks,
                "candidate_ok_but_weak_chunks": candidate_ok_but_weak_chunks,
                "relation_weak_chunks": relation_weak_chunks,
                "high_value_entity_count": high_value_entity_count,
                "food_entity_count": class_counter.get("Food", 0),
                "person_entity_count": class_counter.get("Person", 0),
                "regional_cuisine_count": class_counter.get("RegionalCuisine", 0),
                "technique_count": class_counter.get("ProductionTechnique", 0),
                "auto_relation_count": auto_relation_count,
                "pending_relation_count": pending_relation_count,
                "promoted_relation_count": promoted_relation_count,
                "dropped_relation_count": dropped_relation_count,
                "relation_quality_gate_passed": auto_relation_count > 0 and auto_relation_count >= pending_relation_count,
                "ontology_prompt_subset": subset_debug,
                "extraction_chunk_debug": chunk_debug,
                "quality_summary": quality_summary,
            },
        )
        summary = self.ontology_service.validate_payload(payload, catalog)
        return summary.payload

    def test_provider(self, provider: ProviderConfig) -> ProviderTestResult:
        _, openai_client = self._build_clients(provider)
        try:
            response = openai_client.chat.completions.create(
                model=provider.model,
                temperature=0,
                max_tokens=64,
                messages=[
                    {
                        "role": "system",
                        "content": 'Return a compact JSON object with one field: {"ok": true}.',
                    },
                    {"role": "user", "content": "ping"},
                ],
                response_format={"type": "json_object"},
            )
            content = self._extract_text_content(response)
            if not content:
                return ProviderTestResult(ok=False, message="模型返回为空。", raw_text=None)
            data = json.loads(content)
            return ProviderTestResult(ok=bool(data.get("ok")), message="模型最小调用成功。", raw_text=content)
        except Exception as exc:
            return ProviderTestResult(ok=False, message=f"模型最小调用失败：{exc}", raw_text=None)

    def _build_clients(self, provider: ProviderConfig):
        from openai import OpenAI

        headers = provider.extra_headers or {}
        openai_client = OpenAI(
            api_key=provider.api_key,
            base_url=provider.base_url,
            default_headers=headers,
            timeout=provider.timeout_s,
        )
        try:
            import instructor

            client = instructor.from_openai(openai_client, mode=instructor.Mode.JSON)
        except Exception:
            client = None
        return client, openai_client

    def _extract_chunk(
        self,
        client: Any,
        openai_client: Any,
        provider: ProviderConfig,
        chunk: dict[str, Any],
        subset: dict[str, list[dict[str, str]]],
        prompt_config: PromptTemplateConfig,
    ) -> tuple[_LLMExtractionPayload, str]:
        messages = self._build_messages(chunk, subset, prompt_config)
        if client is not None:
            try:
                response = client.chat.completions.create(
                    model=provider.model,
                    response_model=_LLMExtractionPayload,
                    temperature=provider.temperature,
                    max_retries=2,
                    max_tokens=provider.max_tokens,
                    messages=messages,
                )
                return response, "instructor"
            except Exception:
                pass
        completion = openai_client.chat.completions.create(
            model=provider.model,
            temperature=provider.temperature,
            max_tokens=provider.max_tokens,
            messages=messages,
            response_format={"type": "json_object"},
        )
        content = self._extract_text_content(completion)
        if not content:
            raise RuntimeError("模型未返回可解析的 JSON 文本。")
        try:
            payload = self._normalize_llm_payload(json.loads(self._strip_json_fence(content)))
            return payload, "json-fallback"
        except (json.JSONDecodeError, ValidationError) as exc:
            raise RuntimeError(f"模型 JSON 回退解析失败：{exc}") from exc

    def _strip_json_fence(self, content: str) -> str:
        stripped = content.strip()
        if stripped.startswith("```"):
            lines = stripped.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            return "\n".join(lines).strip()
        return stripped

    def _normalize_llm_payload(self, raw_data: Any) -> _LLMExtractionPayload:
        if isinstance(raw_data, _LLMExtractionPayload):
            return raw_data
        if not isinstance(raw_data, dict):
            raise ValidationError.from_exception_data("_LLMExtractionPayload", [])

        normalized_entities = [self._normalize_llm_entity(item) for item in raw_data.get("entities", []) if isinstance(item, dict)]
        normalized_relations = [self._normalize_llm_relation(item) for item in raw_data.get("relations", []) if isinstance(item, dict)]
        return _LLMExtractionPayload.model_validate(
            {
                "entities": normalized_entities,
                "relations": normalized_relations,
            }
        )

    def _normalize_llm_entity(self, item: dict[str, Any]) -> dict[str, Any]:
        aliases = item.get("aliases", [])
        if isinstance(aliases, str):
            aliases = [part.strip() for part in aliases.replace(";", ",").split(",") if part.strip()]
        if not isinstance(aliases, list):
            aliases = []
        evidence = item.get("evidence", [])
        if isinstance(evidence, dict):
            evidence = [evidence]

        return {
            "mention_id": item.get("mention_id") or item.get("entity_id") or item.get("id"),
            "ontology_class": item.get("ontology_class") or item.get("entity_type") or item.get("class"),
            "canonical_name": item.get("canonical_name") or item.get("entity_label") or item.get("name") or item.get("label"),
            "aliases": [str(alias) for alias in aliases],
            "properties": item.get("properties") if isinstance(item.get("properties"), dict) else {},
            "confidence": self._coerce_confidence(item.get("confidence")),
            "evidence": [self._normalize_llm_evidence(entry) for entry in evidence if isinstance(entry, dict)],
        }

    def _normalize_llm_relation(self, item: dict[str, Any]) -> dict[str, Any]:
        evidence = item.get("evidence", [])
        if isinstance(evidence, dict):
            evidence = [evidence]
        return {
            "predicate": item.get("predicate") or item.get("relation_type") or item.get("type"),
            "source_mention_id": item.get("source_mention_id") or item.get("subject_id") or item.get("source_id") or item.get("head_id"),
            "target_mention_id": item.get("target_mention_id") or item.get("object_id") or item.get("target_id") or item.get("tail_id"),
            "properties": item.get("properties") if isinstance(item.get("properties"), dict) else {},
            "confidence": self._coerce_confidence(item.get("confidence")),
            "evidence": [self._normalize_llm_evidence(entry) for entry in evidence if isinstance(entry, dict)],
        }

    def _normalize_llm_evidence(self, item: dict[str, Any]) -> dict[str, Any]:
        return {
            "page_no": int(item.get("page_no") or item.get("page") or item.get("pageNumber") or 0),
            "text_excerpt": item.get("text_excerpt") or item.get("excerpt") or item.get("quote") or "",
            "chunk_id": item.get("chunk_id") or item.get("chunk") or "",
        }

    def _coerce_confidence(self, value: Any) -> float:
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            try:
                return float(value)
            except ValueError:
                return 0.72
        return 0.72

    def _summarize_engine(self, engines_used: list[str]) -> str:
        if not engines_used:
            return "none"
        if "json-fallback" in engines_used:
            return "json-fallback"
        if "instructor" in engines_used:
            return "instructor"
        return engines_used[0]

    def _post_process_chunk(
        self,
        chunk_entities: list[ExtractedEntity],
        chunk_relations: list[ExtractedRelation],
        chunk_text: str,
    ) -> tuple[list[ExtractedEntity], list[ExtractedRelation], dict[str, Any]]:
        deduped_entities: list[ExtractedEntity] = []
        entity_keys: dict[tuple[str, str, tuple[tuple[int, str], ...]], ExtractedEntity] = {}
        mention_redirects: dict[str, str] = {}
        for entity in chunk_entities:
            evidence_key = tuple((item.page_no, item.chunk_id) for item in entity.evidence)
            key = (entity.ontology_class, self._normalize_entity_name(entity.canonical_name), evidence_key)
            existing = entity_keys.get(key)
            if existing is None:
                existing = next(
                    (
                        candidate
                        for candidate in deduped_entities
                        if self._should_merge_entity_variants(candidate, entity, evidence_key)
                    ),
                    None,
                )
            if existing is not None:
                mention_redirects[entity.mention_id] = existing.mention_id
                self._merge_entity(existing, entity)
                continue
            entity_keys[key] = entity
            deduped_entities.append(entity)
            mention_redirects[entity.mention_id] = entity.mention_id

        has_specific_food = any(
            entity.ontology_class == "Food" and len(entity.canonical_name) >= 2
            for entity in deduped_entities
        )
        if has_specific_food:
            for entity in deduped_entities:
                if entity.ontology_class == "Ingredient" and entity.canonical_name in GENERIC_INGREDIENTS:
                    entity.confidence = min(entity.confidence, 0.55)
                    entity.review_status = "pending"

        deduped_relations: list[ExtractedRelation] = []
        relation_keys: set[tuple[str, str, str, tuple[tuple[int, str], ...]]] = set()
        entity_map = {entity.mention_id: entity for entity in deduped_entities}
        promoted_predicates: list[str] = []
        dropped_predicates: list[str] = []
        for relation in chunk_relations:
            relation.source_mention_id = mention_redirects.get(relation.source_mention_id, relation.source_mention_id)
            relation.target_mention_id = mention_redirects.get(relation.target_mention_id, relation.target_mention_id)
            if relation.source_mention_id not in entity_map or relation.target_mention_id not in entity_map:
                dropped_predicates.append(relation.predicate)
                continue
            if relation.source_mention_id == relation.target_mention_id:
                dropped_predicates.append(relation.predicate)
                continue
            evidence_key = tuple((item.page_no, item.chunk_id) for item in relation.evidence)
            key = (relation.predicate, relation.source_mention_id, relation.target_mention_id, evidence_key)
            if key in relation_keys:
                continue
            source_entity = entity_map[relation.source_mention_id]
            target_entity = entity_map[relation.target_mention_id]
            if target_entity.ontology_class == "Ingredient" and target_entity.canonical_name in GENERIC_INGREDIENTS:
                relation.confidence = min(relation.confidence, 0.6)
                relation.review_status = "pending"
            original_confidence = relation.confidence
            relation.confidence = self._calibrate_relation_confidence(
                relation=relation,
                source_entity=source_entity,
                target_entity=target_entity,
                chunk_text=chunk_text,
            )
            if relation.confidence > original_confidence:
                promoted_predicates.append(relation.predicate)
            relation.review_status = "pending" if relation.confidence < EXTRACTION_LOW_CONFIDENCE else "auto"
            relation_keys.add(key)
            deduped_relations.append(relation)
        return deduped_entities, deduped_relations, {
            "auto_relation_count": sum(1 for relation in deduped_relations if relation.review_status in {"auto", "confirmed"}),
            "pending_relation_count": sum(1 for relation in deduped_relations if relation.review_status == "pending"),
            "promoted_predicates": promoted_predicates,
            "dropped_predicates": dropped_predicates,
        }

    def _deduplicate_payload(
        self,
        entities: list[ExtractedEntity],
        relations: list[ExtractedRelation],
    ) -> tuple[list[ExtractedEntity], list[ExtractedRelation]]:
        deduped_entities: list[ExtractedEntity] = []
        seen_entities: set[tuple[str, str, int, str]] = set()
        for entity in entities:
            lead_evidence = entity.evidence[0] if entity.evidence else Evidence(page_no=0, text_excerpt="", chunk_id="")
            key = (
                entity.ontology_class,
                entity.canonical_name,
                lead_evidence.page_no,
                lead_evidence.chunk_id,
            )
            if key in seen_entities:
                continue
            seen_entities.add(key)
            deduped_entities.append(entity)

        deduped_relations: list[ExtractedRelation] = []
        seen_relations: set[tuple[str, str, str, int, str]] = set()
        for relation in relations:
            lead_evidence = relation.evidence[0] if relation.evidence else Evidence(page_no=0, text_excerpt="", chunk_id="")
            key = (
                relation.predicate,
                relation.source_mention_id,
                relation.target_mention_id,
                lead_evidence.page_no,
                lead_evidence.chunk_id,
            )
            if key in seen_relations:
                continue
            seen_relations.add(key)
            deduped_relations.append(relation)
        return deduped_entities, deduped_relations

    def _build_messages(
        self,
        chunk: dict[str, Any],
        ontology_subset: dict[str, list[dict[str, str]]],
        prompt_config: PromptTemplateConfig,
    ) -> list[dict[str, str]]:
        variables = {
            "ontology_subset_json": ontology_subset,
            "page_no": chunk["page_no"],
            "chunk_id": chunk["chunk_id"],
            "chunk_text": chunk["text"],
        }
        return [
            {
                "role": "system",
                "content": render_prompt_template(prompt_config.system_prompt_template, variables),
            },
            {
                "role": "user",
                "content": render_prompt_template(prompt_config.user_prompt_template, variables),
            },
        ]

    def _extract_text_content(self, completion: Any) -> str:
        try:
            message = completion.choices[0].message
        except Exception:
            return ""
        content = getattr(message, "content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            texts = []
            for item in content:
                if isinstance(item, dict):
                    text = item.get("text")
                else:
                    text = getattr(item, "text", None)
                if text:
                    texts.append(text)
            return "".join(texts)
        return ""

    def _normalize_entity_name(self, value: str) -> str:
        normalized = re.sub(r"[\s()（）·,，、.。:：;；\"'“”‘’]+", "", value or "")
        return normalized.lower()

    def _should_merge_entity_variants(
        self,
        left: ExtractedEntity,
        right: ExtractedEntity,
        evidence_key: tuple[tuple[int, str], ...],
    ) -> bool:
        if left.ontology_class != right.ontology_class:
            return False
        left_evidence_key = tuple((item.page_no, item.chunk_id) for item in left.evidence)
        if left_evidence_key != evidence_key:
            return False
        left_names = {self._normalize_entity_name(left.canonical_name), *(self._normalize_entity_name(alias) for alias in left.aliases)}
        right_names = {self._normalize_entity_name(right.canonical_name), *(self._normalize_entity_name(alias) for alias in right.aliases)}
        left_names.discard("")
        right_names.discard("")
        return bool(left_names & right_names)

    def _merge_entity(self, target: ExtractedEntity, incoming: ExtractedEntity) -> None:
        alias_pool = {
            *target.aliases,
            *incoming.aliases,
            incoming.canonical_name,
        }
        alias_pool.discard(target.canonical_name)
        target.aliases = sorted(alias_pool)
        target.confidence = max(target.confidence, incoming.confidence)
        target.properties = {**target.properties, **incoming.properties}
        merged_evidence = {item.model_dump_json(): item for item in [*target.evidence, *incoming.evidence]}
        target.evidence = list(merged_evidence.values())
        if incoming.review_status == "pending":
            target.review_status = "pending"

    def _is_under_extracted(self, chunk_text: str, entities: list[ExtractedEntity]) -> bool:
        ingredient_count = sum(1 for entity in entities if entity.ontology_class == "Ingredient")
        high_value_count = sum(1 for entity in entities if entity.ontology_class in HIGH_VALUE_CLASSES)
        if ingredient_count < 2 or high_value_count > 0:
            return False
        trigger_terms = ("饭", "鱼", "鸭", "鸡", "斋", "鲜", "风味", "年夜饭", "团圆饭", "侨胞", "先生", "老板", "上海", "北京")
        return any(term in chunk_text for term in trigger_terms)

    def _build_quality_summary(
        self,
        class_counter: Counter[str],
        relation_count: int,
        high_value_entity_count: int,
        relation_sparse_chunks: list[str],
        under_extracted_chunks: list[str],
        high_value_sparse_chunks: list[str],
        candidate_ok_but_weak_chunks: list[str],
        auto_relation_count: int,
        pending_relation_count: int,
        promoted_relation_count: int,
        dropped_relation_count: int,
    ) -> dict[str, Any]:
        return {
            "high_value_entity_count": high_value_entity_count,
            "relation_count": relation_count,
            "relation_sparse_chunk_count": len(relation_sparse_chunks),
            "under_extracted_chunk_count": len(under_extracted_chunks),
            "high_value_sparse_chunk_count": len(high_value_sparse_chunks),
            "candidate_ok_but_weak_chunk_count": len(candidate_ok_but_weak_chunks),
            "auto_relation_count": auto_relation_count,
            "pending_relation_count": pending_relation_count,
            "promoted_relation_count": promoted_relation_count,
            "dropped_relation_count": dropped_relation_count,
            "major_class_distribution": {
                key: class_counter.get(key, 0)
                for key in ("Food", "Person", "RegionalCuisine", "Banquet", "FoodCustom", "SolarTermOrFestival", "Event")
            },
            "quality_gate_passed": high_value_entity_count > 0 and relation_count > 0,
            "relation_quality_gate_passed": auto_relation_count > 0 and auto_relation_count >= pending_relation_count,
        }

    def _calibrate_relation_confidence(
        self,
        relation: ExtractedRelation,
        source_entity: ExtractedEntity,
        target_entity: ExtractedEntity,
        chunk_text: str,
    ) -> float:
        confidence = relation.confidence
        normalized_text = chunk_text or ""
        trigger_terms = RELATION_TRIGGER_TERMS.get(relation.predicate, ())
        has_trigger = any(term in normalized_text for term in trigger_terms)
        source_pending = source_entity.review_status == "pending"
        target_pending = target_entity.review_status == "pending"

        if relation.predicate == "MadeFromIngredient":
            if source_entity.ontology_class == "Food" and target_entity.ontology_class == "Ingredient":
                if target_entity.canonical_name not in GENERIC_INGREDIENTS and has_trigger:
                    confidence = max(confidence, 0.86)
                elif target_entity.canonical_name in GENERIC_INGREDIENTS:
                    confidence = min(confidence, 0.62)
        elif relation.predicate == "BelongsToRegionalCuisine":
            if source_entity.ontology_class == "Food" and target_entity.ontology_class == "RegionalCuisine" and has_trigger:
                confidence = max(confidence, 0.85)
        elif relation.predicate in {"BanquetFood", "FestivalFood", "CustomFood"}:
            if source_entity.ontology_class in {"Banquet", "SolarTermOrFestival", "FoodCustom"} and target_entity.ontology_class == "Food" and has_trigger:
                confidence = max(confidence, 0.84)

        if source_pending or target_pending:
            confidence = min(confidence, 0.79)
        if not has_trigger and relation.predicate in RELATION_TRIGGER_TERMS:
            confidence = min(confidence, 0.76)
        if len(normalized_text.strip()) < 8:
            confidence = min(confidence, 0.72)
        return round(confidence, 4)

    def _collect_chunks(self, parsed_pdf: dict[str, Any]) -> list[dict[str, Any]]:
        chunks: list[dict[str, Any]] = []
        for page in parsed_pdf.get("pages", []):
            for chunk in page.get("chunks", []):
                if chunk.get("text"):
                    chunks.append(chunk)
        return chunks

    def _convert_response(
        self,
        response: _LLMExtractionPayload,
        chunk: dict[str, Any],
    ) -> tuple[list[ExtractedEntity], list[ExtractedRelation]]:
        entities: list[ExtractedEntity] = []
        relations: list[ExtractedRelation] = []
        mention_id_map: dict[str, str] = {}

        for item in response.entities:
            mention_id = item.mention_id or stable_id(f"{chunk['chunk_id']}:{item.ontology_class}:{item.canonical_name}")
            mention_id_map[item.mention_id or mention_id] = mention_id
            evidence = item.evidence or [
                _LLMEvidence(
                    page_no=chunk["page_no"],
                    text_excerpt=truncate_text(chunk["text"], 160),
                    chunk_id=chunk["chunk_id"],
                )
            ]
            entities.append(
                ExtractedEntity(
                    mention_id=mention_id,
                    ontology_class=item.ontology_class,
                    canonical_name=item.canonical_name,
                    aliases=item.aliases,
                    properties=item.properties,
                    confidence=item.confidence,
                    evidence=[Evidence(**e.model_dump()) for e in evidence],
                    review_status="pending" if item.confidence < EXTRACTION_LOW_CONFIDENCE else "auto",
                )
            )

        for item in response.relations:
            evidence = item.evidence or [
                _LLMEvidence(
                    page_no=chunk["page_no"],
                    text_excerpt=truncate_text(chunk["text"], 160),
                    chunk_id=chunk["chunk_id"],
                )
            ]
            relations.append(
                ExtractedRelation(
                    predicate=item.predicate,
                    source_mention_id=mention_id_map.get(item.source_mention_id, item.source_mention_id),
                    target_mention_id=mention_id_map.get(item.target_mention_id, item.target_mention_id),
                    properties=item.properties,
                    confidence=item.confidence,
                    evidence=[Evidence(**e.model_dump()) for e in evidence],
                    review_status="pending" if item.confidence < EXTRACTION_LOW_CONFIDENCE else "auto",
                )
            )
        return entities, relations
