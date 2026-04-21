from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class ProviderConfig(BaseModel):
    name: str
    base_url: str
    api_key: str
    model: str
    extra_headers: dict[str, str] = Field(default_factory=dict)
    temperature: float = 0.0
    max_tokens: int = 3000
    timeout_s: int = 120
    created_at: datetime | None = None
    updated_at: datetime | None = None


class ProviderTestResult(BaseModel):
    ok: bool
    message: str
    raw_text: str | None = None


class PromptTemplateConfig(BaseModel):
    system_prompt_template: str
    user_prompt_template: str
    version: str
    updated_at: str | None = None
    source: Literal["builtin_default", "global_default", "task_override"] = "builtin_default"


class OntologyEntity(BaseModel):
    local_name: str
    label: str | None = None
    comment: str | None = None


class OntologyProperty(BaseModel):
    local_name: str
    label: str | None = None
    comment: str | None = None
    domain: list[str] = Field(default_factory=list)
    range: list[str] = Field(default_factory=list)
    property_type: Literal["object", "datatype"] = "object"


class DomainRangeRule(BaseModel):
    property_name: str
    domain: list[str] = Field(default_factory=list)
    range: list[str] = Field(default_factory=list)
    property_type: Literal["object", "datatype"]


class OntologyCatalog(BaseModel):
    classes: list[OntologyEntity] = Field(default_factory=list)
    object_properties: list[OntologyProperty] = Field(default_factory=list)
    datatype_properties: list[OntologyProperty] = Field(default_factory=list)
    rules: list[DomainRangeRule] = Field(default_factory=list)
    labels: dict[str, str] = Field(default_factory=dict)
    comments: dict[str, str] = Field(default_factory=dict)
    raw_source_path: str
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


class Evidence(BaseModel):
    page_no: int
    text_excerpt: str
    chunk_id: str


class ExtractedEntity(BaseModel):
    mention_id: str
    ontology_class: str
    canonical_name: str
    aliases: list[str] = Field(default_factory=list)
    properties: dict[str, Any] = Field(default_factory=dict)
    confidence: float = 0.0
    evidence: list[Evidence] = Field(default_factory=list)
    review_status: Literal["auto", "pending", "confirmed", "rejected"] = "auto"
    validation_errors: list[str] = Field(default_factory=list)


class ExtractedRelation(BaseModel):
    predicate: str
    source_mention_id: str
    target_mention_id: str
    properties: dict[str, Any] = Field(default_factory=dict)
    confidence: float = 0.0
    evidence: list[Evidence] = Field(default_factory=list)
    review_status: Literal["auto", "pending", "confirmed", "rejected"] = "auto"
    validation_errors: list[str] = Field(default_factory=list)


class ExtractionPayload(BaseModel):
    entities: list[ExtractedEntity] = Field(default_factory=list)
    relations: list[ExtractedRelation] = Field(default_factory=list)
    stage_metrics: dict[str, Any] = Field(default_factory=dict)


class FusionMember(BaseModel):
    mention_id: str
    canonical_name: str
    aliases: list[str] = Field(default_factory=list)
    properties: dict[str, Any] = Field(default_factory=dict)
    confidence: float = 0.0
    evidence: list[Evidence] = Field(default_factory=list)
    source_doc_name: str | None = None


class CanonicalEntity(BaseModel):
    entity_key: str
    ontology_class: str
    canonical_name: str
    aliases: list[str] = Field(default_factory=list)
    properties: dict[str, Any] = Field(default_factory=dict)
    source_docs: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)


class FusionCluster(BaseModel):
    cluster_id: str
    canonical_entity: CanonicalEntity
    members: list[FusionMember] = Field(default_factory=list)
    confidence: float = 0.0
    review_status: Literal["auto_merged", "pending_review", "kept_separate", "approved", "rejected"] = "kept_separate"


class GraphRelation(BaseModel):
    predicate: str
    source_entity_key: str
    target_entity_key: str
    confidence: float = 0.0
    source_pages: list[int] = Field(default_factory=list)
    evidence_json: list[dict[str, Any]] = Field(default_factory=list)


class GraphWriteResult(BaseModel):
    nodes_merged: int = 0
    rels_merged: int = 0
    errors: list[str] = Field(default_factory=list)
    aura_database: str
    write_time: str


class DemoGraphNode(BaseModel):
    entity_key: str
    labels: list[str] = Field(default_factory=list)
    name: str
    properties: dict[str, Any] = Field(default_factory=dict)
    source_docs: list[str] = Field(default_factory=list)


class DemoGraphRelationship(BaseModel):
    type: str
    source_entity_key: str
    target_entity_key: str
    confidence: float = 0.0
    source_pages: list[int] = Field(default_factory=list)
    evidence_json: list[dict[str, Any]] = Field(default_factory=list)


class DemoGraphDocument(BaseModel):
    doc_key: str
    name: str
    task_id: str


class DemoGraphPreview(BaseModel):
    nodes: list[DemoGraphNode] = Field(default_factory=list)
    relationships: list[DemoGraphRelationship] = Field(default_factory=list)
    documents: list[DemoGraphDocument] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)


class TaskRecord(BaseModel):
    task_id: str
    title: str
    pdf_name: str
    ontology_name: str
    provider_name: str
    mode: Literal["runtime", "demo"] = "runtime"
    status: str
    current_stage: str | None = None
    created_at: str
    updated_at: str
    last_error: str | None = None
    task_dir: str
    review_summary: dict[str, Any] = Field(default_factory=dict)
    run_ready: bool = False


class StageRecord(BaseModel):
    task_id: str
    stage_name: str
    status: str
    started_at: str | None = None
    finished_at: str | None = None
    duration_ms: int | None = None
    item_count: int | None = None
    warning_count: int | None = None
    error_message: str | None = None
    artifact_path: str | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
