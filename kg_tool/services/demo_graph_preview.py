from __future__ import annotations

from collections import defaultdict
from typing import Any

from kg_tool.models import (
    DemoGraphDocument,
    DemoGraphNode,
    DemoGraphPreview,
    DemoGraphRelationship,
    ExtractionPayload,
    FusionCluster,
)


class DemoGraphPreviewService:
    def build(
        self,
        task_id: str,
        pdf_name: str,
        clusters: list[FusionCluster],
        extraction_payload: ExtractionPayload,
        mention_to_entity_key: dict[str, str],
    ) -> DemoGraphPreview:
        approved_clusters = [
            cluster
            for cluster in clusters
            if cluster.review_status in {"auto_merged", "approved", "kept_separate"}
        ]
        nodes = [
            DemoGraphNode(
                entity_key=cluster.canonical_entity.entity_key,
                labels=["Entity", cluster.canonical_entity.ontology_class],
                name=cluster.canonical_entity.canonical_name,
                properties=cluster.canonical_entity.properties,
                source_docs=cluster.canonical_entity.source_docs,
            )
            for cluster in approved_clusters
        ]
        node_keys = {node.entity_key for node in nodes}
        relationships = [
            relation
            for relation in self._build_relationships(extraction_payload, mention_to_entity_key)
            if relation.source_entity_key in node_keys and relation.target_entity_key in node_keys
        ]
        documents = [DemoGraphDocument(doc_key=task_id, name=pdf_name, task_id=task_id)]
        pending_count = sum(1 for cluster in clusters if cluster.review_status == "pending_review")
        return DemoGraphPreview(
            nodes=nodes,
            relationships=relationships,
            documents=documents,
            summary={
                "node_count": len(nodes),
                "relationship_count": len(relationships),
                "document_count": len(documents),
                "pending_fusion_clusters": pending_count,
                "graph_target": "demo_preview",
            },
        )

    def _build_relationships(
        self,
        payload: ExtractionPayload,
        mention_to_entity_key: dict[str, str],
    ) -> list[DemoGraphRelationship]:
        grouped: dict[tuple[str, str, str], dict[str, Any]] = defaultdict(
            lambda: {"pages": set(), "evidence": [], "confidence": 0.0}
        )
        for relation in payload.relations:
            if relation.review_status not in {"auto", "confirmed"}:
                continue
            source_key = mention_to_entity_key.get(relation.source_mention_id)
            target_key = mention_to_entity_key.get(relation.target_mention_id)
            if not source_key or not target_key:
                continue
            key = (source_key, relation.predicate, target_key)
            grouped[key]["confidence"] = max(grouped[key]["confidence"], relation.confidence)
            grouped[key]["pages"].update(evidence.page_no for evidence in relation.evidence)
            grouped[key]["evidence"].extend(
                evidence.model_dump(mode="json")
                for evidence in relation.evidence
            )
        return [
            DemoGraphRelationship(
                type=predicate,
                source_entity_key=source_key,
                target_entity_key=target_key,
                confidence=data["confidence"],
                source_pages=sorted(data["pages"]),
                evidence_json=data["evidence"],
            )
            for (source_key, predicate, target_key), data in grouped.items()
        ]
