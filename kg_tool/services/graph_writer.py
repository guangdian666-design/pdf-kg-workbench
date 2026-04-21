from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

from neo4j import GraphDatabase

from kg_tool.models import ExtractionPayload, FusionCluster, GraphRelation, GraphWriteResult
from kg_tool.utils import safe_label, utcnow_iso


class GraphWriterService:
    def __init__(self, uri: str, username: str, password: str, database: str):
        self.uri = uri
        self.username = username
        self.password = password
        self.database = database

    def verify_connectivity(self) -> None:
        driver = GraphDatabase.driver(self.uri, auth=(self.username, self.password))
        try:
            driver.verify_connectivity()
        finally:
            driver.close()

    def write(
        self,
        task_id: str,
        pdf_name: str,
        clusters: list[FusionCluster],
        extraction_payload: ExtractionPayload,
        mention_to_entity_key: dict[str, str],
    ) -> GraphWriteResult:
        driver = GraphDatabase.driver(self.uri, auth=(self.username, self.password))
        now = utcnow_iso()
        errors: list[str] = []

        approved_clusters = [
            cluster
            for cluster in clusters
            if cluster.review_status in {"auto_merged", "approved", "kept_separate"}
        ]
        relations = self._build_graph_relations(extraction_payload, mention_to_entity_key)
        if not approved_clusters:
            return GraphWriteResult(
                nodes_merged=0,
                rels_merged=0,
                errors=["没有可写入 Aura 的已确认实体。"],
                aura_database=self.database,
                write_time=now,
            )

        try:
            with driver.session(database=self.database) as session:
                session.execute_write(self._upsert_document, task_id, pdf_name, now)
                node_count = 0
                rel_count = 0
                for cluster in approved_clusters:
                    session.execute_write(self._upsert_entity, cluster, task_id, pdf_name, now)
                    node_count += 1
                for rel in relations:
                    session.execute_write(self._upsert_relation, rel, now)
                    rel_count += 1
        except Exception as exc:
            errors.append(str(exc))
            node_count = 0
            rel_count = 0
        finally:
            driver.close()

        return GraphWriteResult(
            nodes_merged=node_count,
            rels_merged=rel_count,
            errors=errors,
            aura_database=self.database,
            write_time=now,
        )

    @staticmethod
    def _upsert_document(tx, task_id: str, pdf_name: str, now: str) -> None:
        tx.run(
            """
            MERGE (d:Document {doc_key: $doc_key})
            SET d.name = $name,
                d.task_id = $task_id,
                d.updated_at = $updated_at
            """,
            doc_key=task_id,
            name=pdf_name,
            task_id=task_id,
            updated_at=now,
        )

    @staticmethod
    def _upsert_entity(tx, cluster: FusionCluster, task_id: str, pdf_name: str, now: str) -> None:
        label = safe_label(cluster.canonical_entity.ontology_class)
        query = f"""
        MERGE (e:Entity:`{label}` {{entity_key: $entity_key}})
        SET e.name = $name,
            e.aliases = $aliases,
            e.properties_json = $properties_json,
            e.source_docs = $source_docs,
            e.updated_at = $updated_at
        WITH e
        MATCH (d:Document {{doc_key: $doc_key}})
        MERGE (e)-[m:MENTIONED_IN]->(d)
        SET m.source_pages = $source_pages,
            m.evidence_json = $evidence_json,
            m.updated_at = $updated_at
        """
        tx.run(
            query,
            entity_key=cluster.canonical_entity.entity_key,
            name=cluster.canonical_entity.canonical_name,
            aliases=cluster.canonical_entity.aliases,
            properties_json=json.dumps(cluster.canonical_entity.properties, ensure_ascii=False),
            source_docs=cluster.canonical_entity.source_docs,
            updated_at=now,
            doc_key=task_id,
            source_pages=sorted({e.page_no for e in cluster.canonical_entity.evidence}),
            evidence_json=json.dumps(
                [e.model_dump(mode="json") for e in cluster.canonical_entity.evidence],
                ensure_ascii=False,
            ),
        )

    @staticmethod
    def _upsert_relation(tx, relation: GraphRelation, now: str) -> None:
        rel_type = safe_label(relation.predicate)
        query = f"""
        MATCH (s:Entity {{entity_key: $source_entity_key}})
        MATCH (t:Entity {{entity_key: $target_entity_key}})
        MERGE (s)-[r:`{rel_type}`]->(t)
        SET r.confidence = $confidence,
            r.source_pages = $source_pages,
            r.evidence_json = $evidence_json,
            r.updated_at = $updated_at
        """
        tx.run(
            query,
            source_entity_key=relation.source_entity_key,
            target_entity_key=relation.target_entity_key,
            confidence=relation.confidence,
            source_pages=relation.source_pages,
            evidence_json=json.dumps(relation.evidence_json, ensure_ascii=False),
            updated_at=now,
        )

    def _build_graph_relations(
        self,
        payload: ExtractionPayload,
        mention_to_entity_key: dict[str, str],
    ) -> list[GraphRelation]:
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
            grouped[key]["pages"].update(e.page_no for e in relation.evidence)
            grouped[key]["evidence"].extend(e.model_dump(mode="json") for e in relation.evidence)

        return [
            GraphRelation(
                predicate=predicate,
                source_entity_key=source_key,
                target_entity_key=target_key,
                confidence=data["confidence"],
                source_pages=sorted(data["pages"]),
                evidence_json=data["evidence"],
            )
            for (source_key, predicate, target_key), data in grouped.items()
        ]
