from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import pandas as pd
from rapidfuzz import fuzz

from kg_tool.constants import FUSION_AUTO_THRESHOLD, FUSION_REVIEW_THRESHOLD
from kg_tool.models import (
    CanonicalEntity,
    ExtractionPayload,
    FusionCluster,
    FusionMember,
)
from kg_tool.runtime_capabilities import detect_splink_mode
from kg_tool.utils import fingerprint_properties, normalize_text, sha1_text


@dataclass(slots=True)
class FusionResult:
    clusters: list[FusionCluster]
    mention_to_entity_key: dict[str, str]
    metrics: dict[str, Any]


class FusionService:
    def fuse(self, payload: ExtractionPayload, source_doc_name: str) -> FusionResult:
        entities = [
            entity
            for entity in payload.entities
            if entity.review_status in {"auto", "confirmed"}
        ]
        buckets: dict[str, list[Any]] = defaultdict(list)
        for entity in entities:
            buckets[entity.ontology_class].append(entity)

        all_clusters: list[FusionCluster] = []
        mention_to_entity_key: dict[str, str] = {}
        metrics = {"bucket_count": len(buckets), "cluster_count": 0, "pending_review_count": 0}
        metrics["fusion_engine"] = "heuristic"

        for ontology_class, bucket in buckets.items():
            pair_probs, engine_name = self._predict_probabilities(bucket, source_doc_name)
            metrics["fusion_engine"] = engine_name
            groups = self._connected_groups(bucket, pair_probs)
            for idx, members in enumerate(groups, start=1):
                confidence = max(
                    [pair_probs.get(tuple(sorted((a.mention_id, b.mention_id))), 0.0) for a in members for b in members if a.mention_id != b.mention_id]
                    or [max((m.confidence for m in members), default=0.0)]
                )
                review_status = self._review_status(confidence, len(members))
                canonical = self._build_canonical_entity(ontology_class, members, source_doc_name)
                cluster = FusionCluster(
                    cluster_id=f"{ontology_class}-{idx}",
                    canonical_entity=canonical,
                    members=[
                        FusionMember(
                            mention_id=member.mention_id,
                            canonical_name=member.canonical_name,
                            aliases=member.aliases,
                            properties=member.properties,
                            confidence=member.confidence,
                            evidence=member.evidence,
                            source_doc_name=source_doc_name,
                        )
                        for member in members
                    ],
                    confidence=confidence,
                    review_status=review_status,
                )
                if review_status == "pending_review":
                    metrics["pending_review_count"] += 1
                all_clusters.append(cluster)
                for member in members:
                    mention_to_entity_key[member.mention_id] = canonical.entity_key

        metrics["cluster_count"] = len(all_clusters)
        return FusionResult(
            clusters=all_clusters,
            mention_to_entity_key=mention_to_entity_key,
            metrics=metrics,
        )

    def _predict_probabilities(
        self,
        entities: list[Any],
        source_doc_name: str,
    ) -> tuple[dict[tuple[str, str], float], str]:
        probabilities: dict[tuple[str, str], float] = {}
        if len(entities) < 2:
            return probabilities, "heuristic"

        frame = pd.DataFrame(
            [
                {
                    "mention_id": entity.mention_id,
                    "canonical_name_norm": normalize_text(entity.canonical_name),
                    "aliases_joined": " ".join(sorted(normalize_text(alias) for alias in entity.aliases)),
                    "key_properties_fingerprint": fingerprint_properties(entity.properties),
                    "context_terms": " ".join(
                        normalize_text(ev.text_excerpt)[:80] for ev in entity.evidence
                    ),
                    "source_doc_name": source_doc_name,
                }
                for entity in entities
            ]
        )

        splink_mode, _ = detect_splink_mode()
        if splink_mode == "supported":
            try:
                probabilities = self._predict_with_splink(frame)
                return probabilities, "splink"
            except Exception:
                probabilities = {}

        if probabilities:
            return probabilities, "splink"

        for i, left in enumerate(entities):
            for right in entities[i + 1 :]:
                score = self._heuristic_probability(left, right)
                probabilities[tuple(sorted((left.mention_id, right.mention_id)))] = score
        return probabilities, "heuristic"

    def _predict_with_splink(self, frame: pd.DataFrame) -> dict[tuple[str, str], float]:
        from splink import DuckDBAPI, Linker, SettingsCreator, block_on
        import splink.comparison_library as cl

        db_api = DuckDBAPI()
        settings = SettingsCreator(
            link_type="dedupe_only",
            comparisons=[
                cl.NameComparison("canonical_name_norm"),
                cl.JaroWinklerAtThresholds("aliases_joined", [0.92, 0.8]),
                cl.JaroWinklerAtThresholds("key_properties_fingerprint", [0.95, 0.85]),
                cl.JaroWinklerAtThresholds("context_terms", [0.92, 0.8]),
                cl.ExactMatch("source_doc_name").configure(term_frequency_adjustments=True),
            ],
            blocking_rules_to_generate_predictions=[
                block_on("substr(canonical_name_norm,1,1)"),
            ],
        )
        linker = Linker(frame, settings, db_api=db_api)
        predictions = linker.inference.deterministic_link()
        pdf = predictions.as_pandas_dataframe()
        result: dict[tuple[str, str], float] = {}
        if pdf.empty:
            return result
        left_id_col = next((col for col in pdf.columns if col.endswith("_l") and "mention_id" in col), "mention_id_l")
        right_id_col = next((col for col in pdf.columns if col.endswith("_r") and "mention_id" in col), "mention_id_r")
        prob_col = "match_probability" if "match_probability" in pdf.columns else None
        for row in pdf.to_dict("records"):
            left_id = row[left_id_col]
            right_id = row[right_id_col]
            probability = float(row.get(prob_col, 0.85))
            result[tuple(sorted((left_id, right_id)))] = probability
        return result

    def _heuristic_probability(self, left: Any, right: Any) -> float:
        if left.ontology_class != right.ontology_class:
            return 0.0
        name_score = fuzz.WRatio(normalize_text(left.canonical_name), normalize_text(right.canonical_name)) / 100
        alias_score = fuzz.WRatio(
            " ".join(sorted(normalize_text(alias) for alias in left.aliases)),
            " ".join(sorted(normalize_text(alias) for alias in right.aliases)),
        ) / 100
        prop_score = fuzz.WRatio(
            fingerprint_properties(left.properties),
            fingerprint_properties(right.properties),
        ) / 100
        context_score = fuzz.WRatio(
            " ".join(normalize_text(ev.text_excerpt) for ev in left.evidence),
            " ".join(normalize_text(ev.text_excerpt) for ev in right.evidence),
        ) / 100
        return round(name_score * 0.45 + alias_score * 0.15 + prop_score * 0.25 + context_score * 0.15, 4)

    def _connected_groups(self, entities: list[Any], pair_probs: dict[tuple[str, str], float]) -> list[list[Any]]:
        graph: dict[str, set[str]] = {entity.mention_id: {entity.mention_id} for entity in entities}
        for (left_id, right_id), probability in pair_probs.items():
            if probability >= FUSION_REVIEW_THRESHOLD:
                graph.setdefault(left_id, {left_id}).add(right_id)
                graph.setdefault(right_id, {right_id}).add(left_id)

        entity_map = {entity.mention_id: entity for entity in entities}
        visited: set[str] = set()
        groups: list[list[Any]] = []
        for mention_id in graph:
            if mention_id in visited:
                continue
            stack = [mention_id]
            group: list[Any] = []
            while stack:
                current = stack.pop()
                if current in visited:
                    continue
                visited.add(current)
                group.append(entity_map[current])
                stack.extend(graph.get(current, set()) - visited)
            groups.append(group)
        return groups

    def _review_status(self, confidence: float, member_count: int) -> str:
        if member_count == 1:
            return "kept_separate"
        if confidence >= FUSION_AUTO_THRESHOLD:
            return "auto_merged"
        if confidence >= FUSION_REVIEW_THRESHOLD:
            return "pending_review"
        return "kept_separate"

    def _build_canonical_entity(self, ontology_class: str, members: list[Any], source_doc_name: str) -> CanonicalEntity:
        leader = sorted(members, key=lambda item: (item.confidence, len(item.evidence)), reverse=True)[0]
        aliases = sorted({alias for member in members for alias in member.aliases if alias})
        merged_properties: dict[str, Any] = {}
        for member in members:
            for key, value in member.properties.items():
                merged_properties.setdefault(key, value)
        evidence = []
        for member in members:
            evidence.extend(member.evidence)
        entity_key = sha1_text(f"{ontology_class}:{normalize_text(leader.canonical_name)}:{fingerprint_properties(merged_properties)}")[:16]
        return CanonicalEntity(
            entity_key=entity_key,
            ontology_class=ontology_class,
            canonical_name=leader.canonical_name,
            aliases=aliases,
            properties=merged_properties,
            source_docs=[source_doc_name],
            evidence=evidence,
        )

    def singleton_cluster(self, member: Any, source_doc_name: str, cluster_id: str) -> FusionCluster:
        canonical = self._build_canonical_entity(member.ontology_class, [member], source_doc_name)
        return FusionCluster(
            cluster_id=cluster_id,
            canonical_entity=canonical,
            members=[
                FusionMember(
                    mention_id=member.mention_id,
                    canonical_name=member.canonical_name,
                    aliases=member.aliases,
                    properties=member.properties,
                    confidence=member.confidence,
                    evidence=member.evidence,
                    source_doc_name=source_doc_name,
                )
            ],
            confidence=member.confidence,
            review_status="kept_separate",
        )
