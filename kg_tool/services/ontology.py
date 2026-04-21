from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from rdflib import Graph, RDF, RDFS, OWL
from rdflib.collection import Collection
from rdflib.term import Node, URIRef

from kg_tool.models import (
    DomainRangeRule,
    ExtractionPayload,
    OntologyCatalog,
    OntologyEntity,
    OntologyProperty,
)


@dataclass(slots=True)
class ValidationSummary:
    payload: ExtractionPayload
    invalid_entities: int
    invalid_relations: int


HIGH_VALUE_CLASS_HINTS: dict[str, tuple[str, ...]] = {
    "Food": ("饭", "面", "粥", "饺", "鸭", "鱼", "鸡", "汤", "斋", "鲜", "烤鸭", "八宝饭", "腌笃鲜", "熏鱼", "白斩鸡", "罗汉斋"),
    "Person": ("先生", "女士", "侨胞", "老板", "作者", "记者"),
    "RegionalCuisine": ("风味", "菜", "沪", "川", "粤", "北京", "上海", "山东", "广东", "老北京"),
    "ProductionTechnique": ("炖", "蒸", "炸", "炒", "熏", "烤", "煮", "焖", "拌"),
    "Banquet": ("年夜饭", "宴", "团圆饭", "宴席"),
    "FoodCustom": ("年俗", "食俗", "习俗", "过年"),
    "Event": ("活动", "游行", "聚会", "开张", "过年"),
    "SolarTermOrFestival": ("春节", "除夕", "新春", "节"),
}

HIGH_VALUE_RELATIONS = (
    "BelongsToRegionalCuisine",
    "MadeFromIngredient",
    "BanquetFood",
    "CustomFood",
    "FestivalFood",
    "CreatedOrPromoted",
    "Participant",
    "DietaryObject",
    "FestivalFoodCustom",
)

HIGH_VALUE_CLASSES = (
    "Food",
    "Person",
    "RegionalCuisine",
    "Banquet",
    "FoodCustom",
    "Event",
    "ProductionTechnique",
    "Ingredient",
    "SolarTermOrFestival",
)


class OntologyService:
    def parse_catalog(self, source_path: Path) -> OntologyCatalog:
        graph = Graph()
        graph.parse(source_path)

        classes: list[OntologyEntity] = []
        object_properties: list[OntologyProperty] = []
        datatype_properties: list[OntologyProperty] = []
        labels: dict[str, str] = {}
        comments: dict[str, str] = {}

        for subject in graph.subjects(RDF.type, OWL.Class):
            local_name = self._local_name(subject)
            if not local_name:
                continue
            label = self._first_literal(graph, subject, RDFS.label)
            comment = self._first_literal(graph, subject, RDFS.comment)
            classes.append(OntologyEntity(local_name=local_name, label=label, comment=comment))
            if label:
                labels[local_name] = label
            if comment:
                comments[local_name] = comment

        for subject in graph.subjects(RDF.type, OWL.ObjectProperty):
            prop = self._build_property(graph, subject, "object")
            if prop:
                object_properties.append(prop)
                if prop.label:
                    labels[prop.local_name] = prop.label
                if prop.comment:
                    comments[prop.local_name] = prop.comment

        for subject in graph.subjects(RDF.type, OWL.DatatypeProperty):
            prop = self._build_property(graph, subject, "datatype")
            if prop:
                datatype_properties.append(prop)
                if prop.label:
                    labels[prop.local_name] = prop.label
                if prop.comment:
                    comments[prop.local_name] = prop.comment

        rules = [
            DomainRangeRule(
                property_name=prop.local_name,
                domain=prop.domain,
                range=prop.range,
                property_type=prop.property_type,
            )
            for prop in [*object_properties, *datatype_properties]
        ]

        return OntologyCatalog(
            classes=sorted(classes, key=lambda x: x.local_name),
            object_properties=sorted(object_properties, key=lambda x: x.local_name),
            datatype_properties=sorted(datatype_properties, key=lambda x: x.local_name),
            rules=rules,
            labels=labels,
            comments=comments,
            raw_source_path=str(source_path),
            raw_metadata={
                "class_count": len(classes),
                "object_property_count": len(object_properties),
                "datatype_property_count": len(datatype_properties),
            },
        )

    def summarize_for_prompt(self, catalog: OntologyCatalog, text: str, limit: int = 16) -> dict[str, list[dict[str, str]] | list[str]]:
        normalized_text = self._normalize_text(text)
        class_rows = self._candidate_rows(catalog.classes, normalized_text, kind="class")
        relation_rows = self._candidate_rows(catalog.object_properties, normalized_text, kind="object_property")
        datatype_rows = self._candidate_rows(catalog.datatype_properties, normalized_text, kind="datatype_property")

        class_rows = self._inject_high_value_classes(catalog, class_rows, normalized_text)
        relation_rows = self._inject_high_value_relations(catalog, relation_rows, normalized_text)

        selected_classes = self._select_rows(class_rows, limit=max(limit, 10))
        selected_relations = self._select_rows(relation_rows, limit=max(limit // 2, 8))
        selected_datatype = self._select_rows(datatype_rows, limit=max(limit // 2, 8))

        focus_hints = self._build_focus_hints(normalized_text, selected_classes, selected_relations)
        return {
            "candidate_classes": selected_classes,
            "candidate_relations": selected_relations,
            "candidate_datatype_properties": selected_datatype,
            "focus_hints": focus_hints,
        }

    def validate_payload(self, payload: ExtractionPayload, catalog: OntologyCatalog) -> ValidationSummary:
        class_names = {item.local_name for item in catalog.classes}
        object_props = {item.local_name: item for item in catalog.object_properties}
        datatype_props = {item.local_name: item for item in catalog.datatype_properties}
        entity_class_map = {item.mention_id: item.ontology_class for item in payload.entities}

        invalid_entities = 0
        invalid_relations = 0
        for entity in payload.entities:
            errors: list[str] = []
            if entity.ontology_class not in class_names:
                errors.append(f"本体中不存在类: {entity.ontology_class}")
            for prop_name in entity.properties:
                if prop_name not in datatype_props:
                    errors.append(f"本体中不存在数据属性: {prop_name}")
                else:
                    allowed_domains = datatype_props[prop_name].domain
                    if allowed_domains and entity.ontology_class not in allowed_domains:
                        errors.append(f"数据属性 {prop_name} 不适用于类 {entity.ontology_class}")
            entity.validation_errors = errors
            if errors:
                entity.review_status = "pending"
                invalid_entities += 1

        for relation in payload.relations:
            errors = []
            prop = object_props.get(relation.predicate)
            if prop is None:
                errors.append(f"本体中不存在对象属性: {relation.predicate}")
            src_class = entity_class_map.get(relation.source_mention_id)
            tgt_class = entity_class_map.get(relation.target_mention_id)
            if src_class is None:
                errors.append(f"缺少源实体: {relation.source_mention_id}")
            if tgt_class is None:
                errors.append(f"缺少目标实体: {relation.target_mention_id}")
            if prop and src_class and prop.domain and src_class not in prop.domain:
                errors.append(f"{relation.predicate} 的 domain 不接受 {src_class}")
            if prop and tgt_class and prop.range and tgt_class not in prop.range:
                errors.append(f"{relation.predicate} 的 range 不接受 {tgt_class}")
            relation.validation_errors = errors
            if errors:
                relation.review_status = "pending"
                invalid_relations += 1

        return ValidationSummary(
            payload=payload,
            invalid_entities=invalid_entities,
            invalid_relations=invalid_relations,
        )

    def _build_property(self, graph: Graph, subject: Node, property_type: str) -> OntologyProperty | None:
        local_name = self._local_name(subject)
        if not local_name:
            return None
        return OntologyProperty(
            local_name=local_name,
            label=self._first_literal(graph, subject, RDFS.label),
            comment=self._first_literal(graph, subject, RDFS.comment),
            domain=self._collect_targets(graph, subject, RDFS.domain),
            range=self._collect_targets(graph, subject, RDFS.range),
            property_type=property_type,
        )

    def _collect_targets(self, graph: Graph, subject: Node, predicate: URIRef) -> list[str]:
        values: list[str] = []
        for obj in graph.objects(subject, predicate):
            if isinstance(obj, URIRef):
                local_name = self._local_name(obj)
                if local_name:
                    values.append(local_name)
            else:
                union = graph.value(obj, OWL.unionOf)
                if union:
                    for item in Collection(graph, union):
                        local_name = self._local_name(item)
                        if local_name:
                            values.append(local_name)
        return sorted(set(values))

    def _local_name(self, node: Node) -> str:
        if isinstance(node, URIRef):
            value = str(node)
            if "#" in value:
                return value.split("#")[-1]
            return value.rstrip("/").split("/")[-1]
        return ""

    def _first_literal(self, graph: Graph, subject: Node, predicate: URIRef) -> str | None:
        for obj in graph.objects(subject, predicate):
            return str(obj)
        return None

    def _candidate_rows(
        self,
        items: Iterable[OntologyEntity | OntologyProperty],
        normalized_text: str,
        kind: str,
    ) -> list[tuple[int, str, str, str]]:
        rows: list[tuple[int, str, str, str]] = []
        for item in items:
            description = self._describe(item.label, item.comment)
            score = self._score(item.local_name, item.label, item.comment, normalized_text)
            if score <= 0:
                continue
            rows.append((score, kind, item.local_name, description))
        return rows

    def _score(self, local_name: str, label: str | None, comment: str | None, haystack: str) -> int:
        score = 0
        for term in {self._normalize_text(local_name), self._normalize_text(label or "")}:
            if term and term in haystack:
                score += 12
        for term in self._extract_comment_terms(comment):
            normalized_term = self._normalize_text(term)
            if normalized_term and normalized_term in haystack:
                score += 6
        if self._normalize_text(local_name) in HIGH_VALUE_CLASS_HINTS:
            score += sum(4 for token in HIGH_VALUE_CLASS_HINTS[self._normalize_text(local_name)] if token in haystack)
        return score

    def _inject_high_value_classes(
        self,
        catalog: OntologyCatalog,
        rows: list[tuple[int, str, str, str]],
        normalized_text: str,
    ) -> list[tuple[int, str, str, str]]:
        row_map = {(kind, name): (score, kind, name, description) for score, kind, name, description in rows}
        class_lookup = {item.local_name: item for item in catalog.classes}
        for class_name in HIGH_VALUE_CLASSES:
            item = class_lookup.get(class_name)
            if item is None:
                continue
            hint_score = 3
            for token in HIGH_VALUE_CLASS_HINTS.get(class_name, ()):
                if token in normalized_text:
                    hint_score += 5
            if class_name == "Person" and re.search(r"[\u4e00-\u9fff]{2,4}", normalized_text):
                hint_score += 2
            description = self._describe(item.label, item.comment)
            current = row_map.get(("class", class_name))
            if current is None or hint_score > current[0]:
                row_map[("class", class_name)] = (hint_score, "class", class_name, description)
        return list(row_map.values())

    def _inject_high_value_relations(
        self,
        catalog: OntologyCatalog,
        rows: list[tuple[int, str, str, str]],
        normalized_text: str,
    ) -> list[tuple[int, str, str, str]]:
        row_map = {(kind, name): (score, kind, name, description) for score, kind, name, description in rows}
        relation_lookup = {item.local_name: item for item in catalog.object_properties}
        relation_hints = {
            "BelongsToRegionalCuisine": ("风味", "菜系", "属于"),
            "MadeFromIngredient": ("用来做", "食材", "原料", "配料"),
            "BanquetFood": ("年夜饭", "宴", "菜品"),
            "CustomFood": ("习俗", "过年", "必吃"),
            "FestivalFood": ("春节", "除夕", "节"),
            "CreatedOrPromoted": ("发明", "创制", "推广", "准备", "做", "拿手"),
            "Participant": ("参与", "一起", "华侨华人"),
            "DietaryObject": ("准备", "吃", "年夜饭"),
            "FestivalFoodCustom": ("年俗", "过年", "春节"),
        }
        for rel_name in HIGH_VALUE_RELATIONS:
            item = relation_lookup.get(rel_name)
            if item is None:
                continue
            hint_score = 2
            for token in relation_hints.get(rel_name, ()):
                if token in normalized_text:
                    hint_score += 4
            description = self._describe(item.label, item.comment)
            current = row_map.get(("object_property", rel_name))
            if current is None or hint_score > current[0]:
                row_map[("object_property", rel_name)] = (hint_score, "object_property", rel_name, description)
        return list(row_map.values())

    def _select_rows(self, rows: list[tuple[int, str, str, str]], limit: int) -> list[dict[str, str]]:
        rows.sort(key=lambda row: (row[0], row[2]), reverse=True)
        selected: list[dict[str, str]] = []
        seen: set[str] = set()
        for _, _, local_name, description in rows:
            if local_name in seen:
                continue
            seen.add(local_name)
            selected.append({"local_name": local_name, "description": description})
            if len(selected) >= limit:
                break
        return selected

    def _build_focus_hints(
        self,
        normalized_text: str,
        classes: list[dict[str, str]],
        relations: list[dict[str, str]],
    ) -> list[str]:
        hints: list[str] = []
        class_names = {item["local_name"] for item in classes}
        relation_names = {item["local_name"] for item in relations}
        if "Food" in class_names:
            hints.append("优先识别具体菜品、主食、甜点，不要只列食材。")
        if "Person" in class_names and re.search(r"[\u4e00-\u9fff]{2,4}", normalized_text):
            hints.append("文本中可能包含人物或讲述者，请优先抽 Person。")
        if "RegionalCuisine" in class_names:
            hints.append("出现家乡风味、地域菜系时优先抽 RegionalCuisine。")
        if "BelongsToRegionalCuisine" in relation_names:
            hints.append("若菜品和地域风味同时出现，优先补 BelongsToRegionalCuisine。")
        if "MadeFromIngredient" in relation_names:
            hints.append("食材应作为 Food 的配套关系补充，而不是替代菜品主体。")
        if not hints:
            hints.append("先识别主对象，再补充配套食材与合法关系。")
        return hints

    def _extract_comment_terms(self, comment: str | None) -> list[str]:
        if not comment:
            return []
        matches = re.findall(r"如：([^。；\n]+)", comment)
        tokens: list[str] = []
        for match in matches:
            tokens.extend(part.strip("（）()、，, ") for part in re.split(r"[、，,]", match) if part.strip())
        return tokens[:20]

    def _normalize_text(self, value: str) -> str:
        return (value or "").replace("⼀", "一").replace("⻝", "食").replace("⻥", "鱼").replace("⼈", "人").lower()

    def _describe(self, label: str | None, comment: str | None) -> str:
        parts = [part for part in [label, comment] if part]
        return " | ".join(parts)
