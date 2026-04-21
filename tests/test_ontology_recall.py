from __future__ import annotations

from pathlib import Path

from kg_tool.services.ontology import OntologyService


def test_high_value_recall_for_new_year_eve_food_text() -> None:
    service = OntologyService()
    catalog = service.parse_catalog(Path("/Users/guangdian/Documents/项目/国家图书管/故事线/中餐知识库本体.rdf"))
    subset = service.summarize_for_prompt(
        catalog,
        "卢威在美国做一桌上海风味年夜饭，准备腌笃鲜和八宝饭。",
    )
    class_names = {item["local_name"] for item in subset["candidate_classes"]}
    relation_names = {item["local_name"] for item in subset["candidate_relations"]}
    assert "Food" in class_names
    assert "Person" in class_names
    assert "RegionalCuisine" in class_names
    assert "MadeFromIngredient" in relation_names
    assert "BelongsToRegionalCuisine" in relation_names
    assert "CreatedOrPromoted" in relation_names

