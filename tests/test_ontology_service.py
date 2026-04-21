from __future__ import annotations

from pathlib import Path

from kg_tool.services.ontology import OntologyService


def test_parse_sample_ontology_counts() -> None:
    path = Path("/Users/guangdian/Documents/项目/国家图书管/故事线/中餐知识库本体.rdf")
    service = OntologyService()
    catalog = service.parse_catalog(path)

    assert len(catalog.classes) == 14
    assert len(catalog.object_properties) == 20
    assert len(catalog.datatype_properties) == 41
