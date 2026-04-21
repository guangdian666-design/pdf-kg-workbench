from __future__ import annotations

import textwrap

DEMO_PROVIDER_NAME = "demo_builtin"
DEMO_PDF_NAME = "demo_chinese_food.pdf"
DEMO_ONTOLOGY_NAME = "demo_chinese_food.rdf"

DEMO_PDF_BYTES = textwrap.dedent(
    """
    宫保鸡丁是川菜代表菜之一，常见别名是宫爆鸡丁。
    它主要使用鸡肉、花生和干辣椒制作，使用爆炒技艺。
    麻婆豆腐也是典型川菜，主要原料包括豆腐和牛肉末。
    宫保鸡丁和麻婆豆腐都属于川菜。
    """
).strip().encode("utf-8")

DEMO_ONTOLOGY_RDF = textwrap.dedent(
    """\
    <?xml version="1.0"?>
    <rdf:RDF xmlns="http://example.com/chinese-food#"
         xml:base="http://example.com/chinese-food"
         xmlns:owl="http://www.w3.org/2002/07/owl#"
         xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
         xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#">
        <owl:Ontology rdf:about="http://example.com/chinese-food"/>

        <owl:Class rdf:about="http://example.com/chinese-food#Food">
            <rdfs:label xml:lang="zh">食物</rdfs:label>
        </owl:Class>
        <owl:Class rdf:about="http://example.com/chinese-food#Ingredient">
            <rdfs:label xml:lang="zh">食材</rdfs:label>
        </owl:Class>
        <owl:Class rdf:about="http://example.com/chinese-food#RegionalCuisine">
            <rdfs:label xml:lang="zh">地域饮食</rdfs:label>
        </owl:Class>
        <owl:Class rdf:about="http://example.com/chinese-food#ProductionTechnique">
            <rdfs:label xml:lang="zh">制作工艺</rdfs:label>
        </owl:Class>

        <owl:ObjectProperty rdf:about="http://example.com/chinese-food#BelongsToRegionalCuisine">
            <rdfs:domain rdf:resource="http://example.com/chinese-food#Food"/>
            <rdfs:range rdf:resource="http://example.com/chinese-food#RegionalCuisine"/>
            <rdfs:label xml:lang="zh">属于地域饮食</rdfs:label>
        </owl:ObjectProperty>
        <owl:ObjectProperty rdf:about="http://example.com/chinese-food#MadeFromIngredient">
            <rdfs:domain rdf:resource="http://example.com/chinese-food#Food"/>
            <rdfs:range rdf:resource="http://example.com/chinese-food#Ingredient"/>
            <rdfs:label xml:lang="zh">用料</rdfs:label>
        </owl:ObjectProperty>
        <owl:ObjectProperty rdf:about="http://example.com/chinese-food#UsesTechnique">
            <rdfs:domain rdf:resource="http://example.com/chinese-food#Food"/>
            <rdfs:range rdf:resource="http://example.com/chinese-food#ProductionTechnique"/>
            <rdfs:label xml:lang="zh">使用技艺</rdfs:label>
        </owl:ObjectProperty>

        <owl:DatatypeProperty rdf:about="http://example.com/chinese-food#Alias">
            <rdfs:domain rdf:resource="http://example.com/chinese-food#Food"/>
            <rdfs:label xml:lang="zh">别名</rdfs:label>
        </owl:DatatypeProperty>
        <owl:DatatypeProperty rdf:about="http://example.com/chinese-food#FlavorProfile">
            <rdfs:domain rdf:resource="http://example.com/chinese-food#Food"/>
            <rdfs:label xml:lang="zh">风味</rdfs:label>
        </owl:DatatypeProperty>
        <owl:DatatypeProperty rdf:about="http://example.com/chinese-food#Name">
            <rdfs:label xml:lang="zh">名称</rdfs:label>
        </owl:DatatypeProperty>
    </rdf:RDF>
    """
).encode("utf-8")
