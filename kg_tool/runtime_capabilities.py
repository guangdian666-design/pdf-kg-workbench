from __future__ import annotations

import importlib
import importlib.util
import os
from typing import Literal

from pydantic import BaseModel, Field


class RuntimeCapabilities(BaseModel):
    streamlit_ready: bool
    ontology_ready: bool
    pdf_engine: Literal["docling", "pypdf", "unavailable"]
    ocr_ready: bool
    llm_ready: bool
    fusion_engine: Literal["splink", "heuristic", "unavailable"]
    neo4j_ready: bool
    issues: list[str] = Field(default_factory=list)


def _module_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def detect_runtime_capabilities() -> RuntimeCapabilities:
    issues: list[str] = []

    streamlit_ready = _module_available("streamlit")
    ontology_ready = _module_available("rdflib")
    pypdf_ready = _module_available("pypdf")
    docling_ready = _module_available("docling")
    rapidocr_ready = _module_available("rapidocr_onnxruntime")
    openai_ready = _module_available("openai")
    instructor_ready = _module_available("instructor")
    neo4j_pkg_ready = _module_available("neo4j")

    pdf_engine: Literal["docling", "pypdf", "unavailable"]
    if docling_ready:
        pdf_engine = "docling"
    elif pypdf_ready:
        pdf_engine = "pypdf"
        issues.append("未检测到 docling，PDF 解析将降级为 pypdf，仅保证文本型 PDF。")
    else:
        pdf_engine = "unavailable"
        issues.append("未检测到可用 PDF 解析依赖。")

    ocr_ready = docling_ready and rapidocr_ready
    if docling_ready and not rapidocr_ready:
        issues.append("未检测到 RapidOCR，扫描版 OCR 可能不可用。")

    llm_ready = openai_ready
    if openai_ready and not instructor_ready:
        issues.append("未检测到 instructor，将只走普通 JSON completion。")
    elif not openai_ready:
        issues.append("未检测到 openai SDK，抽取能力不可用。")

    fusion_engine: Literal["splink", "heuristic", "unavailable"]
    splink_mode, splink_issue = detect_splink_mode()
    if splink_mode == "supported":
        fusion_engine = "splink"
    elif _module_available("rapidfuzz"):
        fusion_engine = "heuristic"
        if splink_issue:
            issues.append(splink_issue)
    else:
        fusion_engine = "unavailable"
        issues.append("未检测到 rapidfuzz，消歧融合不可用。")

    neo4j_env_ready = all(
        [
            os.getenv("NEO4J_URI"),
            os.getenv("NEO4J_USERNAME"),
            os.getenv("NEO4J_PASSWORD"),
            os.getenv("NEO4J_DATABASE"),
        ]
    )
    neo4j_ready = neo4j_pkg_ready and neo4j_env_ready
    if neo4j_pkg_ready and not neo4j_env_ready:
        issues.append("Neo4j Aura 环境变量未配置完整。")
    elif not neo4j_pkg_ready:
        issues.append("未检测到 neo4j 驱动，入图能力不可用。")

    return RuntimeCapabilities(
        streamlit_ready=streamlit_ready,
        ontology_ready=ontology_ready,
        pdf_engine=pdf_engine,
        ocr_ready=ocr_ready,
        llm_ready=llm_ready,
        fusion_engine=fusion_engine,
        neo4j_ready=neo4j_ready,
        issues=issues,
    )


def detect_splink_mode() -> tuple[Literal["supported", "fallback"], str | None]:
    if not _module_available("splink"):
        return "fallback", "未检测到 splink，将使用启发式融合。"
    try:
        splink = importlib.import_module("splink")
    except Exception as exc:
        return "fallback", f"splink 导入失败，将使用启发式融合：{exc}"

    if all(hasattr(splink, name) for name in ("DuckDBAPI", "Linker", "SettingsCreator", "block_on")):
        return "supported", None
    return "fallback", "当前 splink 版本接口与适配层不匹配，将使用启发式融合。"
