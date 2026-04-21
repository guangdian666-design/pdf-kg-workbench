from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from kg_tool.constants import APP_NAME, STAGE_LABELS, STAGES
from kg_tool.models import ExtractedEntity, ExtractedRelation, FusionCluster, StageRecord, TaskRecord
from kg_tool.runtime_capabilities import RuntimeCapabilities


def init_page(title: str) -> None:
    st.set_page_config(page_title=f"{title} - {APP_NAME}", page_icon="📄", layout="wide")
    st.title(title)
    st.caption(APP_NAME)


def render_stage_overview(stages: list[StageRecord]) -> None:
    if not stages:
        st.info("还没有阶段记录。")
        return
    cols = st.columns(len(STAGES))
    stage_map = {stage.stage_name: stage for stage in stages}
    for idx, stage_name in enumerate(STAGES):
        stage = stage_map.get(stage_name)
        with cols[idx]:
            st.markdown(f"**{STAGE_LABELS[stage_name]}**")
            if stage is None:
                st.caption("未开始")
                continue
            status_text = {
                "pending": "待运行",
                "running": "运行中",
                "completed": "已完成",
                "failed": "失败",
            }.get(stage.status, stage.status)
            st.write(status_text)
            if stage.started_at:
                st.caption(f"开始: {stage.started_at}")
            if stage.finished_at:
                st.caption(f"结束: {stage.finished_at}")
            elif stage.status == "running" and stage.started_at:
                st.caption("结束: 进行中")
            if stage.duration_ms is not None:
                st.caption(f"{stage.duration_ms} ms")
            if stage.item_count is not None:
                st.caption(f"条目: {stage.item_count}")
            if stage.warning_count:
                st.caption(f"待审: {stage.warning_count}")


def latest_task_run_started_at(stages: list[StageRecord]) -> str | None:
    started_at_values = [stage.started_at for stage in stages if stage.started_at]
    if not started_at_values:
        return None
    return max(started_at_values)


def task_select_label(task: TaskRecord, stages: list[StageRecord]) -> str:
    latest_started_at = latest_task_run_started_at(stages)
    latest_started_text = latest_started_at or "未运行"
    return f"{task.title} | 最近运行: {latest_started_text} | {task.task_id[:8]}"


def task_table_frame(tasks: list[TaskRecord]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "task_id": task.task_id,
                "标题": task.title,
                "PDF": task.pdf_name,
                "本体": task.ontology_name,
                "模型配置": task.provider_name,
                "模式": "Demo" if task.mode == "demo" else "Runtime",
                "状态": task.status,
                "可运行": "是" if task.run_ready else "否",
                "当前阶段": STAGE_LABELS.get(task.current_stage or "", task.current_stage or "-"),
                "待审": task.review_summary.get("pending_count", 0),
                "更新时间": task.updated_at,
            }
            for task in tasks
        ]
    )


def artifact_download(path: Path, label: str) -> None:
    if not path.exists():
        st.caption("文件不存在")
        return
    st.download_button(
        label=label,
        data=path.read_bytes(),
        file_name=path.name,
        mime="application/json",
        key=f"dl-{path}",
    )


def resolve_page_image_path(artifacts_dir: Path, page_data: dict[str, Any]) -> Path | None:
    for item in page_data.get("images", []):
        if item.get("type") != "page_image":
            continue
        raw_path = item.get("path")
        if not raw_path:
            continue
        image_path = artifacts_dir / raw_path
        if image_path.exists():
            return image_path
    return None


def editable_entity_frame(entities: list[ExtractedEntity]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "mention_id": entity.mention_id,
                "review_status": entity.review_status,
                "ontology_class": entity.ontology_class,
                "canonical_name": entity.canonical_name,
                "aliases": " | ".join(entity.aliases),
                "properties_json": str(entity.properties),
                "confidence": entity.confidence,
                "validation_errors": " | ".join(entity.validation_errors),
            }
            for entity in entities
        ]
    )


def editable_relation_frame(relations: list[ExtractedRelation]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "subject_key": f"{relation.source_mention_id}-{relation.predicate}-{relation.target_mention_id}",
                "review_status": relation.review_status,
                "predicate": relation.predicate,
                "source_mention_id": relation.source_mention_id,
                "target_mention_id": relation.target_mention_id,
                "properties_json": str(relation.properties),
                "confidence": relation.confidence,
                "validation_errors": " | ".join(relation.validation_errors),
            }
            for relation in relations
        ]
    )


def render_fusion_cluster(cluster: FusionCluster) -> None:
    st.markdown(f"**{cluster.cluster_id}**")
    st.caption(
        f"{cluster.canonical_entity.ontology_class} | 置信度 {cluster.confidence:.2f} | 状态 {cluster.review_status}"
    )
    left, right = st.columns(2)
    if cluster.members:
        first = cluster.members[0]
        with left:
            st.write({"name": first.canonical_name, "aliases": first.aliases, "properties": first.properties})
            for evidence in first.evidence[:3]:
                st.caption(f"p{evidence.page_no} {evidence.text_excerpt}")
    if len(cluster.members) > 1:
        second = cluster.members[1]
        with right:
            st.write({"name": second.canonical_name, "aliases": second.aliases, "properties": second.properties})
            for evidence in second.evidence[:3]:
                st.caption(f"p{evidence.page_no} {evidence.text_excerpt}")
    elif cluster.members:
        with right:
            st.write({"canonical_entity": cluster.canonical_entity.canonical_name, "entity_key": cluster.canonical_entity.entity_key})


def stage_metrics_panel(metrics: dict[str, Any]) -> None:
    if not metrics:
        st.info("暂无阶段指标。")
        return
    st.json(metrics, expanded=False)


def render_capability_cards(capabilities: RuntimeCapabilities) -> None:
    cols = st.columns(5)
    cols[0].metric("PDF解析能力", capabilities.pdf_engine)
    cols[1].metric("OCR能力", "可用" if capabilities.ocr_ready else "未启用")
    cols[2].metric("抽取模型能力", "可用" if capabilities.llm_ready else "不可用")
    cols[3].metric("融合引擎能力", capabilities.fusion_engine)
    cols[4].metric("Aura能力", "可用" if capabilities.neo4j_ready else "待配置")

    if capabilities.issues:
        with st.expander("系统能力说明", expanded=True):
            for issue in capabilities.issues:
                st.caption(f"- {issue}")
