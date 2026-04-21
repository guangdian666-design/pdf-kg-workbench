from __future__ import annotations

import pandas as pd
import streamlit as st

from kg_tool.bootstrap import get_db, get_pipeline
from kg_tool.models import ExtractionPayload, FusionCluster
from kg_tool.ui import (
    artifact_download,
    editable_entity_frame,
    editable_relation_frame,
    init_page,
    resolve_page_image_path,
    render_capability_cards,
    render_fusion_cluster,
    render_stage_overview,
    stage_metrics_panel,
    task_select_label,
)
from kg_tool.utils import load_json

db = get_db()
pipeline = get_pipeline()
pipeline.reconcile_running_tasks()
capabilities = pipeline.get_runtime_capabilities()

init_page("任务详情")

tasks = db.list_tasks()
task_map = {task.task_id: task for task in tasks}
task_stage_map = {task.task_id: db.list_stage_records(task.task_id) for task in tasks}
task_ids = [task.task_id for task in tasks]
default_task = st.session_state.get("selected_task_id")
task_id = st.selectbox(
    "任务",
    options=task_ids,
    index=task_ids.index(default_task) if default_task in task_ids else 0,
    format_func=lambda current_task_id: task_select_label(task_map[current_task_id], task_stage_map[current_task_id]),
) if task_ids else None

if not task_id:
    st.info("还没有任务，请先在任务中心创建。")
    st.stop()

task = db.get_task(task_id)
st.session_state["selected_task_id"] = task_id
assert task is not None
layout = pipeline.ensure_task_layout(task_id)
runner_log_path = layout["logs"] / "runner.log"

st.subheader(task.title)
render_capability_cards(capabilities)
meta_cols = st.columns(4)
meta_cols[0].metric("PDF", task.pdf_name)
meta_cols[1].metric("本体", task.ontology_name)
meta_cols[2].metric("状态", task.status)
meta_cols[3].metric("模式", "Demo" if task.mode == "demo" else "Runtime")
time_cols = st.columns(2)
time_cols[0].metric("创建时间", task.created_at)
time_cols[1].metric("最近更新时间", task.updated_at)
st.caption(f"待审数：{task.review_summary.get('pending_count', 0)} | 模型配置：{task.provider_name}")

stages = db.list_stage_records(task_id)
render_stage_overview(stages)
if task.status == "running":
    st.caption("后台执行中，页面可直接刷新查看数据库进度。")
elif task.last_error:
    st.caption(f"最近错误：{task.last_error}")
if runner_log_path and runner_log_path.exists():
    st.caption(f"后台日志：{runner_log_path}")

actions = st.columns(4)
is_running = task.status == "running"
if actions[0].button("重跑 PDF解析", disabled=is_running):
    try:
        log_path = pipeline.start_task_background(task_id, "pdf_parse")
        st.success(f"任务已提交后台运行。日志：{log_path.name}")
        st.rerun()
    except Exception as exc:
        st.error(f"重跑失败：{exc}")
if actions[1].button("重跑 实体关系抽取", disabled=is_running):
    try:
        log_path = pipeline.start_task_background(task_id, "extraction")
        st.success(f"任务已提交后台运行。日志：{log_path.name}")
        st.rerun()
    except Exception as exc:
        st.error(f"重跑失败：{exc}")
if actions[2].button("重跑 消歧融合", disabled=is_running):
    try:
        log_path = pipeline.start_task_background(task_id, "fusion")
        st.success(f"任务已提交后台运行。日志：{log_path.name}")
        st.rerun()
    except Exception as exc:
        st.error(f"重跑失败：{exc}")
if actions[3].button("重跑 入图谱", disabled=is_running):
    try:
        log_path = pipeline.start_task_background(task_id, "graph_write")
        st.success(f"任务已提交后台运行。日志：{log_path.name}")
        st.rerun()
    except Exception as exc:
        st.error(f"重跑失败：{exc}")

artifacts_dir = layout["artifacts"]
tabs = st.tabs(["PDF解析", "实体关系抽取", "消歧融合", "入图谱"])

with tabs[0]:
    pdf_artifact = artifacts_dir / "pdf_parse.json"
    if pdf_artifact.exists():
        data = load_json(pdf_artifact)
        if task.mode == "demo" or data.get("is_demo"):
            st.info("当前展示的是 Demo 内置样例数据，不依赖真实 PDF 解析引擎。")
        st.caption(f"解析引擎：{data.get('engine')}")
        if data.get("fallback_reason"):
            st.warning(f"已降级：{data.get('fallback_reason')}")
        artifact_download(pdf_artifact, "下载解析结果")
        pages = data.get("pages", [])
        page_options = [page["page_no"] for page in pages]
        if page_options:
            selected_page = st.selectbox("页码", options=page_options, key="page_select")
            page_data = next(page for page in pages if page["page_no"] == selected_page)
            compare_cols = st.columns(2)
            page_image_path = resolve_page_image_path(artifacts_dir, page_data)
            with compare_cols[0]:
                st.markdown("**原页对照**")
                if page_image_path is not None:
                    st.image(str(page_image_path), use_container_width=True)
                else:
                    st.info("当前产物无原页对照，需要重跑 PDF解析后生成页图。")
            with compare_cols[1]:
                st.text_area("页文本", value=page_data.get("text", ""), height=380)
            st.dataframe(pd.DataFrame(page_data.get("chunks", [])), use_container_width=True, hide_index=True)
        stage = next((item for item in stages if item.stage_name == "pdf_parse"), None)
        if stage:
            stage_metrics_panel(stage.metrics)
    else:
        st.info("尚未生成 PDF 解析产物。")

with tabs[1]:
    extraction_artifact = artifacts_dir / "extraction_payload.json"
    prompt_artifact = artifacts_dir / "prompt_config.json"
    subset_artifact = artifacts_dir / "ontology_prompt_subset.json"
    chunk_debug_artifact = artifacts_dir / "extraction_chunk_debug.json"
    if prompt_artifact.exists():
        prompt_config = load_json(prompt_artifact)
        with st.expander("本任务使用的提示词模板", expanded=False):
            st.caption(
                f"version={prompt_config.get('version', '-')} | source={prompt_config.get('source', '-')}"
            )
            artifact_download(prompt_artifact, "下载提示词模板")
            st.text_area(
                "System Prompt",
                value=prompt_config.get("system_prompt_template", ""),
                height=220,
                disabled=True,
            )
            st.text_area(
                "User Prompt",
                value=prompt_config.get("user_prompt_template", ""),
                height=180,
                disabled=True,
            )
    if extraction_artifact.exists():
        payload = ExtractionPayload.model_validate(load_json(extraction_artifact))
        artifact_download(extraction_artifact, "下载抽取结果")
        class_distribution = payload.stage_metrics.get("class_distribution", {})
        st.caption(
            "抽取引擎："
            f"{payload.stage_metrics.get('extraction_engine', 'unknown')} | "
            f"provider={payload.stage_metrics.get('provider_name', task.provider_name)} | "
            f"model={payload.stage_metrics.get('model', '-')} | "
            f"prompt_version={payload.stage_metrics.get('prompt_version', '-')}"
        )
        stage = next((item for item in stages if item.stage_name == "extraction"), None)
        if stage:
            stage_metrics_panel(stage.metrics)
        if class_distribution:
            st.markdown("**按类统计**")
            class_rows = [
                {"ontology_class": key, "count": value}
                for key, value in sorted(class_distribution.items(), key=lambda item: (-item[1], item[0]))
            ]
            st.dataframe(pd.DataFrame(class_rows), use_container_width=True, hide_index=True)
        quality_summary = payload.stage_metrics.get("quality_summary", {})
        sparse_chunks = payload.stage_metrics.get("relation_sparse_chunks", [])
        under_extracted_chunks = payload.stage_metrics.get("under_extracted_chunks", [])
        high_value_sparse_chunks = payload.stage_metrics.get("high_value_sparse_chunks", [])
        weak_chunks = payload.stage_metrics.get("candidate_ok_but_weak_chunks", [])
        relation_weak_chunks = payload.stage_metrics.get("relation_weak_chunks", [])
        if quality_summary:
            st.markdown("**质量摘要**")
            quality_cols = st.columns(5)
            quality_cols[0].metric("高价值实体", quality_summary.get("high_value_entity_count", 0))
            quality_cols[1].metric("关系总数", quality_summary.get("relation_count", 0))
            quality_cols[2].metric("主对象缺失块", quality_summary.get("under_extracted_chunk_count", 0))
            quality_cols[3].metric("无关系块", quality_summary.get("relation_sparse_chunk_count", 0))
            quality_cols[4].metric("质量门禁", "通过" if quality_summary.get("quality_gate_passed") else "未通过")
            relation_cols = st.columns(4)
            relation_cols[0].metric("自动关系", quality_summary.get("auto_relation_count", 0))
            relation_cols[1].metric("待审关系", quality_summary.get("pending_relation_count", 0))
            relation_cols[2].metric("增信关系", quality_summary.get("promoted_relation_count", 0))
            relation_cols[3].metric("丢弃关系", quality_summary.get("dropped_relation_count", 0))
            major_distribution = quality_summary.get("major_class_distribution", {})
            if major_distribution:
                st.dataframe(
                    pd.DataFrame(
                        [{"ontology_class": key, "count": value} for key, value in major_distribution.items()]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
        st.caption(f"高价值实体数：{payload.stage_metrics.get('high_value_entity_count', 0)}")
        if sparse_chunks:
            st.warning(f"存在只有实体没有关系的块：{', '.join(sparse_chunks[:10])}")
        if under_extracted_chunks:
            st.warning(f"疑似主对象缺失的块：{', '.join(under_extracted_chunks[:10])}")
        if high_value_sparse_chunks:
            st.warning(f"高价值实体已抽到但仍未连边的块：{', '.join(high_value_sparse_chunks[:10])}")
        if weak_chunks:
            st.warning(f"本体候选正常但抽取仍偏弱的块：{', '.join(weak_chunks[:10])}")
        if relation_weak_chunks:
            st.warning(f"关系仍偏弱的块：{', '.join(relation_weak_chunks[:10])}")
        if subset_artifact.exists():
            subset_data = load_json(subset_artifact)
            with st.expander("本体候选摘要", expanded=False):
                artifact_download(subset_artifact, "下载本体候选摘要")
                for item in subset_data:
                    with st.container(border=True):
                        st.caption(f"{item.get('chunk_id')} | page={item.get('page_no')}")
                        st.write(item.get("chunk_preview", ""))
                        subset = item.get("ontology_subset", {})
                        candidate_cols = st.columns(3)
                        candidate_cols[0].write(
                            {"candidate_classes": [row.get("local_name") for row in subset.get("candidate_classes", [])]}
                        )
                        candidate_cols[1].write(
                            {"candidate_relations": [row.get("local_name") for row in subset.get("candidate_relations", [])]}
                        )
                        candidate_cols[2].write({"focus_hints": subset.get("focus_hints", [])})
        if chunk_debug_artifact.exists():
            debug_data = load_json(chunk_debug_artifact)
            with st.expander("抽取异常摘要", expanded=False):
                artifact_download(chunk_debug_artifact, "下载抽取调试摘要")
                for item in debug_data:
                    with st.container(border=True):
                        st.caption(f"{item.get('chunk_id')} | page={item.get('page_no')}")
                        st.write(item.get("chunk_preview", ""))
                        st.write(
                            {
                                "entity_count": item.get("entity_count"),
                                "relation_count": item.get("relation_count"),
                                "high_value_entity_count": item.get("high_value_entity_count"),
                                "auto_relation_count": item.get("auto_relation_count"),
                                "pending_relation_count": item.get("pending_relation_count"),
                                "promoted_predicates": item.get("promoted_predicates", []),
                                "dropped_predicates": item.get("dropped_predicates", []),
                                "entity_classes": item.get("entity_classes", []),
                                "relation_predicates": item.get("relation_predicates", []),
                                "candidate_class_names": item.get("candidate_class_names", []),
                                "candidate_relation_names": item.get("candidate_relation_names", []),
                                "under_extracted": item.get("under_extracted"),
                                "failed": item.get("failed"),
                                "error": item.get("error"),
                            }
                        )

        st.markdown("**实体审核**")
        entity_df = editable_entity_frame(payload.entities)
        edited_entities = st.data_editor(
            entity_df,
            use_container_width=True,
            num_rows="fixed",
            column_config={
                "review_status": st.column_config.SelectboxColumn(
                    "review_status",
                    options=["auto", "pending", "confirmed", "rejected"],
                )
            },
            key="entity_editor",
        )

        st.markdown("**关系审核**")
        relation_df = editable_relation_frame(payload.relations)
        edited_relations = st.data_editor(
            relation_df,
            use_container_width=True,
            num_rows="fixed",
            column_config={
                "review_status": st.column_config.SelectboxColumn(
                    "review_status",
                    options=["auto", "pending", "confirmed", "rejected"],
                )
            },
            key="relation_editor",
        )

        if st.button("保存抽取审核结果"):
            updated_entities = []
            for row in edited_entities.to_dict("records"):
                source = next(item for item in payload.entities if item.mention_id == row["mention_id"])
                source.review_status = row["review_status"]
                source.ontology_class = row["ontology_class"]
                source.canonical_name = row["canonical_name"]
                source.aliases = [item.strip() for item in str(row["aliases"]).split("|") if item.strip()]
                updated_entities.append(source.model_dump(mode="json"))
            updated_relations = []
            for row in edited_relations.to_dict("records"):
                source = next(
                    item
                    for item in payload.relations
                    if f"{item.source_mention_id}-{item.predicate}-{item.target_mention_id}" == row["subject_key"]
                )
                source.review_status = row["review_status"]
                source.predicate = row["predicate"]
                source.source_mention_id = row["source_mention_id"]
                source.target_mention_id = row["target_mention_id"]
                updated_relations.append(source.model_dump(mode="json"))
            pipeline.save_extraction_reviews(task_id, updated_entities, updated_relations)
            st.success("抽取审核结果已保存。")
            st.rerun()
    else:
        st.info("尚未生成抽取结果。")

with tabs[2]:
    fusion_artifact = artifacts_dir / "fusion_clusters.json"
    if fusion_artifact.exists():
        fusion_raw = load_json(fusion_artifact)
        artifact_download(fusion_artifact, "下载融合结果")
        clusters = [FusionCluster.model_validate(item) for item in fusion_raw.get("clusters", [])]
        st.caption(f"融合引擎：{fusion_raw.get('metrics', {}).get('fusion_engine', 'heuristic')}")
        stage = next((item for item in stages if item.stage_name == "fusion"), None)
        if stage:
            stage_metrics_panel(stage.metrics)
        pending_clusters = [cluster for cluster in clusters if cluster.review_status == "pending_review"]
        auto_clusters = [cluster for cluster in clusters if cluster.review_status != "pending_review"]
        st.markdown(f"**待审核候选** {len(pending_clusters)}")
        for cluster in pending_clusters:
            with st.container(border=True):
                render_fusion_cluster(cluster)
                action_cols = st.columns(3)
                if action_cols[0].button("合并", key=f"approve-{cluster.cluster_id}"):
                    pipeline.apply_fusion_decision(task_id, cluster.cluster_id, "approved")
                    st.rerun()
                if action_cols[1].button("不合并", key=f"reject-{cluster.cluster_id}"):
                    pipeline.apply_fusion_decision(task_id, cluster.cluster_id, "rejected")
                    st.rerun()
                if action_cols[2].button("稍后处理", key=f"later-{cluster.cluster_id}"):
                    pipeline.apply_fusion_decision(task_id, cluster.cluster_id, "later")
                    st.rerun()
        with st.expander("已自动处理或保留分离的簇"):
            for cluster in auto_clusters:
                render_fusion_cluster(cluster)
                st.divider()
    else:
        st.info("尚未生成融合结果。")

with tabs[3]:
    demo_graph_artifact = artifacts_dir / "demo_graph_preview.json"
    graph_artifact = artifacts_dir / "graph_write_result.json"
    if demo_graph_artifact.exists():
        result = load_json(demo_graph_artifact)
        artifact_download(demo_graph_artifact, "下载图谱预览")
        cols = st.columns(3)
        cols[0].metric("预览节点", len(result.get("nodes", [])))
        cols[1].metric("预览关系", len(result.get("relationships", [])))
        cols[2].metric("目标", "demo_preview")
        st.caption("Demo 模式不会连接 Aura，这里展示本地图谱预览结果。")
        st.markdown("**节点预览**")
        st.dataframe(pd.DataFrame(result.get("nodes", [])), use_container_width=True, hide_index=True)
        st.markdown("**关系预览**")
        st.dataframe(pd.DataFrame(result.get("relationships", [])), use_container_width=True, hide_index=True)
        st.json(result.get("summary", {}), expanded=False)
    elif graph_artifact.exists():
        result = load_json(graph_artifact)
        artifact_download(graph_artifact, "下载入图结果")
        cols = st.columns(3)
        cols[0].metric("合并节点", result.get("nodes_merged", 0))
        cols[1].metric("合并关系", result.get("rels_merged", 0))
        cols[2].metric("数据库", result.get("aura_database", "-"))
        if result.get("errors"):
            st.warning("入图存在错误或部分写入，请展开结果查看。")
        st.json(result, expanded=False)
    else:
        st.info("尚未执行入图。")
