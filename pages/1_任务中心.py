from __future__ import annotations

import streamlit as st

from kg_tool.bootstrap import get_db, get_pipeline
from kg_tool.models import PromptTemplateConfig
from kg_tool.real_assets import (
    DEFAULT_REAL_PDF_PATH,
    DEFAULT_REAL_PROVIDER_NAME,
    REAL_ONTOLOGY_PATH,
    available_real_sample_pdfs,
)
from kg_tool.ui import init_page, render_capability_cards, task_table_frame
from kg_tool.ui import task_select_label

db = get_db()
pipeline = get_pipeline()
pipeline.reconcile_running_tasks()
capabilities = pipeline.get_runtime_capabilities()

init_page("任务中心")
render_capability_cards(capabilities)
st.info("Demo 模式不依赖模型配置与 Neo4j Aura，可直接验证整条流程。")
st.caption("真实链路默认推荐：DeepSeek `deepseek-v3.2` + 指定年夜饭 PDF + 中餐知识库本体 + Neo4j Aura。")

providers = db.list_provider_configs()
tasks = db.list_tasks()
global_prompt = pipeline.get_global_prompt_template()

with st.expander("创建真实任务", expanded=True):
    with st.form("create_task_form", clear_on_submit=False):
        title = st.text_input("任务标题", placeholder="例如：中餐文献 PDF 知识抽取")
        provider_names = [item.name for item in providers]
        provider_name = st.selectbox("模型配置", options=provider_names, disabled=not provider_names)
        pdf_file = st.file_uploader("上传 PDF", type=["pdf"])
        ontology_file = st.file_uploader("上传 RDF/OWL 本体", type=["rdf", "owl", "xml"])
        system_prompt_template = st.text_area(
            "当前任务 System Prompt",
            value=global_prompt.system_prompt_template,
            height=220,
        )
        user_prompt_template = st.text_area(
            "当前任务 User Prompt",
            value=global_prompt.user_prompt_template,
            height=180,
        )
        st.caption("支持变量：{{ontology_subset_json}} {{page_no}} {{chunk_id}} {{chunk_text}}")
        submitted = st.form_submit_button("创建任务")

    if submitted:
        if not title or not provider_names or pdf_file is None or ontology_file is None:
            st.error("请完整填写任务标题、模型配置，并上传 PDF 和本体文件。")
        else:
            try:
                task_id = pipeline.create_task(
                    title=title,
                    pdf_bytes=pdf_file.getvalue(),
                    pdf_name=pdf_file.name,
                    ontology_bytes=ontology_file.getvalue(),
                    ontology_name=ontology_file.name,
                    provider_name=provider_name,
                    prompt_config=PromptTemplateConfig(
                        system_prompt_template=system_prompt_template,
                        user_prompt_template=user_prompt_template,
                        version=global_prompt.version,
                        updated_at=global_prompt.updated_at,
                        source="global_default",
                    ),
                )
                st.success(f"任务已创建：{task_id}")
                st.rerun()
            except Exception as exc:
                st.error(f"任务创建失败：{exc}")

real_sample_pdfs = available_real_sample_pdfs()
with st.expander("用本机真实样例快速建任务", expanded=False):
    if not providers:
        st.warning("请先在系统设置中准备至少一个模型配置，或在 .env 中配置 LLM_* 环境变量。")
    elif not real_sample_pdfs or not REAL_ONTOLOGY_PATH.exists():
        st.warning("未找到预置的真实 PDF 或本体文件路径，当前机器无法使用此快捷入口。")
    else:
        provider_names = [item.name for item in providers]
        default_provider_index = provider_names.index(DEFAULT_REAL_PROVIDER_NAME) if DEFAULT_REAL_PROVIDER_NAME in provider_names else 0
        default_pdf_index = real_sample_pdfs.index(DEFAULT_REAL_PDF_PATH) if DEFAULT_REAL_PDF_PATH in real_sample_pdfs else 0
        quick_provider_name = st.selectbox(
            "真实模型配置",
            options=provider_names,
            index=default_provider_index,
            key="quick_real_provider_name",
        )
        sample_pdf = st.selectbox(
            "真实 PDF 样例",
            options=real_sample_pdfs,
            format_func=lambda path: path.name,
            index=default_pdf_index,
            key="quick_real_pdf",
        )
        quick_title = st.text_input(
            "任务标题",
            value=f"真实样例：{sample_pdf.name}",
            key="quick_real_title",
        )
        quick_system_prompt_template = st.text_area(
            "真实样例 System Prompt",
            value=global_prompt.system_prompt_template,
            height=220,
            key="quick_system_prompt_template",
        )
        quick_user_prompt_template = st.text_area(
            "真实样例 User Prompt",
            value=global_prompt.user_prompt_template,
            height=180,
            key="quick_user_prompt_template",
        )
        st.caption(f"默认 PDF：{DEFAULT_REAL_PDF_PATH}")
        st.caption(f"本体文件：{REAL_ONTOLOGY_PATH}")
        st.caption("支持变量：{{ontology_subset_json}} {{page_no}} {{chunk_id}} {{chunk_text}}")
        if st.button("一键创建真实样例任务"):
            try:
                task_id = pipeline.create_task_from_paths(
                    title=quick_title,
                    pdf_path=sample_pdf,
                    ontology_path=REAL_ONTOLOGY_PATH,
                    provider_name=quick_provider_name,
                    prompt_config=PromptTemplateConfig(
                        system_prompt_template=quick_system_prompt_template,
                        user_prompt_template=quick_user_prompt_template,
                        version=global_prompt.version,
                        updated_at=global_prompt.updated_at,
                        source="global_default",
                    ),
                )
                st.success(f"真实样例任务已创建：{task_id}")
                st.rerun()
            except Exception as exc:
                st.error(f"真实样例任务创建失败：{exc}")

with st.expander("创建 Demo 任务", expanded=True):
    demo_title = st.text_input("Demo 任务标题", value="Demo：中餐知识图谱演示")
    if st.button("一键创建 Demo 任务"):
        try:
            task_id = pipeline.create_demo_task(demo_title)
            st.success(f"Demo 任务已创建：{task_id}")
            st.rerun()
        except Exception as exc:
            st.error(f"Demo 任务创建失败：{exc}")

st.subheader("任务历史")
if not tasks:
    st.info("还没有任务记录。")
else:
    st.dataframe(task_table_frame(tasks), use_container_width=True, hide_index=True)
    task_stage_map = {task.task_id: db.list_stage_records(task.task_id) for task in tasks}
    task_map = {task.task_id: task for task in tasks}
    selected_task_id = st.selectbox(
        "选择任务查看详情",
        options=[task.task_id for task in tasks],
        format_func=lambda task_id: task_select_label(task_map[task_id], task_stage_map[task_id]),
    )
    selected_task = next(task for task in tasks if task.task_id == selected_task_id)
    st.caption(f"当前任务模式：{'Demo' if selected_task.mode == 'demo' else 'Runtime'} | 模型配置：{selected_task.provider_name}")
    is_running = selected_task.status == "running"
    action_cols = st.columns(2)
    if action_cols[0].button("运行任务", disabled=not selected_task.run_ready or is_running):
        try:
            log_path = pipeline.start_task_background(selected_task_id)
            st.success(f"任务已提交后台运行。日志：{log_path.name}")
            st.rerun()
        except Exception as exc:
            st.error(f"任务运行失败：{exc}")
    if action_cols[1].button("打开任务详情"):
        st.session_state["selected_task_id"] = selected_task_id
        st.switch_page("pages/2_任务详情.py")
