from __future__ import annotations

import json

import streamlit as st

from kg_tool.bootstrap import get_db, get_pipeline
from kg_tool.config import get_neo4j_settings, get_provider_env_settings
from kg_tool.models import PromptTemplateConfig, ProviderConfig
from kg_tool.prompt_templates import SUPPORTED_PROMPT_VARIABLES
from kg_tool.services.extraction import ExtractionService
from kg_tool.services.graph_writer import GraphWriterService
from kg_tool.ui import init_page, render_capability_cards

db = get_db()
pipeline = get_pipeline()
pipeline.reconcile_running_tasks()
capabilities = pipeline.get_runtime_capabilities()
init_page("系统设置")
render_capability_cards(capabilities)
st.info("Demo 模式使用内置样例数据，不依赖模型配置与 Neo4j Aura，适合先验证全流程。")
st.caption("真实联调推荐顺序：先测 DeepSeek 最小调用，再测 Aura 连通性，然后去任务中心一键创建真实样例任务。")

st.subheader("模型配置")
env_provider = get_provider_env_settings()
if env_provider.is_complete:
    st.success(f"已从环境变量同步真实模型配置：{env_provider.name}")
    st.code(
        "\n".join(
            [
                f"LLM_PROVIDER_NAME={env_provider.name}",
                f"LLM_BASE_URL={env_provider.base_url}",
                "LLM_API_KEY=[已隐藏]",
                f"LLM_MODEL={env_provider.model}",
                f"LLM_TIMEOUT_S={env_provider.timeout_s}",
            ]
        )
    )
else:
    st.caption("当前未检测到完整的 LLM_* 环境变量，可手动保存模型配置，或在 .env 中补充。")

st.subheader("全局默认抽取提示词")
global_prompt = pipeline.get_global_prompt_template()
with st.form("global_prompt_form", clear_on_submit=False):
    prompt_version = st.text_input("当前版本", value=global_prompt.version)
    system_prompt_template = st.text_area(
        "System Prompt 模板",
        value=global_prompt.system_prompt_template,
        height=240,
    )
    user_prompt_template = st.text_area(
        "User Prompt 模板",
        value=global_prompt.user_prompt_template,
        height=180,
    )
    st.caption("支持变量：" + " ".join(f"{{{{{item}}}}}" for item in SUPPORTED_PROMPT_VARIABLES))
    prompt_submitted = st.form_submit_button("保存全局提示词")

if prompt_submitted:
    try:
        pipeline.save_global_prompt_template(
            PromptTemplateConfig(
                system_prompt_template=system_prompt_template,
                user_prompt_template=user_prompt_template,
                version=prompt_version.strip() or global_prompt.version,
                updated_at=global_prompt.updated_at,
                source="global_default",
            )
        )
        st.success("全局提示词模板已保存。")
        st.rerun()
    except Exception as exc:
        st.error(f"保存全局提示词失败：{exc}")

if st.button("恢复内置默认提示词"):
    try:
        pipeline.reset_global_prompt_template()
        st.success("已恢复内置默认提示词。")
        st.rerun()
    except Exception as exc:
        st.error(f"恢复失败：{exc}")

with st.form("provider_form", clear_on_submit=True):
    name = st.text_input("配置名称", placeholder="例如：DashScope-Compatible")
    base_url = st.text_input("Base URL", placeholder="https://your-provider.example/v1")
    api_key = st.text_input("API Key", type="password")
    model = st.text_input("模型名", placeholder="gpt-4o-mini")
    extra_headers = st.text_area("额外请求头 JSON", value="{}")
    temperature = st.slider("temperature", min_value=0.0, max_value=1.0, value=0.0, step=0.1)
    max_tokens = st.number_input("max_tokens", min_value=256, max_value=16000, value=3000, step=256)
    timeout_s = st.number_input("timeout_s", min_value=30, max_value=600, value=120, step=10)
    submitted = st.form_submit_button("保存模型配置")

if submitted:
    try:
        config = ProviderConfig(
            name=name,
            base_url=base_url,
            api_key=api_key,
            model=model,
            extra_headers=json.loads(extra_headers or "{}"),
            temperature=float(temperature),
            max_tokens=int(max_tokens),
            timeout_s=int(timeout_s),
        )
        db.upsert_provider_config(config)
        st.success("模型配置已保存。")
        st.rerun()
    except Exception as exc:
        st.error(f"保存失败：{exc}")

providers = db.list_provider_configs()
if providers:
    st.dataframe(
        [
            {
                "name": item.name,
                "base_url": item.base_url,
                "model": item.model,
                "temperature": item.temperature,
                "max_tokens": item.max_tokens,
                "timeout_s": item.timeout_s,
            }
            for item in providers
        ],
        use_container_width=True,
        hide_index=True,
    )
else:
    st.info("还没有模型配置。")

if providers:
    test_provider_name = st.selectbox("选择模型配置做最小调用测试", options=[item.name for item in providers])
    if st.button("测试模型最小调用"):
        provider = db.get_provider_config(test_provider_name)
        assert provider is not None
        result = ExtractionService().test_provider(provider)
        if result.ok:
            st.success(result.message)
        else:
            st.error(result.message)
        if result.raw_text:
            st.code(result.raw_text, language="json")

st.subheader("Neo4j Aura")
settings = get_neo4j_settings()
st.code(
    "\n".join(
        [
            f"NEO4J_URI={settings.uri or '[未设置]'}",
            f"NEO4J_USERNAME={settings.username or '[未设置]'}",
            "NEO4J_PASSWORD=[已隐藏]" if settings.password else "NEO4J_PASSWORD=[未设置]",
            f"NEO4J_DATABASE={settings.database or '[未设置]'}",
        ]
    )
)
st.caption(f"Aura 环境变量完整性：{'完整' if settings.is_complete else '不完整'}")

if st.button("测试 Aura 连通性"):
    if not settings.is_complete:
        st.error("环境变量未配置完整，无法测试连接。")
    else:
        try:
            GraphWriterService(
                uri=settings.uri,
                username=settings.username,
                password=settings.password,
                database=settings.database,
            ).verify_connectivity()
            st.success("Aura 连通性验证通过。")
        except Exception as exc:
            st.error(f"连接失败：{exc}")
