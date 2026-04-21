from __future__ import annotations

import streamlit as st

from kg_tool.ui import init_page

init_page("任务中心")

st.markdown("左侧导航可进入 `任务中心`、`任务详情` 和 `系统设置`。")
st.info("第一期仅支持 PDF 上传，建议先在“系统设置”里配置模型，再创建任务。")
