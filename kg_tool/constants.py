from __future__ import annotations

from pathlib import Path

APP_NAME = "PDF 知识图谱加工工具"
DATA_DIR = Path("data")
TASKS_DIR = DATA_DIR / "tasks"
DB_PATH = DATA_DIR / "app.db"

STAGES = ["pdf_parse", "extraction", "fusion", "graph_write"]
STAGE_LABELS = {
    "pdf_parse": "PDF解析",
    "extraction": "实体关系抽取",
    "fusion": "消歧融合",
    "graph_write": "入图谱",
}

EXTRACTION_LOW_CONFIDENCE = 0.8
FUSION_AUTO_THRESHOLD = 0.92
FUSION_REVIEW_THRESHOLD = 0.70

