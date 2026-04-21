from __future__ import annotations

from pathlib import Path

REAL_ONTOLOGY_PATH = Path("/Users/guangdian/Documents/项目/国家图书管/故事线/中餐知识库本体.rdf")
REAL_SAMPLE_PDFS = [
    Path("/Users/guangdian/Documents/项目/国家图书管/故事线/一年中最重要的一餐饭-各国侨胞年夜饭.pdf"),
    Path("/Users/guangdian/Documents/项目/国家图书管/故事线/关于苏轼作品中美食文化的研究.pdf"),
]
DEFAULT_REAL_PDF_PATH = REAL_SAMPLE_PDFS[0]
DEFAULT_REAL_PROVIDER_NAME = "deepseek_default"


def available_real_sample_pdfs() -> list[Path]:
    return [path for path in REAL_SAMPLE_PDFS if path.exists()]
