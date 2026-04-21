from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from kg_tool.services.pdf_parser import PDFParserService


class _FakeImageRef:
    def __init__(self, pil_image) -> None:
        self.pil_image = pil_image


class _FakePage:
    def __init__(self, pil_image=None) -> None:
        self.image = _FakeImageRef(pil_image) if pil_image is not None else None


class _FakeDocument:
    def __init__(self, pages: dict[int, object], text_by_page: dict[int, str], markdown_by_page: dict[int, str]) -> None:
        self.pages = pages
        self._text_by_page = text_by_page
        self._markdown_by_page = markdown_by_page

    def export_to_text(self, page_no: int | None = None, traverse_pictures: bool = False) -> str:
        assert traverse_pictures is True
        if page_no is None:
            return "\n\n".join(self._text_by_page[page] for page in sorted(self._text_by_page))
        return self._text_by_page.get(page_no, "")

    def export_to_markdown(self, page_no: int | None = None, traverse_pictures: bool = False) -> str:
        assert traverse_pictures is True
        if page_no is None:
            return "\n\n".join(self._markdown_by_page[page] for page in sorted(self._markdown_by_page))
        return self._markdown_by_page.get(page_no, "")


class _FakeResult:
    def __init__(self, document: _FakeDocument) -> None:
        self.document = document


class _FakeConverter:
    document: _FakeDocument | None = None
    init_kwargs: dict | None = None

    def __init__(self, *args, **kwargs) -> None:
        type(self).init_kwargs = kwargs

    def convert(self, _path: str) -> _FakeResult:
        assert self.document is not None
        return _FakeResult(self.document)


def _install_fake_docling(document: _FakeDocument, monkeypatch) -> None:
    docling_module = types.ModuleType("docling")
    document_converter_module = types.ModuleType("docling.document_converter")
    _FakeConverter.document = document
    document_converter_module.DocumentConverter = _FakeConverter
    monkeypatch.setitem(sys.modules, "docling", docling_module)
    monkeypatch.setitem(sys.modules, "docling.document_converter", document_converter_module)


def test_parse_with_docling_uses_page_exports_for_chunks(monkeypatch) -> None:
    fake_image = Image.new("RGB", (80, 120), color="white")
    document = _FakeDocument(
        pages={1: _FakePage(fake_image), 2: _FakePage(fake_image)},
        text_by_page={
            1: (
                "第一页正文。这是一段足够长的内容，用来验证分页导出会生成属于第一页的 chunk，"
                "并且不会被错误跨页合并。这里再补充一整句说明文字，让第一页文本明显超过短块阈值。"
            ),
            2: (
                "第二页正文。这也是一段足够长的内容，用来确认第二页仍然保留自己的 chunk。"
                "这里同样追加一整句解释文字，让第二页保持独立。"
            ),
        },
        markdown_by_page={1: "## 第一页正文", 2: "## 第二页正文"},
    )
    _install_fake_docling(document, monkeypatch)

    service = PDFParserService()
    parsed = service._parse_with_docling(Path("sample.pdf"))

    assert parsed["engine"] == "docling"
    assert len(parsed["pages"]) == 2
    assert parsed["pages"][0]["page_no"] == 1
    assert parsed["pages"][0]["text"] == document._text_by_page[1]
    assert parsed["pages"][0]["markdown"] == "## 第一页正文"
    assert parsed["pages"][0]["chunks"]
    assert parsed["pages"][0]["chunks"][0]["chunk_id"] == "p0001-c0001"
    assert parsed["pages"][0]["images"] == []
    assert parsed["pages"][1]["page_no"] == 2
    assert parsed["pages"][1]["text"] == document._text_by_page[2]
    assert parsed["pages"][1]["chunks"][0]["page_no"] == 2


def test_parse_with_docling_writes_page_images_when_artifact_dir_provided(monkeypatch, tmp_path) -> None:
    fake_image = Image.new("RGB", (80, 120), color="white")
    document = _FakeDocument(
        pages={1: _FakePage(fake_image)},
        text_by_page={1: "第一页正文。这是一段足够长的内容，用来验证页图元数据会被写入。"},
        markdown_by_page={1: "## 第一页正文"},
    )
    _install_fake_docling(document, monkeypatch)

    service = PDFParserService()
    parsed = service._parse_with_docling(Path("sample.pdf"), artifacts_dir=tmp_path)

    page_images = parsed["pages"][0]["images"]
    assert len(page_images) == 1
    assert page_images[0]["type"] == "page_image"
    assert page_images[0]["page_no"] == 1
    assert page_images[0]["path"] == "page_images/page-0001.jpg"
    assert (tmp_path / page_images[0]["path"]).exists()


def test_parse_with_docling_falls_back_to_page_markdown_when_page_text_empty(monkeypatch) -> None:
    document = _FakeDocument(
        pages={1: object()},
        text_by_page={1: ""},
        markdown_by_page={1: "## 只有 Markdown 的页面"},
    )
    _install_fake_docling(document, monkeypatch)

    service = PDFParserService()
    parsed = service._parse_with_docling(Path("sample.pdf"))

    assert len(parsed["pages"]) == 1
    assert parsed["pages"][0]["text"] == "## 只有 Markdown 的页面"
    assert parsed["pages"][0]["chunks"]


def test_parse_with_docling_uses_pseudo_pages_when_no_page_mapping(monkeypatch) -> None:
    document = _FakeDocument(
        pages={},
        text_by_page={},
        markdown_by_page={},
    )

    def export_to_markdown(page_no: int | None = None, traverse_pictures: bool = False) -> str:
        assert traverse_pictures is True
        if page_no is None:
            return (
                "第一段。这是一段足够长的正文，用来避免 pseudo page 在测试里被错误跨页合并。"
                "这里继续补充一些细节，让第一页在短块合并阶段也能保持独立。"
                "再增加一整句背景描述，确保这一页足够长。"
                "\n\n"
                "第二段。这也是另一段足够长的正文，用来保留独立页面。"
                "这里同样补充更多细节，确保第二页文本长度足以独立成块。"
                "再增加一整句背景描述，确保第二页也不会被吞并。"
            )
        return ""

    document.export_to_markdown = export_to_markdown  # type: ignore[method-assign]
    document.export_to_text = lambda page_no=None, traverse_pictures=False: ""  # type: ignore[method-assign]
    _install_fake_docling(document, monkeypatch)

    service = PDFParserService()
    parsed = service._parse_with_docling(Path("sample.pdf"))

    assert [page["page_no"] for page in parsed["pages"]] == [1, 2]
    assert parsed["pages"][0]["chunks"]
    assert parsed["pages"][1]["chunks"]


def test_parse_uses_scan_optimized_docling_when_pdf_has_no_text_layer(monkeypatch) -> None:
    service = PDFParserService()
    calls: list[bool] = []

    monkeypatch.setattr(
        "kg_tool.services.pdf_parser.detect_runtime_capabilities",
        lambda: SimpleNamespace(pdf_engine="docling"),
    )
    monkeypatch.setattr(service, "_looks_like_scanned_pdf", lambda _path: True)

    def _fake_parse(_pdf_path: Path, scan_optimized: bool = False, artifacts_dir: Path | None = None):
        calls.append(scan_optimized)
        return {
            "engine": "docling",
            "fallback_reason": None,
            "pdf_name": "sample.pdf",
            "markdown": "",
            "text": "",
            "pages": [],
            "logs": [],
            "ocr_strategy": "docling-cn-fullpage-ocr" if scan_optimized else "docling-default",
            "ocr_quality_score": 0.0,
            "ocr_fallback_used": False,
        }

    monkeypatch.setattr(service, "_parse_with_docling", _fake_parse)

    service.parse(Path("sample.pdf"))

    assert calls == [True]


def test_ocr_quality_score_prefers_chinese_text_over_garbled_text() -> None:
    service = PDFParserService()

    chinese_score = service._score_ocr_text("随园食单 演绎精品菜谱 这一页介绍的是腌笃鲜和八宝饭的做法。")
    garbled_score = service._score_ocr_text("K4*#A-...RIE NNE *** ## 44AAA M2-KE")

    assert chinese_score > 0.45
    assert garbled_score < 0.2
    assert chinese_score > garbled_score


def test_extract_docling_pages_uses_rapidocr_fallback_for_garbled_page(monkeypatch) -> None:
    fake_image = Image.new("RGB", (80, 120), color="white")
    document = _FakeDocument(
        pages={1: _FakePage(fake_image)},
        text_by_page={1: "K4*#A-...RIE NNE *** ## 44AAA M2-KE"},
        markdown_by_page={1: "K4*#A-...RIE NNE *** ## 44AAA M2-KE"},
    )
    _install_fake_docling(document, monkeypatch)

    service = PDFParserService()
    monkeypatch.setattr(
        service,
        "_ocr_page_with_rapidocr",
        lambda _page: ("随园食单演绎精品菜谱\n腌笃鲜 八宝饭", 0.86, "rapidocr-preprocessed-fallback"),
    )

    page_entries, page_scores, page_logs, fallback_used = service._extract_docling_page_entries(
        document,
        scan_optimized=True,
    )

    assert fallback_used is True
    assert page_entries[0]["text"].startswith("随园食单演绎精品菜谱")
    assert page_scores[0] == 0.86
    assert "rapidocr-preprocessed-fallback" in page_logs[0]


def test_preprocess_ocr_image_returns_numpy_like_grayscale_image() -> None:
    service = PDFParserService()
    image = Image.new("RGB", (32, 48), color="white")

    processed = service._preprocess_ocr_image(image)

    assert processed.shape[0] > 0
    assert processed.shape[1] > 0
    assert len(processed.shape) == 2


def test_build_pages_with_chunks_merges_short_fragments_into_semantic_block() -> None:
    service = PDFParserService()

    pages = service._build_pages_with_chunks(
        [
            {
                "page_no": 1,
                "text": (
                    "一年中最重要的一餐饭\n\n"
                    "餐？\n\n"
                    "来源：人民日报海外版 | 作者：严瑜\n\n"
                    "年癸卯兔年的钟声即将敲响，不少侨胞已经着手准备年夜饭，希望把家乡味带到异国他乡的餐桌上。"
                ),
                "markdown": "",
            }
        ]
    )

    chunks = pages[0]["chunks"]
    assert len(chunks) == 1
    assert "餐？" in chunks[0]["text"]
    assert chunks[0]["text"] != "餐？"


def test_split_long_block_keeps_meaningful_chunk_sizes() -> None:
    service = PDFParserService()
    block = " ".join([f"第{i}句讲述侨胞准备年夜饭的菜品与家乡记忆。" for i in range(1, 31)])

    chunks = service._split_long_block(block, max_chars=120, min_chars=80)

    assert len(chunks) > 1
    assert all(len(chunk) <= 120 for chunk in chunks)
    assert all(len(chunk) >= 80 for chunk in chunks[:-1])


def test_build_pages_with_chunks_allows_cross_page_merge_with_start_page_metadata() -> None:
    service = PDFParserService()

    pages = service._build_pages_with_chunks(
        [
            {
                "page_no": 1,
                "text": "侨胞把年夜饭当作连接故乡与异乡的共同记忆，餐桌上的一道道菜承载着家人的期待",
                "markdown": "",
            },
            {
                "page_no": 2,
                "text": "以及不同时区里仍然会准时相聚的团圆心意。",
                "markdown": "",
            },
        ]
    )

    assert len(pages[0]["chunks"]) == 1
    assert pages[0]["chunks"][0]["chunk_id"] == "p0001-c0001"
    assert pages[0]["chunks"][0]["page_no"] == 1
    assert "以及不同时区里仍然会准时相聚的团圆心意。" in pages[0]["chunks"][0]["text"]
    assert pages[1]["chunks"] == []
