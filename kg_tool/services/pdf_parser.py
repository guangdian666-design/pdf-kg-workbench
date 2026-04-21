from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from kg_tool.runtime_capabilities import detect_runtime_capabilities
from kg_tool.utils import make_chunk_id, truncate_text


class PDFParserService:
    def __init__(self) -> None:
        self._rapidocr_engine = None

    def parse(self, pdf_path: Path, artifacts_dir: Path | None = None) -> dict[str, Any]:
        capabilities = detect_runtime_capabilities()
        if capabilities.pdf_engine == "unavailable":
            raise RuntimeError("未检测到可用的 PDF 解析依赖，请先安装 pypdf 或 docling。")
        try:
            if capabilities.pdf_engine == "docling":
                scan_optimized = self._looks_like_scanned_pdf(pdf_path)
                parsed = self._parse_with_docling(
                    pdf_path,
                    scan_optimized=scan_optimized,
                    artifacts_dir=artifacts_dir,
                )
                if not scan_optimized and self._document_needs_ocr_rescue(parsed):
                    rescue = self._parse_with_docling(
                        pdf_path,
                        scan_optimized=True,
                        artifacts_dir=artifacts_dir,
                    )
                    if rescue.get("ocr_quality_score", 0.0) > parsed.get("ocr_quality_score", 0.0):
                        return rescue
                return parsed
            return self._parse_with_pypdf(pdf_path, fallback_error="运行时能力探测已选择 pypdf。")
        except Exception as exc:
            return self._parse_with_pypdf(pdf_path, fallback_error=str(exc))

    def _parse_with_docling(
        self,
        pdf_path: Path,
        scan_optimized: bool = False,
        artifacts_dir: Path | None = None,
    ) -> dict[str, Any]:
        converter = self._build_docling_converter(scan_optimized=scan_optimized)
        result = converter.convert(str(pdf_path))
        document = result.document
        page_entries, page_scores, page_logs, fallback_used = self._extract_docling_page_entries(
            document,
            scan_optimized=scan_optimized,
            page_image_dir=(artifacts_dir / "page_images") if artifacts_dir else None,
        )

        if page_entries:
            text = "\n\n".join(entry["text"] for entry in page_entries if entry["text"])
            markdown = "\n\n".join((entry["markdown"] or entry["text"]) for entry in page_entries if entry["text"])
        else:
            markdown = document.export_to_markdown(traverse_pictures=True)
            text = (
                document.export_to_text(traverse_pictures=True)
                if hasattr(document, "export_to_text")
                else markdown
            )
            pseudo_pages = [block for block in markdown.split("\n\n") if block.strip()]
            for page_index, page_text in enumerate(pseudo_pages, start=1):
                page_entries.append(
                    {
                        "page_no": page_index,
                        "text": page_text,
                        "markdown": page_text,
                    }
                )
                page_scores.append(self._score_ocr_text(page_text))

        pages = self._build_pages_with_chunks(page_entries)
        strategy = "docling-cn-fullpage-ocr" if scan_optimized else "docling-default"
        quality_score = sum(page_scores) / len(page_scores) if page_scores else self._score_ocr_text(text)

        return {
            "engine": "docling",
            "fallback_reason": None,
            "pdf_name": pdf_path.name,
            "markdown": markdown,
            "text": text,
            "pages": pages,
            "logs": [f"OCR strategy: {strategy}", *page_logs, "Docling conversion completed."],
            "ocr_strategy": strategy,
            "ocr_quality_score": round(quality_score, 4),
            "ocr_fallback_used": fallback_used,
        }

    def _parse_with_pypdf(self, pdf_path: Path, fallback_error: str | None = None) -> dict[str, Any]:
        from pypdf import PdfReader

        reader = PdfReader(str(pdf_path))
        page_entries: list[dict[str, Any]] = []
        combined_text: list[str] = []
        for page_index, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            combined_text.append(page_text)
            page_entries.append(
                {
                    "page_no": page_index,
                    "text": page_text,
                    "markdown": page_text,
                }
            )
        pages = self._build_pages_with_chunks(page_entries)
        logs = ["Fallback parser pypdf completed."]
        if fallback_error:
            logs.append(f"Docling unavailable or failed: {truncate_text(fallback_error, 300)}")
        return {
            "engine": "pypdf",
            "fallback_reason": fallback_error,
            "pdf_name": pdf_path.name,
            "markdown": "\n\n".join(combined_text),
            "text": "\n".join(combined_text),
            "pages": pages,
            "logs": logs,
            "ocr_strategy": "pypdf-text-layer",
            "ocr_quality_score": round(self._score_ocr_text("\n".join(combined_text)), 4),
            "ocr_fallback_used": False,
        }

    def _build_docling_converter(self, scan_optimized: bool = False):
        from docling.document_converter import DocumentConverter

        try:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
            from docling.document_converter import PdfFormatOption
        except Exception:
            return DocumentConverter()

        pipeline_options = PdfPipelineOptions()
        pipeline_options.generate_page_images = True
        pipeline_options.generate_parsed_pages = True
        pipeline_options.images_scale = 2.0 if scan_optimized else 1.5
        if scan_optimized:
            pipeline_options.do_ocr = True
            pipeline_options.ocr_options = RapidOcrOptions(
                lang=["chinese", "english"],
                force_full_page_ocr=True,
                bitmap_area_threshold=0.05,
            )

        return DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
            }
        )

    def _extract_docling_page_entries(
        self,
        document: Any,
        scan_optimized: bool,
        page_image_dir: Path | None = None,
    ) -> tuple[list[dict[str, Any]], list[float], list[str], bool]:
        page_entries: list[dict[str, Any]] = []
        page_scores: list[float] = []
        page_logs: list[str] = []
        fallback_used = False
        raw_pages = getattr(document, "pages", None) or {}
        if not hasattr(raw_pages, "keys") or not raw_pages:
            return page_entries, page_scores, page_logs, fallback_used

        for page_no in sorted(raw_pages.keys()):
            page_text = (
                document.export_to_text(page_no=page_no, traverse_pictures=True)
                if hasattr(document, "export_to_text")
                else ""
            )
            page_markdown = document.export_to_markdown(
                page_no=page_no,
                traverse_pictures=True,
            )
            page_body = self._normalize_docling_page_text(page_text or page_markdown)
            quality = self._score_ocr_text(page_body)
            page_strategy = "docling-cn-fullpage-ocr" if scan_optimized else "docling-default"

            if scan_optimized and self._should_use_rapidocr_fallback(page_body, quality):
                fallback_text, fallback_quality, fallback_strategy = self._ocr_page_with_rapidocr(raw_pages[page_no])
                if fallback_quality > quality and fallback_text.strip():
                    page_body = fallback_text
                    page_markdown = fallback_text
                    quality = fallback_quality
                    page_strategy = fallback_strategy
                    fallback_used = True

            page_entries.append(
                {
                    "page_no": page_no,
                    "text": page_body,
                    "markdown": page_markdown or page_body,
                    "images": self._save_page_images(page_no, raw_pages[page_no], page_image_dir),
                }
            )
            page_scores.append(quality)
            page_logs.append(f"p{page_no}: {page_strategy} score={quality:.3f}")

        return page_entries, page_scores, page_logs, fallback_used

    def _save_page_images(self, page_no: int, page_obj: Any, page_image_dir: Path | None) -> list[dict[str, Any]]:
        if page_image_dir is None:
            return []
        page_image = getattr(getattr(page_obj, "image", None), "pil_image", None)
        if page_image is None and hasattr(page_obj, "get_image"):
            try:
                page_image = page_obj.get_image(scale=2.0)
            except Exception:
                page_image = None
        if page_image is None:
            return []
        page_image_dir.mkdir(parents=True, exist_ok=True)
        image_path = page_image_dir / f"page-{page_no:04d}.jpg"
        page_image.convert("RGB").save(image_path, format="JPEG", quality=90)
        return [
            {
                "type": "page_image",
                "path": str(Path("page_images") / image_path.name),
                "page_no": page_no,
            }
        ]

    def _looks_like_scanned_pdf(self, pdf_path: Path, sample_pages: int = 3) -> bool:
        try:
            from pypdf import PdfReader
        except Exception:
            return False

        reader = PdfReader(str(pdf_path))
        sample_count = min(sample_pages, len(reader.pages))
        if sample_count == 0:
            return False
        empty_count = 0
        for page in reader.pages[:sample_count]:
            text = (page.extract_text() or "").strip()
            if len(text) < 10:
                empty_count += 1
        return empty_count / sample_count >= 0.8

    def _document_needs_ocr_rescue(self, parsed: dict[str, Any]) -> bool:
        score = float(parsed.get("ocr_quality_score") or 0.0)
        if score < 0.28:
            return True
        pages = parsed.get("pages", [])[:3]
        if not pages:
            return False
        bad_pages = 0
        for page in pages:
            page_score = self._score_ocr_text(page.get("text", ""))
            if page_score < 0.24:
                bad_pages += 1
        return bad_pages >= max(1, len(pages) - 1)

    def _normalize_docling_page_text(self, text: str) -> str:
        if not text:
            return ""
        value = text.replace("\x0c", "\n")
        value = re.sub(r"[ \t\u3000]+", " ", value)
        value = re.sub(r"\n{3,}", "\n\n", value)
        return value.strip()

    def _score_ocr_text(self, text: str) -> float:
        chars = [ch for ch in (text or "") if not ch.isspace()]
        if not chars:
            return 0.0
        total = len(chars)
        cjk_count = sum(1 for ch in chars if self._is_cjk_char(ch))
        alnum_count = sum(1 for ch in chars if ch.isalnum())
        symbol_count = total - alnum_count - cjk_count
        cjk_ratio = cjk_count / total
        readable_ratio = (cjk_count + alnum_count) / total
        symbol_ratio = max(symbol_count, 0) / total
        weird_pattern_hits = len(
            re.findall(r"[*#]{2,}|[A-Z]{4,}|[A-Za-z0-9][*#/=-]{2,}|[*#/=-]{2,}[A-Za-z0-9]", text or "")
        )
        score = (0.78 * cjk_ratio) + (0.18 * readable_ratio) - (0.32 * symbol_ratio) - (0.06 * weird_pattern_hits)
        if cjk_count >= 20 and symbol_ratio < 0.2:
            score += 0.08
        return max(0.0, min(1.0, score))

    def _should_use_rapidocr_fallback(self, text: str, quality: float) -> bool:
        stripped = (text or "").strip()
        if not stripped:
            return True
        if quality < 0.22:
            return True
        non_space_len = len([ch for ch in stripped if not ch.isspace()])
        if non_space_len >= 40 and quality < 0.32:
            return True
        return False

    def _ocr_page_with_rapidocr(self, page_obj: Any) -> tuple[str, float, str]:
        page_image = getattr(getattr(page_obj, "image", None), "pil_image", None)
        if page_image is None and hasattr(page_obj, "get_image"):
            try:
                page_image = page_obj.get_image(scale=2.0)
            except Exception:
                page_image = None
        if page_image is None:
            return "", 0.0, "rapidocr-preprocessed-fallback"

        engine = self._get_rapidocr_engine()
        image_variants = [
            ("rapidocr-original-fallback", self._pil_to_numpy(page_image)),
            ("rapidocr-preprocessed-fallback", self._preprocess_ocr_image(page_image)),
        ]
        best_text = ""
        best_score = 0.0
        best_strategy = "rapidocr-preprocessed-fallback"
        for strategy, image in image_variants:
            try:
                ocr_res, _ = engine(image)
            except Exception:
                continue
            text = self._rapidocr_result_to_text(ocr_res)
            score = self._score_ocr_text(text)
            if score > best_score:
                best_text = text
                best_score = score
                best_strategy = strategy
        return best_text, best_score, best_strategy

    def _get_rapidocr_engine(self):
        if self._rapidocr_engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self._rapidocr_engine = RapidOCR(text_score=0.3)
        return self._rapidocr_engine

    def _preprocess_ocr_image(self, pil_image: Any):
        import cv2
        import numpy as np

        image = self._pil_to_numpy(pil_image)
        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        gray = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
        gray = cv2.fastNlMeansDenoising(gray, None, 12, 7, 21)
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        return cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            11,
        )

    def _pil_to_numpy(self, pil_image: Any):
        import numpy as np

        return np.array(pil_image.convert("RGB"))

    def _rapidocr_result_to_text(self, ocr_result: Any) -> str:
        if not ocr_result:
            return ""
        rows: list[tuple[float, float, float, str]] = []
        for item in ocr_result:
            if not isinstance(item, list) or len(item) < 2:
                continue
            box = item[0]
            text = str(item[1]).strip()
            if not text:
                continue
            if not isinstance(box, list) or not box:
                rows.append((0.0, 0.0, 0.0, text))
                continue
            xs = [float(point[0]) for point in box]
            ys = [float(point[1]) for point in box]
            rows.append((min(ys), min(xs), max(ys) - min(ys), text))
        if not rows:
            return ""
        rows.sort(key=lambda item: (item[0], item[1]))
        lines: list[str] = []
        current_line: list[str] = []
        current_y = rows[0][0]
        current_h = max(rows[0][2], 1.0)
        for y, _x, h, text in rows:
            if current_line and abs(y - current_y) > max(12.0, current_h * 0.7):
                lines.append(self._join_ocr_line_tokens(current_line))
                current_line = [text]
                current_y = y
                current_h = max(h, 1.0)
                continue
            current_line.append(text)
            current_y = (current_y + y) / 2
            current_h = max(current_h, h, 1.0)
        if current_line:
            lines.append(self._join_ocr_line_tokens(current_line))
        return "\n".join(line for line in lines if line.strip())

    def _join_ocr_line_tokens(self, tokens: list[str]) -> str:
        if not tokens:
            return ""
        if any(any(self._is_cjk_char(ch) for ch in token) for token in tokens):
            return "".join(tokens)
        return " ".join(tokens)

    def _is_cjk_char(self, value: str) -> bool:
        return "\u4e00" <= value <= "\u9fff"

    def _build_pages_with_chunks(self, page_entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
        pages = [
            {
                "page_no": entry["page_no"],
                "text": entry["text"],
                "markdown": entry["markdown"],
                "chunks": [],
                "tables": [],
                "images": list(entry.get("images", [])),
            }
            for entry in page_entries
        ]
        if not pages:
            return pages

        blocks = self._collect_semantic_blocks(pages)
        blocks = self._merge_cross_page_blocks(blocks)
        blocks = self._merge_short_blocks(blocks)
        chunks = self._finalize_blocks(blocks)

        page_lookup = {page["page_no"]: page for page in pages}
        counters: dict[int, int] = {}
        for chunk in chunks:
            page_no = chunk["page_no"]
            counters[page_no] = counters.get(page_no, 0) + 1
            page_lookup[page_no]["chunks"].append(
                {
                    "chunk_id": make_chunk_id(page_no, counters[page_no]),
                    "page_no": page_no,
                    "text": chunk["text"],
                    "preview": truncate_text(chunk["text"], 180),
                }
            )
        return pages

    def _collect_semantic_blocks(self, pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        blocks: list[dict[str, Any]] = []
        for page in pages:
            page_no = page["page_no"]
            page_text = page.get("text", "")
            page_blocks = [block.strip() for block in page_text.split("\n\n") if block.strip()]
            if not page_blocks and page_text.strip():
                page_blocks = [line.strip() for line in page_text.splitlines() if line.strip()]
            for block in page_blocks:
                normalized = self._normalize_chunk_text(block)
                if not normalized:
                    continue
                blocks.append(
                    {
                        "page_no": page_no,
                        "text": normalized,
                    }
                )
        return blocks

    def _merge_cross_page_blocks(self, blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not blocks:
            return []
        merged: list[dict[str, Any]] = [dict(blocks[0])]
        for current in blocks[1:]:
            previous = merged[-1]
            if current["page_no"] != previous["page_no"] and self._should_merge_page_boundary(previous["text"], current["text"]):
                previous["text"] = self._join_blocks(previous["text"], current["text"])
                continue
            merged.append(dict(current))
        return merged

    def _merge_short_blocks(self, blocks: list[dict[str, Any]], min_chars: int = 60) -> list[dict[str, Any]]:
        if not blocks:
            return []
        merged = [dict(block) for block in blocks]
        changed = True
        while changed and len(merged) > 1:
            changed = False
            next_blocks: list[dict[str, Any]] = []
            index = 0
            while index < len(merged):
                block = dict(merged[index])
                block_len = len(block["text"])
                if block_len >= min_chars:
                    next_blocks.append(block)
                    index += 1
                    continue

                prev_block = next_blocks[-1] if next_blocks else None
                next_block = merged[index + 1] if index + 1 < len(merged) else None
                if prev_block is None and next_block is None:
                    next_blocks.append(block)
                    index += 1
                    continue

                if next_block is not None and self._looks_like_standalone_heading(block["text"]):
                    merged_next = dict(next_block)
                    merged_next["text"] = self._join_blocks(block["text"], next_block["text"])
                    merged[index + 1] = merged_next
                    changed = True
                    index += 1
                    continue

                if prev_block is not None and self._should_attach_to_previous(prev_block["text"], block["text"]):
                    prev_block["text"] = self._join_blocks(prev_block["text"], block["text"])
                    changed = True
                    index += 1
                    continue

                if next_block is not None:
                    merged_next = dict(next_block)
                    merged_next["text"] = self._join_blocks(block["text"], next_block["text"])
                    merged[index + 1] = merged_next
                    changed = True
                    index += 1
                    continue

                assert prev_block is not None
                prev_block["text"] = self._join_blocks(prev_block["text"], block["text"])
                changed = True
                index += 1
            merged = next_blocks
        return merged

    def _finalize_blocks(self, blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        chunks: list[dict[str, Any]] = []
        for block in blocks:
            for piece in self._split_long_block(block["text"]):
                chunks.append(
                    {
                        "page_no": block["page_no"],
                        "text": piece,
                    }
                )
        return chunks

    def _normalize_chunk_text(self, text: str) -> str:
        value = (text or "").strip()
        if not value:
            return ""
        value = re.sub(r"\s*\n\s*", " ", value)
        value = re.sub(r"[ \t\u3000]+", " ", value)
        return value.strip()

    def _join_blocks(self, left: str, right: str) -> str:
        return self._normalize_chunk_text(f"{left}\n\n{right}")

    def _should_merge_page_boundary(self, left: str, right: str) -> bool:
        left = (left or "").strip()
        right = (right or "").strip()
        if not left or not right:
            return False
        if len(right) < 40 and (
            self._starts_with_continuation_marker(right) or not self._ends_with_terminal_punctuation(left)
        ):
            return True
        if not self._ends_with_terminal_punctuation(left) and not self._looks_like_standalone_heading(right):
            return True
        if self._starts_with_continuation_marker(right):
            return True
        return False

    def _should_attach_to_previous(self, previous: str, current: str) -> bool:
        current = (current or "").strip()
        if not previous:
            return False
        if self._starts_with_continuation_marker(current):
            return True
        if not self._ends_with_terminal_punctuation(previous):
            return True
        return len(current) <= 24

    def _ends_with_terminal_punctuation(self, text: str) -> bool:
        return bool(re.search(r"[。！？!?；;：:\"”’》】）)]\s*$", text or ""))

    def _starts_with_continuation_marker(self, text: str) -> bool:
        return bool(
            re.match(
                r"^[,，、】【）》」』”’\]\)\}:;：.!?！？…]|^(以及|并且|而且|但是|于是|因此|随后|其中|其中的)",
                text or "",
            )
        )

    def _looks_like_standalone_heading(self, text: str) -> bool:
        stripped = (text or "").strip()
        if not stripped:
            return False
        if len(stripped) <= 30 and not self._ends_with_terminal_punctuation(stripped):
            return True
        return bool(re.match(r'^["“][^"”]{1,30}["”]$', stripped))

    def _split_long_block(self, block: str, max_chars: int = 420, min_chars: int = 80) -> list[str]:
        text = (block or "").strip()
        if not text:
            return []
        if len(text) <= max_chars:
            return [text]

        paragraph_parts = [part.strip() for part in re.split(r"\n+", text) if part.strip()]
        sentence_parts: list[str] = []
        for part in paragraph_parts:
            if len(part) <= max_chars:
                sentence_parts.append(part)
                continue
            pieces = re.split(r"(?<=[。！？!?；;])", part)
            sentence_parts.extend(piece.strip() for piece in pieces if piece.strip())

        chunks: list[str] = []
        current = ""
        for piece in sentence_parts:
            if not current:
                current = piece
                continue
            candidate = f"{current}\n{piece}"
            if len(current) < min_chars:
                current = candidate
            elif len(candidate) <= max_chars:
                current = candidate
            else:
                chunks.append(current)
                current = piece
        if current:
            chunks.append(current)

        result: list[str] = []
        for chunk in chunks:
            if len(chunk) <= max_chars:
                result.append(chunk)
                continue
            for start in range(0, len(chunk), max_chars):
                result.append(chunk[start : start + max_chars].strip())
        return [item for item in result if item]
