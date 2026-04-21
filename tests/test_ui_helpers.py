from __future__ import annotations

from pathlib import Path

from kg_tool.ui import resolve_page_image_path


def test_resolve_page_image_path_returns_existing_page_image(tmp_path) -> None:
    artifacts_dir = tmp_path
    image_dir = artifacts_dir / "page_images"
    image_dir.mkdir()
    image_path = image_dir / "page-0001.jpg"
    image_path.write_bytes(b"fake-image")

    page_data = {
        "page_no": 1,
        "images": [
            {
                "type": "page_image",
                "path": "page_images/page-0001.jpg",
                "page_no": 1,
            }
        ],
    }

    assert resolve_page_image_path(artifacts_dir, page_data) == image_path


def test_resolve_page_image_path_returns_none_when_image_missing(tmp_path) -> None:
    page_data = {
        "page_no": 1,
        "images": [
            {
                "type": "page_image",
                "path": "page_images/page-0001.jpg",
                "page_no": 1,
            }
        ],
    }

    assert resolve_page_image_path(Path(tmp_path), page_data) is None
