from __future__ import annotations

import hashlib
import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(path: Path, payload: Any) -> Path:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return path


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def make_chunk_id(page_no: int, index: int) -> str:
    return f"p{page_no:04d}-c{index:04d}"


def sha1_text(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()


def stable_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def normalize_text(value: str) -> str:
    text = value or ""
    text = text.strip().lower()
    text = re.sub(r"[\u3000\s]+", " ", text)
    text = re.sub(r"[，。、“”‘’；：,.!?！【】（）()\\[\\]{}<>《》\"'`~·]", "", text)
    return text


def safe_label(name: str) -> str:
    return re.sub(r"[^0-9A-Za-z_]", "_", name)


def fingerprint_properties(properties: dict[str, Any]) -> str:
    if not properties:
        return ""
    items = sorted((str(k), str(v)) for k, v in properties.items() if v not in (None, "", [], {}))
    return "|".join(f"{k}:{v}" for k, v in items)


def truncate_text(text: str, limit: int = 240) -> str:
    value = (text or "").strip()
    if len(value) <= limit:
        return value
    return f"{value[: limit - 1]}…"
