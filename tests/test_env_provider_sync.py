from __future__ import annotations

import importlib
from pathlib import Path

from kg_tool.bootstrap import _sync_env_provider
from kg_tool.db import Database


def test_sync_env_provider_writes_config(monkeypatch, tmp_path: Path) -> None:
    db = Database(tmp_path / "app.db")
    monkeypatch.setenv("LLM_PROVIDER_NAME", "env-sync")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.com/v1")
    monkeypatch.setenv("LLM_API_KEY", "secret")
    monkeypatch.setenv("LLM_MODEL", "demo-model")
    monkeypatch.setenv("LLM_EXTRA_HEADERS_JSON", '{"X-Test":"1"}')
    monkeypatch.setenv("LLM_TEMPERATURE", "0.1")
    monkeypatch.setenv("LLM_MAX_TOKENS", "1024")
    monkeypatch.setenv("LLM_TIMEOUT_S", "90")

    import kg_tool.config as config

    config = importlib.reload(config)
    settings = config.get_provider_env_settings()
    assert settings.name == "env-sync"
    _sync_env_provider(db)

    provider = db.get_provider_config("env-sync")
    assert provider is not None
    assert provider.base_url == "https://example.com/v1"
    assert provider.model == "demo-model"
    assert provider.extra_headers == {"X-Test": "1"}
