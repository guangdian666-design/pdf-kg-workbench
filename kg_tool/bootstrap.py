from __future__ import annotations

from functools import lru_cache

from kg_tool.config import get_app_config, get_neo4j_settings, get_provider_env_settings
from kg_tool.db import Database
from kg_tool.models import ProviderConfig
from kg_tool.runtime_capabilities import detect_runtime_capabilities
from kg_tool.services.pipeline import PipelineService


def _sync_env_provider(db: Database) -> None:
    settings = get_provider_env_settings()
    if not settings.is_complete:
        return
    db.upsert_provider_config(
        ProviderConfig(
            name=settings.name,
            base_url=settings.base_url,
            api_key=settings.api_key,
            model=settings.model,
            extra_headers=settings.extra_headers,
            temperature=settings.temperature,
            max_tokens=settings.max_tokens,
            timeout_s=settings.timeout_s,
        )
    )


@lru_cache(maxsize=1)
def get_db() -> Database:
    config = get_app_config()
    db = Database(config.db_path)
    _sync_env_provider(db)
    return db


@lru_cache(maxsize=1)
def get_pipeline() -> PipelineService:
    config = get_app_config()
    db = get_db()
    neo4j_settings = get_neo4j_settings()
    return PipelineService(db=db, app_config=config, neo4j_settings=neo4j_settings)


@lru_cache(maxsize=1)
def get_runtime_capabilities():
    return detect_runtime_capabilities()
