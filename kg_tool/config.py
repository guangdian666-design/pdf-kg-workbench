from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from kg_tool.constants import DATA_DIR, DB_PATH, TASKS_DIR

load_dotenv()


@dataclass(slots=True)
class AppConfig:
    data_dir: Path = DATA_DIR
    tasks_dir: Path = TASKS_DIR
    db_path: Path = DB_PATH


@dataclass(slots=True)
class Neo4jSettings:
    uri: str = os.getenv("NEO4J_URI", "")
    username: str = os.getenv("NEO4J_USERNAME", "")
    password: str = os.getenv("NEO4J_PASSWORD", "")
    database: str = os.getenv("NEO4J_DATABASE", "")

    @property
    def is_complete(self) -> bool:
        return all([self.uri, self.username, self.password, self.database])


@dataclass(slots=True)
class ProviderEnvSettings:
    name: str = os.getenv("LLM_PROVIDER_NAME", "env_default")
    base_url: str = os.getenv("LLM_BASE_URL", "")
    api_key: str = os.getenv("LLM_API_KEY", "")
    model: str = os.getenv("LLM_MODEL", "")
    extra_headers_raw: str = os.getenv("LLM_EXTRA_HEADERS_JSON", "{}")
    temperature: float = float(os.getenv("LLM_TEMPERATURE", "0"))
    max_tokens: int = int(os.getenv("LLM_MAX_TOKENS", "3000"))
    timeout_s: int = int(os.getenv("LLM_TIMEOUT_S", "120"))

    @property
    def is_complete(self) -> bool:
        return all([self.base_url, self.api_key, self.model])

    @property
    def extra_headers(self) -> dict[str, str]:
        try:
            value = json.loads(self.extra_headers_raw or "{}")
        except json.JSONDecodeError:
            return {}
        if isinstance(value, dict):
            return {str(key): str(val) for key, val in value.items()}
        return {}


def get_app_config() -> AppConfig:
    config = AppConfig()
    config.data_dir.mkdir(parents=True, exist_ok=True)
    config.tasks_dir.mkdir(parents=True, exist_ok=True)
    return config


def get_neo4j_settings() -> Neo4jSettings:
    return Neo4jSettings()


def get_provider_env_settings() -> ProviderEnvSettings:
    return ProviderEnvSettings()
