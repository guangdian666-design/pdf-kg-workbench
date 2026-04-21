from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from kg_tool.models import PromptTemplateConfig, ProviderConfig, StageRecord, TaskRecord
from kg_tool.prompt_templates import build_builtin_prompt_config


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Database:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def init(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS provider_configs (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE,
                    base_url TEXT NOT NULL,
                    api_key TEXT NOT NULL,
                    model TEXT NOT NULL,
                    extra_headers_json TEXT NOT NULL DEFAULT '{}',
                    temperature REAL NOT NULL DEFAULT 0,
                    max_tokens INTEGER NOT NULL DEFAULT 3000,
                    timeout_s INTEGER NOT NULL DEFAULT 120,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    pdf_name TEXT NOT NULL,
                    ontology_name TEXT NOT NULL,
                    provider_name TEXT NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'runtime',
                    status TEXT NOT NULL,
                    current_stage TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    last_error TEXT,
                    task_dir TEXT NOT NULL,
                    review_summary_json TEXT NOT NULL DEFAULT '{}',
                    run_ready INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS stages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL,
                    stage_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT,
                    duration_ms INTEGER,
                    item_count INTEGER,
                    warning_count INTEGER,
                    error_message TEXT,
                    artifact_path TEXT,
                    metrics_json TEXT NOT NULL DEFAULT '{}',
                    UNIQUE(task_id, stage_name)
                );

                CREATE TABLE IF NOT EXISTS task_artifacts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL,
                    stage_name TEXT NOT NULL,
                    artifact_type TEXT NOT NULL,
                    path TEXT NOT NULL,
                    meta_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS reviews (
                    id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    review_type TEXT NOT NULL,
                    stage_name TEXT NOT NULL,
                    subject_key TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(task_id, stage_name, review_type, subject_key)
                );

                CREATE TABLE IF NOT EXISTS prompt_templates (
                    scope TEXT PRIMARY KEY,
                    system_prompt_template TEXT NOT NULL,
                    user_prompt_template TEXT NOT NULL,
                    version TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'global_default',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS task_prompt_templates (
                    task_id TEXT PRIMARY KEY,
                    system_prompt_template TEXT NOT NULL,
                    user_prompt_template TEXT NOT NULL,
                    version TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'task_override',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            self._ensure_column(conn, "tasks", "run_ready", "INTEGER NOT NULL DEFAULT 0")
            self._ensure_column(conn, "tasks", "mode", "TEXT NOT NULL DEFAULT 'runtime'")

    def upsert_provider_config(self, config: ProviderConfig) -> None:
        now = utcnow()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO provider_configs (
                    id, name, base_url, api_key, model, extra_headers_json,
                    temperature, max_tokens, timeout_s, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    base_url=excluded.base_url,
                    api_key=excluded.api_key,
                    model=excluded.model,
                    extra_headers_json=excluded.extra_headers_json,
                    temperature=excluded.temperature,
                    max_tokens=excluded.max_tokens,
                    timeout_s=excluded.timeout_s,
                    updated_at=excluded.updated_at
                """,
                (
                    str(uuid.uuid4()),
                    config.name,
                    config.base_url,
                    config.api_key,
                    config.model,
                    json.dumps(config.extra_headers, ensure_ascii=False),
                    config.temperature,
                    config.max_tokens,
                    config.timeout_s,
                    config.created_at.isoformat() if config.created_at else now,
                    now,
                ),
            )

    def list_provider_configs(self) -> list[ProviderConfig]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM provider_configs ORDER BY updated_at DESC"
            ).fetchall()
        return [
            ProviderConfig(
                name=row["name"],
                base_url=row["base_url"],
                api_key=row["api_key"],
                model=row["model"],
                extra_headers=json.loads(row["extra_headers_json"]),
                temperature=row["temperature"],
                max_tokens=row["max_tokens"],
                timeout_s=row["timeout_s"],
                created_at=datetime.fromisoformat(row["created_at"]),
                updated_at=datetime.fromisoformat(row["updated_at"]),
            )
            for row in rows
        ]

    def get_provider_config(self, name: str) -> ProviderConfig | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM provider_configs WHERE name = ?",
                (name,),
            ).fetchone()
        if row is None:
            return None
        return ProviderConfig(
            name=row["name"],
            base_url=row["base_url"],
            api_key=row["api_key"],
            model=row["model"],
            extra_headers=json.loads(row["extra_headers_json"]),
            temperature=row["temperature"],
            max_tokens=row["max_tokens"],
            timeout_s=row["timeout_s"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    def get_global_prompt_template(self) -> PromptTemplateConfig:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM prompt_templates WHERE scope = 'global_default'"
            ).fetchone()
        if row is None:
            config = build_builtin_prompt_config()
            config.source = "builtin_default"
            return config
        return PromptTemplateConfig(
            system_prompt_template=row["system_prompt_template"],
            user_prompt_template=row["user_prompt_template"],
            version=row["version"],
            updated_at=row["updated_at"],
            source=row["source"],
        )

    def upsert_global_prompt_template(self, config: PromptTemplateConfig) -> None:
        now = utcnow()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO prompt_templates (
                    scope, system_prompt_template, user_prompt_template, version, source, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(scope) DO UPDATE SET
                    system_prompt_template=excluded.system_prompt_template,
                    user_prompt_template=excluded.user_prompt_template,
                    version=excluded.version,
                    source=excluded.source,
                    updated_at=excluded.updated_at
                """,
                (
                    "global_default",
                    config.system_prompt_template,
                    config.user_prompt_template,
                    config.version,
                    config.source,
                    config.updated_at or now,
                ),
            )

    def get_task_prompt_template(self, task_id: str) -> PromptTemplateConfig | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM task_prompt_templates WHERE task_id = ?",
                (task_id,),
            ).fetchone()
        if row is None:
            return None
        return PromptTemplateConfig(
            system_prompt_template=row["system_prompt_template"],
            user_prompt_template=row["user_prompt_template"],
            version=row["version"],
            updated_at=row["updated_at"],
            source=row["source"],
        )

    def upsert_task_prompt_template(self, task_id: str, config: PromptTemplateConfig) -> None:
        now = utcnow()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO task_prompt_templates (
                    task_id, system_prompt_template, user_prompt_template, version, source, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(task_id) DO UPDATE SET
                    system_prompt_template=excluded.system_prompt_template,
                    user_prompt_template=excluded.user_prompt_template,
                    version=excluded.version,
                    source=excluded.source,
                    updated_at=excluded.updated_at
                """,
                (
                    task_id,
                    config.system_prompt_template,
                    config.user_prompt_template,
                    config.version,
                    config.source,
                    now,
                    config.updated_at or now,
                ),
            )

    def create_task(
        self,
        title: str,
        pdf_name: str,
        ontology_name: str,
        provider_name: str,
        task_dir: str,
        mode: str = "runtime",
    ) -> str:
        task_id = str(uuid.uuid4())
        now = utcnow()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO tasks (
                    task_id, title, pdf_name, ontology_name, provider_name, mode, status,
                    current_stage, created_at, updated_at, last_error, task_dir,
                    review_summary_json, run_ready
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    title,
                    pdf_name,
                    ontology_name,
                    provider_name,
                    mode,
                    "created",
                    None,
                    now,
                    now,
                    None,
                    task_dir,
                    "{}",
                    0,
                ),
            )
            for stage in ("pdf_parse", "extraction", "fusion", "graph_write"):
                conn.execute(
                    """
                    INSERT INTO stages (task_id, stage_name, status, metrics_json)
                    VALUES (?, ?, ?, ?)
                    """,
                    (task_id, stage, "pending", "{}"),
                )
        return task_id

    def list_tasks(self) -> list[TaskRecord]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM tasks ORDER BY updated_at DESC"
            ).fetchall()
        return [self._row_to_task(row) for row in rows]

    def get_task(self, task_id: str) -> TaskRecord | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
        return self._row_to_task(row) if row else None

    def update_task_status(
        self,
        task_id: str,
        status: str,
        current_stage: str | None = None,
        last_error: str | None = None,
        review_summary: dict[str, Any] | None = None,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE tasks
                SET status = ?,
                    current_stage = ?,
                    last_error = ?,
                    review_summary_json = COALESCE(?, review_summary_json),
                    updated_at = ?
                WHERE task_id = ?
                """,
                (
                    status,
                    current_stage,
                    last_error,
                    json.dumps(review_summary, ensure_ascii=False)
                    if review_summary is not None
                    else None,
                    utcnow(),
                    task_id,
                ),
            )

    def touch_task(self, task_id: str, current_stage: str | None = None) -> None:
        with self.connect() as conn:
            if current_stage is None:
                conn.execute(
                    """
                    UPDATE tasks
                    SET updated_at = ?
                    WHERE task_id = ?
                    """,
                    (utcnow(), task_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE tasks
                    SET current_stage = ?, updated_at = ?
                    WHERE task_id = ?
                    """,
                    (current_stage, utcnow(), task_id),
                )

    def set_task_run_ready(self, task_id: str, run_ready: bool) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE tasks
                SET run_ready = ?, updated_at = ?
                WHERE task_id = ?
                """,
                (1 if run_ready else 0, utcnow(), task_id),
            )

    def update_task_dir(self, task_id: str, task_dir: str) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE tasks
                SET task_dir = ?, updated_at = ?
                WHERE task_id = ?
                """,
                (task_dir, utcnow(), task_id),
            )

    def upsert_stage(self, stage: StageRecord) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO stages (
                    task_id, stage_name, status, started_at, finished_at, duration_ms,
                    item_count, warning_count, error_message, artifact_path, metrics_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(task_id, stage_name) DO UPDATE SET
                    status=excluded.status,
                    started_at=excluded.started_at,
                    finished_at=excluded.finished_at,
                    duration_ms=excluded.duration_ms,
                    item_count=excluded.item_count,
                    warning_count=excluded.warning_count,
                    error_message=excluded.error_message,
                    artifact_path=excluded.artifact_path,
                    metrics_json=excluded.metrics_json
                """,
                (
                    stage.task_id,
                    stage.stage_name,
                    stage.status,
                    stage.started_at,
                    stage.finished_at,
                    stage.duration_ms,
                    stage.item_count,
                    stage.warning_count,
                    stage.error_message,
                    stage.artifact_path,
                    json.dumps(stage.metrics, ensure_ascii=False),
                ),
            )

    def list_stage_records(self, task_id: str) -> list[StageRecord]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM stages WHERE task_id = ? ORDER BY id ASC",
                (task_id,),
            ).fetchall()
        return [self._row_to_stage(row) for row in rows]

    def add_artifact(
        self,
        task_id: str,
        stage_name: str,
        artifact_type: str,
        path: str,
        meta: dict[str, Any] | None = None,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO task_artifacts (
                    task_id, stage_name, artifact_type, path, meta_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    stage_name,
                    artifact_type,
                    path,
                    json.dumps(meta or {}, ensure_ascii=False),
                    utcnow(),
                ),
            )

    def list_artifacts(self, task_id: str, stage_name: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM task_artifacts WHERE task_id = ?"
        params: list[Any] = [task_id]
        if stage_name:
            query += " AND stage_name = ?"
            params.append(stage_name)
        query += " ORDER BY created_at DESC"
        with self.connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(row) | {"meta": json.loads(row["meta_json"])} for row in rows]

    def upsert_review(
        self,
        task_id: str,
        review_type: str,
        stage_name: str,
        subject_key: str,
        status: str,
        payload: dict[str, Any],
    ) -> None:
        now = utcnow()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO reviews (
                    id, task_id, review_type, stage_name, subject_key, status,
                    payload_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(task_id, stage_name, review_type, subject_key) DO UPDATE SET
                    status=excluded.status,
                    payload_json=excluded.payload_json,
                    updated_at=excluded.updated_at
                """,
                (
                    str(uuid.uuid4()),
                    task_id,
                    review_type,
                    stage_name,
                    subject_key,
                    status,
                    json.dumps(payload, ensure_ascii=False),
                    now,
                    now,
                ),
            )

    def list_reviews(self, task_id: str, stage_name: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM reviews WHERE task_id = ?"
        params: list[Any] = [task_id]
        if stage_name:
            query += " AND stage_name = ?"
            params.append(stage_name)
        query += " ORDER BY updated_at DESC"
        with self.connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(row) | {"payload": json.loads(row["payload_json"])} for row in rows]

    def clear_reviews(self, task_id: str, stage_name: str, review_type: str | None = None) -> None:
        query = "DELETE FROM reviews WHERE task_id = ? AND stage_name = ?"
        params: list[Any] = [task_id, stage_name]
        if review_type:
            query += " AND review_type = ?"
            params.append(review_type)
        with self.connect() as conn:
            conn.execute(query, params)

    def _row_to_task(self, row: sqlite3.Row) -> TaskRecord:
        return TaskRecord(
            task_id=row["task_id"],
            title=row["title"],
            pdf_name=row["pdf_name"],
            ontology_name=row["ontology_name"],
            provider_name=row["provider_name"],
            mode=row["mode"] if "mode" in row.keys() else "runtime",
            status=row["status"],
            current_stage=row["current_stage"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            last_error=row["last_error"],
            task_dir=row["task_dir"],
            review_summary=json.loads(row["review_summary_json"]),
            run_ready=bool(row["run_ready"]) if "run_ready" in row.keys() else False,
        )

    def _ensure_column(
        self,
        conn: sqlite3.Connection,
        table_name: str,
        column_name: str,
        column_def: str,
    ) -> None:
        rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
        if any(row["name"] == column_name for row in rows):
            return
        conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_def}")

    def _row_to_stage(self, row: sqlite3.Row) -> StageRecord:
        return StageRecord(
            task_id=row["task_id"],
            stage_name=row["stage_name"],
            status=row["status"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            duration_ms=row["duration_ms"],
            item_count=row["item_count"],
            warning_count=row["warning_count"],
            error_message=row["error_message"],
            artifact_path=row["artifact_path"],
            metrics=json.loads(row["metrics_json"]),
        )
