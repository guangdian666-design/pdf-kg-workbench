from __future__ import annotations

import time
from pathlib import Path

from kg_tool.config import AppConfig, Neo4jSettings
from kg_tool.db import Database
from kg_tool.models import ProviderConfig
from kg_tool.services.pipeline import PipelineService


def _build_pipeline(tmp_path: Path, heartbeat_interval_s: float = 0.01) -> tuple[Database, PipelineService]:
    app_config = AppConfig(
        data_dir=tmp_path / "data",
        tasks_dir=tmp_path / "tasks",
        db_path=tmp_path / "data" / "app.db",
    )
    app_config.data_dir.mkdir(parents=True, exist_ok=True)
    app_config.tasks_dir.mkdir(parents=True, exist_ok=True)
    db = Database(app_config.db_path)
    db.upsert_provider_config(
        ProviderConfig(
            name="demo",
            base_url="https://example.com/v1",
            api_key="k",
            model="m",
        )
    )
    pipeline = PipelineService(
        db=db,
        app_config=app_config,
        neo4j_settings=Neo4jSettings(),
        heartbeat_interval_s=heartbeat_interval_s,
        stale_after_seconds=60,
    )
    return db, pipeline


def test_run_task_heartbeat_touches_long_stage(monkeypatch, tmp_path: Path) -> None:
    db, pipeline = _build_pipeline(tmp_path)
    task_id = pipeline.create_task(
        title="heartbeat",
        pdf_bytes=b"%PDF-1.4\n%mock\n",
        pdf_name="sample.pdf",
        ontology_bytes=b"<rdf:RDF xmlns:rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#'/>",
        ontology_name="sample.rdf",
        provider_name="demo",
    )

    touch_count = {"pdf_parse": 0}
    original_touch_task = db.touch_task

    def _touch_task(task_id_arg: str, current_stage: str | None = None) -> None:
        if current_stage == "pdf_parse":
            touch_count["pdf_parse"] += 1
        original_touch_task(task_id_arg, current_stage=current_stage)

    def _run_stage(stage_name: str, task_id_arg: str, layout: dict[str, Path], _provider) -> tuple[Path, int, int, dict]:
        artifact_path = layout["artifacts"] / f"{stage_name}.json"
        artifact_path.write_text("{}", encoding="utf-8")
        if stage_name == "pdf_parse":
            time.sleep(0.05)
        return artifact_path, 0, 0, {}

    monkeypatch.setattr(db, "touch_task", _touch_task)
    monkeypatch.setattr(pipeline, "_run_stage", _run_stage)

    pipeline.run_task(task_id)

    task = db.get_task(task_id)
    assert task is not None
    assert task.status == "completed"
    assert touch_count["pdf_parse"] > 1


def test_reconcile_running_tasks_skips_recent_task_without_artifact(tmp_path: Path) -> None:
    db, pipeline = _build_pipeline(tmp_path, heartbeat_interval_s=0.01)
    task_id = pipeline.create_task(
        title="recent-running",
        pdf_bytes=b"%PDF-1.4\n%mock\n",
        pdf_name="sample.pdf",
        ontology_bytes=b"<rdf:RDF xmlns:rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#'/>",
        ontology_name="sample.rdf",
        provider_name="demo",
    )

    db.update_task_status(task_id, "running", current_stage="pdf_parse", last_error=None)

    repaired = pipeline.reconcile_running_tasks(stale_after_seconds=60)
    task = db.get_task(task_id)

    assert repaired == []
    assert task is not None
    assert task.status == "running"
