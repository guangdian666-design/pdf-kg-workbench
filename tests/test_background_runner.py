from __future__ import annotations

import sys
from pathlib import Path

import kg_tool.task_runner as task_runner
from kg_tool.config import AppConfig, Neo4jSettings
from kg_tool.db import Database
from kg_tool.models import ProviderConfig
from kg_tool.services.pipeline import PipelineService


def _build_pipeline(tmp_path: Path) -> tuple[Database, PipelineService]:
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
    )
    return db, pipeline


def test_start_task_background_launches_runner(monkeypatch, tmp_path: Path) -> None:
    db, pipeline = _build_pipeline(tmp_path)
    task_id = pipeline.create_task(
        title="background",
        pdf_bytes=b"%PDF-1.4\n%mock\n",
        pdf_name="sample.pdf",
        ontology_bytes=b"<rdf:RDF xmlns:rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#'/>",
        ontology_name="sample.rdf",
        provider_name="demo",
    )

    captured: dict[str, object] = {}

    class _DummyPopen:
        def __init__(self, *args, **kwargs) -> None:
            captured["args"] = args
            captured["kwargs"] = kwargs

    monkeypatch.setattr("kg_tool.services.pipeline.subprocess.Popen", _DummyPopen)

    log_path = pipeline.start_task_background(task_id, "fusion")

    task = db.get_task(task_id)
    assert task is not None
    assert task.status == "running"
    assert task.current_stage == "fusion"
    stage = next(item for item in db.list_stage_records(task_id) if item.stage_name == "fusion")
    assert stage.status == "running"
    assert log_path.exists()

    cmd = captured["args"][0]
    assert cmd[:3] == [sys.executable, "-m", "kg_tool.task_runner"]
    assert "--task-id" in cmd
    assert task_id in cmd
    assert cmd[-2:] == ["--start-stage", "fusion"]
    assert captured["kwargs"]["cwd"] == pipeline.project_root
    assert captured["kwargs"]["start_new_session"] is True


def test_task_runner_main_runs_pipeline(monkeypatch) -> None:
    seen: dict[str, str] = {}

    class _DummyPipeline:
        def run_task(self, task_id: str, start_stage: str) -> None:
            seen["task_id"] = task_id
            seen["start_stage"] = start_stage

    monkeypatch.setattr(task_runner, "get_pipeline", lambda: _DummyPipeline())

    exit_code = task_runner.main(["--task-id", "task-1", "--start-stage", "graph_write"])

    assert exit_code == 0
    assert seen == {"task_id": "task-1", "start_stage": "graph_write"}
