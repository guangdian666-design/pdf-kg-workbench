from __future__ import annotations

from pathlib import Path

from kg_tool.config import AppConfig, Neo4jSettings
from kg_tool.db import Database
from kg_tool.models import ProviderConfig, StageRecord
from kg_tool.services.extraction import ExtractionService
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


def test_touch_task_refreshes_timestamp(tmp_path: Path) -> None:
    db, pipeline = _build_pipeline(tmp_path)
    task_id = pipeline.create_task(
        title="touch",
        pdf_bytes=b"%PDF-1.4\n%mock\n",
        pdf_name="sample.pdf",
        ontology_bytes=b"<rdf:RDF xmlns:rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#'/>",
        ontology_name="sample.rdf",
        provider_name="demo",
    )
    before = db.get_task(task_id)
    assert before is not None
    db.touch_task(task_id, current_stage="extraction")
    after = db.get_task(task_id)
    assert after is not None
    assert after.current_stage == "extraction"
    assert after.updated_at >= before.updated_at


def test_reconcile_running_tasks_marks_stale_task_failed(tmp_path: Path) -> None:
    db, pipeline = _build_pipeline(tmp_path)
    task_id = pipeline.create_task(
        title="stale",
        pdf_bytes=b"%PDF-1.4\n%mock\n",
        pdf_name="sample.pdf",
        ontology_bytes=b"<rdf:RDF xmlns:rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#'/>",
        ontology_name="sample.rdf",
        provider_name="demo",
    )
    db.update_task_status(task_id, "running", current_stage="extraction", last_error=None)
    with db.connect() as conn:
        conn.execute("UPDATE tasks SET updated_at = '2000-01-01T00:00:00+00:00' WHERE task_id = ?", (task_id,))
    repaired = pipeline.reconcile_running_tasks(stale_after_seconds=1)
    task = db.get_task(task_id)
    assert task is not None
    assert task_id in repaired
    assert task.status == "failed"
    assert task.last_error == "任务运行已中断，状态已自动修复"
    stage = next(item for item in db.list_stage_records(task_id) if item.stage_name == "extraction")
    assert stage.status == "failed"


def test_reconcile_running_tasks_marks_completed_when_all_stages_done(tmp_path: Path) -> None:
    db, pipeline = _build_pipeline(tmp_path)
    task_id = pipeline.create_task(
        title="completed-fix",
        pdf_bytes=b"%PDF-1.4\n%mock\n",
        pdf_name="sample.pdf",
        ontology_bytes=b"<rdf:RDF xmlns:rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#'/>",
        ontology_name="sample.rdf",
        provider_name="demo",
    )
    db.update_task_status(task_id, "running", current_stage="graph_write", last_error=None)
    for stage_name in ("pdf_parse", "extraction", "fusion", "graph_write"):
        db.upsert_stage(StageRecord(task_id=task_id, stage_name=stage_name, status="completed"))
    repaired = pipeline.reconcile_running_tasks(stale_after_seconds=1)
    task = db.get_task(task_id)
    assert task is not None
    assert task_id in repaired
    assert task.status == "completed"


def test_extraction_progress_callback_called_per_chunk() -> None:
    service = ExtractionService()
    events: list[tuple[str, str]] = []
    parsed_pdf = {
        "pages": [
            {
                "page_no": 1,
                "chunks": [
                    {"chunk_id": "p0001-c0001", "page_no": 1, "text": "示例一"},
                    {"chunk_id": "p0001-c0002", "page_no": 1, "text": "示例二"},
                ],
            }
        ]
    }
    for chunk in service._collect_chunks(parsed_pdf):
        events.append((chunk["chunk_id"], "completed"))
    assert events == [("p0001-c0001", "completed"), ("p0001-c0002", "completed")]
