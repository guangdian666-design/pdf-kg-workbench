from __future__ import annotations

from pathlib import Path

from kg_tool.config import AppConfig, Neo4jSettings
from kg_tool.db import Database
from kg_tool.demo_data import DEMO_PROVIDER_NAME
from kg_tool.models import DemoGraphPreview, ExtractionPayload
from kg_tool.services.pipeline import PipelineService
from kg_tool.utils import load_json


def _build_pipeline(tmp_path: Path) -> tuple[Database, PipelineService]:
    app_config = AppConfig(
        data_dir=tmp_path / "data",
        tasks_dir=tmp_path / "tasks",
        db_path=tmp_path / "data" / "app.db",
    )
    app_config.data_dir.mkdir(parents=True, exist_ok=True)
    app_config.tasks_dir.mkdir(parents=True, exist_ok=True)
    db = Database(app_config.db_path)
    pipeline = PipelineService(
        db=db,
        app_config=app_config,
        neo4j_settings=Neo4jSettings(),
    )
    return db, pipeline


def test_create_demo_task_marks_mode_and_provider(tmp_path: Path) -> None:
    db, pipeline = _build_pipeline(tmp_path)

    task_id = pipeline.create_demo_task()

    task = db.get_task(task_id)
    assert task is not None
    assert task.mode == "demo"
    assert task.provider_name == DEMO_PROVIDER_NAME
    assert task.run_ready is True
    assert (Path(task.task_dir) / "input" / task.pdf_name).exists()
    assert (Path(task.task_dir) / "input" / task.ontology_name).exists()


def test_demo_run_creates_valid_extraction_payload(tmp_path: Path) -> None:
    db, pipeline = _build_pipeline(tmp_path)
    task_id = pipeline.create_demo_task()

    pipeline.run_task(task_id, "pdf_parse")

    task = db.get_task(task_id)
    assert task is not None
    extraction_path = Path(task.task_dir) / "artifacts" / "extraction_payload.json"
    payload = ExtractionPayload.model_validate(load_json(extraction_path))
    assert payload.stage_metrics["extraction_engine"] == "demo"
    assert payload.entities
    assert payload.relations
    assert any(entity.ontology_class == "Food" for entity in payload.entities)


def test_demo_run_creates_graph_preview_json(tmp_path: Path) -> None:
    db, pipeline = _build_pipeline(tmp_path)
    task_id = pipeline.create_demo_task()

    pipeline.run_task(task_id)

    task = db.get_task(task_id)
    assert task is not None
    preview_path = Path(task.task_dir) / "artifacts" / "demo_graph_preview.json"
    preview = DemoGraphPreview.model_validate(load_json(preview_path))
    assert preview.summary["graph_target"] == "demo_preview"
    assert preview.nodes
    assert preview.documents
