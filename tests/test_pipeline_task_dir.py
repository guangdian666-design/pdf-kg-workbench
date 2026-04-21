from __future__ import annotations

from pathlib import Path

from kg_tool.config import AppConfig, Neo4jSettings
from kg_tool.db import Database
from kg_tool.models import ProviderConfig
from kg_tool.services.pipeline import PipelineService


def test_create_task_uses_task_id_directory(tmp_path: Path) -> None:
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
            extra_headers={},
            temperature=0.0,
            max_tokens=256,
            timeout_s=30,
        )
    )
    pipeline = PipelineService(
        db=db,
        app_config=app_config,
        neo4j_settings=Neo4jSettings(),
    )
    task_id = pipeline.create_task(
        title="demo",
        pdf_bytes=b"%PDF-1.4\n%mock\n",
        pdf_name="sample.pdf",
        ontology_bytes=b"<rdf:RDF xmlns:rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#'/>",
        ontology_name="sample.rdf",
        provider_name="demo",
    )

    task = db.get_task(task_id)
    assert task is not None
    task_dir = Path(task.task_dir)
    assert task_dir.name == task_id
    assert (task_dir / "input" / "sample.pdf").exists()
    assert (task_dir / "input" / "sample.rdf").exists()
    assert task.run_ready is True
