from __future__ import annotations

from pathlib import Path

from kg_tool.config import AppConfig, Neo4jSettings
from kg_tool.db import Database
from kg_tool.models import PromptTemplateConfig, ProviderConfig
from kg_tool.prompt_templates import (
    build_builtin_prompt_config,
    render_prompt_template,
)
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
    db.upsert_provider_config(
        ProviderConfig(
            name="prompt-test",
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


def test_builtin_prompt_config_is_available_by_default(tmp_path: Path) -> None:
    db = Database(tmp_path / "app.db")
    prompt = db.get_global_prompt_template()
    builtin = build_builtin_prompt_config()
    assert prompt.system_prompt_template == builtin.system_prompt_template
    assert prompt.user_prompt_template == builtin.user_prompt_template


def test_task_prompt_snapshot_is_frozen_after_creation(tmp_path: Path) -> None:
    db, pipeline = _build_pipeline(tmp_path)
    pipeline.save_global_prompt_template(
        PromptTemplateConfig(
            system_prompt_template="global system {{chunk_text}}",
            user_prompt_template="global user {{chunk_id}}",
            version="global-v1",
            source="global_default",
        )
    )
    task_id = pipeline.create_task(
        title="prompt snapshot",
        pdf_bytes=b"%PDF-1.4\n%mock\n",
        pdf_name="sample.pdf",
        ontology_bytes=b"<rdf:RDF xmlns:rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#'/>",
        ontology_name="sample.rdf",
        provider_name="prompt-test",
        prompt_config=PromptTemplateConfig(
            system_prompt_template="task system {{chunk_text}}",
            user_prompt_template="task user {{chunk_id}}",
            version="global-v1",
            source="global_default",
        ),
    )
    pipeline.save_global_prompt_template(
        PromptTemplateConfig(
            system_prompt_template="new global system {{chunk_text}}",
            user_prompt_template="new global user {{chunk_id}}",
            version="global-v2",
            source="global_default",
        )
    )

    prompt = pipeline.get_task_prompt_template(task_id)
    prompt_json = load_json(Path(db.get_task(task_id).task_dir) / "artifacts" / "prompt_config.json")
    assert prompt.source == "task_override"
    assert prompt.system_prompt_template == "task system {{chunk_text}}"
    assert prompt_json["system_prompt_template"] == "task system {{chunk_text}}"


def test_builtin_prompt_version_is_preserved_in_task_snapshot(tmp_path: Path) -> None:
    db, pipeline = _build_pipeline(tmp_path)
    builtin = build_builtin_prompt_config()
    task_id = pipeline.create_task(
        title="builtin version",
        pdf_bytes=b"%PDF-1.4\n%mock\n",
        pdf_name="sample.pdf",
        ontology_bytes=b"<rdf:RDF xmlns:rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#'/>",
        ontology_name="sample.rdf",
        provider_name="prompt-test",
        prompt_config=builtin,
    )

    prompt = pipeline.get_task_prompt_template(task_id)
    prompt_json = load_json(Path(db.get_task(task_id).task_dir) / "artifacts" / "prompt_config.json")
    assert prompt.version == builtin.version
    assert prompt_json["version"] == builtin.version


def test_prompt_template_renders_supported_variables() -> None:
    rendered = render_prompt_template(
        "chunk={{chunk_id}} page={{page_no}} text={{chunk_text}} ontology={{ontology_subset_json}}",
        {
            "chunk_id": "p1-c1",
            "page_no": 1,
            "chunk_text": "示例文本",
            "ontology_subset_json": {"classes": [{"local_name": "Food"}]},
        },
    )
    assert "p1-c1" in rendered
    assert "示例文本" in rendered
    assert '"Food"' in rendered
