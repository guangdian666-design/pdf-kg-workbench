from __future__ import annotations

import subprocess
import sys
import threading
from contextlib import contextmanager
from datetime import datetime
from datetime import timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from kg_tool.config import AppConfig, Neo4jSettings
from kg_tool.constants import STAGES
from kg_tool.db import Database
from kg_tool.demo_data import (
    DEMO_ONTOLOGY_NAME,
    DEMO_ONTOLOGY_RDF,
    DEMO_PDF_BYTES,
    DEMO_PDF_NAME,
    DEMO_PROVIDER_NAME,
)
from kg_tool.models import (
    ExtractionPayload,
    ExtractedEntity,
    ExtractedRelation,
    FusionCluster,
    PromptTemplateConfig,
    ProviderConfig,
    StageRecord,
)
from kg_tool.prompt_templates import build_builtin_prompt_config, validate_prompt_template
from kg_tool.runtime_capabilities import detect_runtime_capabilities
from kg_tool.services.demo_extraction import DemoExtractionService
from kg_tool.services.demo_graph_preview import DemoGraphPreviewService
from kg_tool.services.extraction import ExtractionService
from kg_tool.services.fusion import FusionService
from kg_tool.services.graph_writer import GraphWriterService
from kg_tool.services.ontology import OntologyService
from kg_tool.services.pdf_parser import PDFParserService
from kg_tool.utils import ensure_dir, load_json, make_chunk_id, save_json, truncate_text, utcnow_iso


class PipelineService:
    def __init__(
        self,
        db: Database,
        app_config: AppConfig,
        neo4j_settings: Neo4jSettings,
        heartbeat_interval_s: float = 15.0,
        stale_after_seconds: int = 1800,
    ):
        self.db = db
        self.app_config = app_config
        self.neo4j_settings = neo4j_settings
        self.heartbeat_interval_s = heartbeat_interval_s
        self.default_stale_after_seconds = stale_after_seconds
        self.project_root = Path(__file__).resolve().parents[2]
        self.ontology_service = OntologyService()
        self.pdf_service = PDFParserService()
        self.extraction_service = ExtractionService(self.ontology_service)
        self.demo_extraction_service = DemoExtractionService()
        self.fusion_service = FusionService()
        self.demo_graph_preview_service = DemoGraphPreviewService()

    def create_task(
        self,
        title: str,
        pdf_bytes: bytes,
        pdf_name: str,
        ontology_bytes: bytes,
        ontology_name: str,
        provider_name: str,
        prompt_config: PromptTemplateConfig | None = None,
    ) -> str:
        return self._create_task_with_inputs(
            title=title,
            pdf_bytes=pdf_bytes,
            pdf_name=pdf_name,
            ontology_bytes=ontology_bytes,
            ontology_name=ontology_name,
            provider_name=provider_name,
            mode="runtime",
            prompt_config=prompt_config,
        )

    def create_task_from_paths(
        self,
        title: str,
        pdf_path: Path,
        ontology_path: Path,
        provider_name: str,
        prompt_config: PromptTemplateConfig | None = None,
    ) -> str:
        return self.create_task(
            title=title,
            pdf_bytes=pdf_path.read_bytes(),
            pdf_name=pdf_path.name,
            ontology_bytes=ontology_path.read_bytes(),
            ontology_name=ontology_path.name,
            provider_name=provider_name,
            prompt_config=prompt_config,
        )

    def create_demo_task(self, title: str | None = None) -> str:
        return self._create_task_with_inputs(
            title=title or "Demo：中餐知识图谱演示",
            pdf_bytes=DEMO_PDF_BYTES,
            pdf_name=DEMO_PDF_NAME,
            ontology_bytes=DEMO_ONTOLOGY_RDF,
            ontology_name=DEMO_ONTOLOGY_NAME,
            provider_name=DEMO_PROVIDER_NAME,
            mode="demo",
            prompt_config=None,
        )

    def _create_task_with_inputs(
        self,
        title: str,
        pdf_bytes: bytes,
        pdf_name: str,
        ontology_bytes: bytes,
        ontology_name: str,
        provider_name: str,
        mode: str,
        prompt_config: PromptTemplateConfig | None,
    ) -> str:
        task_dir = ensure_dir(self.app_config.tasks_dir)
        task_id = self.db.create_task(
            title=title,
            pdf_name=pdf_name,
            ontology_name=ontology_name,
            provider_name=provider_name,
            task_dir=str(task_dir),
            mode=mode,
        )
        runtime_dir = ensure_dir(task_dir / task_id)
        runtime_input_dir = ensure_dir(runtime_dir / "input")
        runtime_artifacts_dir = ensure_dir(runtime_dir / "artifacts")
        (runtime_input_dir / pdf_name).write_bytes(pdf_bytes)
        (runtime_input_dir / ontology_name).write_bytes(ontology_bytes)
        self.db.update_task_dir(task_id, str(runtime_dir))
        if mode == "runtime":
            task_prompt = self._resolve_prompt_snapshot(prompt_config)
            self.db.upsert_task_prompt_template(task_id, task_prompt)
            prompt_path = runtime_artifacts_dir / "prompt_config.json"
            save_json(prompt_path, task_prompt.model_dump(mode="json"))
            self.db.add_artifact(task_id, "extraction", "prompt_config", str(prompt_path), {"version": task_prompt.version})
        self.db.set_task_run_ready(task_id, True)
        return task_id

    def ensure_task_layout(self, task_id: str) -> dict[str, Path]:
        task = self.db.get_task(task_id)
        if task is None:
            raise ValueError(f"Task not found: {task_id}")
        root = ensure_dir(Path(task.task_dir))
        return {
            "root": root,
            "input": ensure_dir(root / "input"),
            "artifacts": ensure_dir(root / "artifacts"),
            "logs": ensure_dir(root / "logs"),
        }

    def start_task_background(self, task_id: str, start_stage: str = "pdf_parse") -> Path:
        if start_stage not in STAGES:
            raise ValueError(f"Unknown stage: {start_stage}")
        task = self.db.get_task(task_id)
        if task is None:
            raise ValueError(f"Task not found: {task_id}")
        if not task.run_ready:
            raise ValueError("任务尚未准备好运行，请先完成任务创建。")
        if task.status == "running":
            raise ValueError("任务正在后台运行中，请稍后再试。")

        layout = self.ensure_task_layout(task_id)
        log_path = layout["logs"] / "runner.log"
        with log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(f"\n=== background run start {utcnow_iso()} stage={start_stage} ===\n")
            log_file.flush()
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "kg_tool.task_runner",
                    "--task-id",
                    task_id,
                    "--start-stage",
                    start_stage,
                ],
                cwd=self.project_root,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                text=True,
            )

        self.db.update_task_status(task_id, "running", current_stage=start_stage, last_error=None)
        self.db.upsert_stage(
            StageRecord(
                task_id=task_id,
                stage_name=start_stage,
                status="running",
                started_at=utcnow_iso(),
            )
        )
        return log_path

    def run_task(self, task_id: str, start_stage: str = "pdf_parse") -> None:
        self.reconcile_running_tasks()
        task = self.db.get_task(task_id)
        if task is None:
            raise ValueError(f"Task not found: {task_id}")
        if not task.run_ready:
            raise ValueError("任务尚未准备好运行，请先完成任务创建。")
        layout = self.ensure_task_layout(task_id)
        provider = self._resolve_provider(task)
        if provider is None and task.mode != "demo":
            raise ValueError(f"Provider not found: {task.provider_name}")
        self.db.update_task_status(task_id, "running", current_stage=start_stage, last_error=None)

        stage_index = STAGES.index(start_stage)
        for stage_name in STAGES[stage_index:]:
            self.db.update_task_status(task_id, "running", current_stage=stage_name, last_error=None)
            started_at = utcnow_iso()
            tick = perf_counter()
            stage = StageRecord(task_id=task_id, stage_name=stage_name, status="running", started_at=started_at)
            self.db.upsert_stage(stage)
            self.db.touch_task(task_id, current_stage=stage_name)
            try:
                with self._stage_heartbeat(task_id, stage_name):
                    artifact_path, item_count, warning_count, metrics = self._run_stage(
                        stage_name,
                        task_id,
                        layout,
                        provider,
                    )
                finished_at = utcnow_iso()
                stage.status = "completed"
                stage.finished_at = finished_at
                stage.duration_ms = int((perf_counter() - tick) * 1000)
                stage.item_count = item_count
                stage.warning_count = warning_count
                stage.metrics = metrics
                stage.artifact_path = str(artifact_path)
                self.db.upsert_stage(stage)
            except Exception as exc:
                finished_at = utcnow_iso()
                stage.status = "failed"
                stage.finished_at = finished_at
                stage.duration_ms = int((perf_counter() - tick) * 1000)
                stage.error_message = str(exc)
                self.db.upsert_stage(stage)
                self.db.update_task_status(task_id, "failed", current_stage=stage_name, last_error=str(exc))
                raise

        self._refresh_task_review_summary(task_id)
        self.db.update_task_status(task_id, "completed", current_stage="graph_write")

    def _run_stage(
        self,
        stage_name: str,
        task_id: str,
        layout: dict[str, Path],
        provider: ProviderConfig,
    ) -> tuple[Path, int, int, dict[str, Any]]:
        task = self.db.get_task(task_id)
        assert task is not None
        pdf_path = next(layout["root"].rglob(task.pdf_name))
        ontology_path = next(layout["root"].rglob(task.ontology_name))
        artifacts_dir = layout["artifacts"]

        if stage_name == "pdf_parse":
            parsed = (
                self._build_demo_pdf_parse(task, pdf_path)
                if task.mode == "demo"
                else self.pdf_service.parse(pdf_path, artifacts_dir=artifacts_dir)
            )
            artifact_path = artifacts_dir / "pdf_parse.json"
            save_json(artifact_path, parsed)
            self.db.add_artifact(task_id, stage_name, "json", str(artifact_path), {"engine": parsed.get("engine")})
            return artifact_path, len(parsed.get("pages", [])), len(parsed.get("logs", [])), {
                "engine": parsed.get("engine"),
                "fallback_reason": parsed.get("fallback_reason"),
                "logs": parsed.get("logs", []),
                "ocr_strategy": parsed.get("ocr_strategy"),
                "ocr_quality_score": parsed.get("ocr_quality_score"),
                "ocr_fallback_used": parsed.get("ocr_fallback_used"),
                "is_demo": task.mode == "demo",
            }

        if stage_name == "extraction":
            parsed = load_json(artifacts_dir / "pdf_parse.json")
            catalog = self.ontology_service.parse_catalog(ontology_path)
            catalog_path = artifacts_dir / "ontology_catalog.json"
            save_json(catalog_path, catalog.model_dump(mode="json"))
            if task.mode == "demo":
                payload = self.demo_extraction_service.extract(parsed, catalog, task.pdf_name)
            else:
                prompt_config = self.get_task_prompt_template(task_id)
                prompt_path = artifacts_dir / "prompt_config.json"
                save_json(prompt_path, prompt_config.model_dump(mode="json"))
                payload = self.extraction_service.extract(
                    parsed,
                    catalog,
                    provider,
                    prompt_config,
                    progress_callback=lambda chunk_id, event: self.db.touch_task(task_id, current_stage="extraction"),
                )
                save_json(artifacts_dir / "ontology_prompt_subset.json", payload.stage_metrics.get("ontology_prompt_subset", []))
                save_json(artifacts_dir / "extraction_chunk_debug.json", payload.stage_metrics.get("extraction_chunk_debug", []))
            artifact_path = artifacts_dir / "extraction_payload.json"
            save_json(artifact_path, payload.model_dump(mode="json"))
            self._sync_extraction_reviews(task_id, payload)
            self._refresh_task_review_summary(task_id)
            return artifact_path, len(payload.entities) + len(payload.relations), len(payload.stage_metrics.get("errors", [])), payload.stage_metrics

        if stage_name == "fusion":
            payload_data = load_json(artifacts_dir / "extraction_payload.json")
            payload = ExtractionPayload.model_validate(payload_data)
            fusion_result = self.fusion_service.fuse(payload, task.pdf_name)
            artifact_path = artifacts_dir / "fusion_clusters.json"
            save_json(
                artifact_path,
                {
                    "clusters": [cluster.model_dump(mode="json") for cluster in fusion_result.clusters],
                    "mention_to_entity_key": fusion_result.mention_to_entity_key,
                    "metrics": fusion_result.metrics,
                },
            )
            if task.mode == "demo":
                fusion_result.metrics["fusion_engine"] = "demo"
            self._sync_fusion_reviews(
                task_id,
                {
                    "clusters": [cluster.model_dump(mode="json") for cluster in fusion_result.clusters],
                    "mention_to_entity_key": fusion_result.mention_to_entity_key,
                    "metrics": fusion_result.metrics,
                },
            )
            self._refresh_task_review_summary(task_id)
            return artifact_path, len(fusion_result.clusters), fusion_result.metrics.get("pending_review_count", 0), fusion_result.metrics

        if stage_name == "graph_write":
            payload = ExtractionPayload.model_validate(load_json(artifacts_dir / "extraction_payload.json"))
            fusion_data = load_json(artifacts_dir / "fusion_clusters.json")
            clusters = [FusionCluster.model_validate(item) for item in fusion_data["clusters"]]
            approved_clusters = [
                cluster
                for cluster in clusters
                if cluster.review_status in {"auto_merged", "approved", "kept_separate"}
            ]
            pending_clusters = [
                cluster
                for cluster in clusters
                if cluster.review_status == "pending_review"
            ]
            if not approved_clusters:
                raise ValueError("没有可入图的已确认实体，请先确认抽取结果或融合结果。")
            if task.mode == "demo":
                preview = self.demo_graph_preview_service.build(
                    task_id=task_id,
                    pdf_name=task.pdf_name,
                    clusters=clusters,
                    extraction_payload=payload,
                    mention_to_entity_key=fusion_data["mention_to_entity_key"],
                )
                artifact_path = artifacts_dir / "demo_graph_preview.json"
                save_json(artifact_path, preview.model_dump(mode="json"))
                metrics = preview.summary | {
                    "pending_fusion_clusters": len(pending_clusters),
                    "partial_write": bool(pending_clusters),
                    "graph_target": "demo_preview",
                }
                return artifact_path, len(preview.nodes) + len(preview.relationships), 0, metrics
            if not self.neo4j_settings.is_complete:
                raise ValueError("缺少 Neo4j Aura 环境变量，请先在 .env 或系统环境变量中配置。")
            graph_writer = GraphWriterService(
                uri=self.neo4j_settings.uri,
                username=self.neo4j_settings.username,
                password=self.neo4j_settings.password,
                database=self.neo4j_settings.database,
            )
            graph_writer.verify_connectivity()
            result = graph_writer.write(
                task_id=task_id,
                pdf_name=task.pdf_name,
                clusters=clusters,
                extraction_payload=payload,
                mention_to_entity_key=fusion_data["mention_to_entity_key"],
            )
            artifact_path = artifacts_dir / "graph_write_result.json"
            save_json(artifact_path, result.model_dump(mode="json"))
            metrics = result.model_dump(mode="json")
            metrics["pending_fusion_clusters"] = len(pending_clusters)
            metrics["partial_write"] = bool(pending_clusters)
            metrics["graph_target"] = "aura"
            return artifact_path, result.nodes_merged + result.rels_merged, len(result.errors), metrics

        raise ValueError(f"Unknown stage: {stage_name}")

    def _resolve_provider(self, task) -> ProviderConfig | None:
        if task.mode == "demo":
            return ProviderConfig(
                name=DEMO_PROVIDER_NAME,
                base_url="demo://builtin",
                api_key="demo",
                model="demo",
            )
        return self.db.get_provider_config(task.provider_name)

    def _build_demo_pdf_parse(self, task, pdf_path: Path) -> dict[str, Any]:
        content = pdf_path.read_text(encoding="utf-8")
        lines = [line.strip() for line in content.splitlines() if line.strip()]
        chunks = [
            {
                "chunk_id": make_chunk_id(1, index),
                "page_no": 1,
                "text": line,
                "preview": truncate_text(line, 180),
            }
            for index, line in enumerate(lines, start=1)
        ]
        return {
            "engine": "demo",
            "fallback_reason": None,
            "pdf_name": task.pdf_name,
            "markdown": "\n\n".join(lines),
            "text": "\n".join(lines),
            "pages": [
                {
                    "page_no": 1,
                    "text": "\n".join(lines),
                    "markdown": "\n\n".join(lines),
                    "chunks": chunks,
                    "tables": [],
                    "images": [],
                }
            ],
            "logs": ["Demo PDF parser loaded bundled sample text."],
            "is_demo": True,
        }

    def _refresh_task_review_summary(self, task_id: str) -> None:
        reviews = self.db.list_reviews(task_id)
        summary = {
            "pending_count": sum(1 for row in reviews if row["status"] in {"pending", "pending_review"}),
            "approved_count": sum(1 for row in reviews if row["status"] in {"approved", "confirmed"}),
            "rejected_count": sum(1 for row in reviews if row["status"] == "rejected"),
        }
        task = self.db.get_task(task_id)
        if task:
            self.db.update_task_status(task_id, task.status, task.current_stage, task.last_error, review_summary=summary)

    def load_extraction_payload(self, task_id: str) -> ExtractionPayload:
        layout = self.ensure_task_layout(task_id)
        return ExtractionPayload.model_validate(load_json(layout["artifacts"] / "extraction_payload.json"))

    def get_runtime_capabilities(self):
        return detect_runtime_capabilities()

    def reconcile_running_tasks(self, stale_after_seconds: int | None = None) -> list[str]:
        threshold = stale_after_seconds if stale_after_seconds is not None else self.default_stale_after_seconds
        repaired: list[str] = []
        now = datetime.now(timezone.utc)
        for task in self.db.list_tasks():
            if task.status != "running":
                continue
            stages = self.db.list_stage_records(task.task_id)
            if stages and all(stage.status == "completed" for stage in stages):
                self.db.update_task_status(task.task_id, "completed", current_stage="graph_write", last_error=None)
                repaired.append(task.task_id)
                continue

            try:
                updated_at = datetime.fromisoformat(task.updated_at)
            except ValueError:
                updated_at = now
            age_seconds = (now - updated_at).total_seconds()
            if age_seconds <= threshold:
                continue

            stage_name = task.current_stage or "extraction"
            layout = self.ensure_task_layout(task.task_id)
            stage_artifact = self._expected_stage_artifact(layout["artifacts"], stage_name, task.mode)
            if stage_artifact.exists():
                continue
            message = "任务运行已中断，状态已自动修复"
            stage = next((item for item in stages if item.stage_name == stage_name), None)
            if stage is not None:
                stage.status = "failed"
                stage.finished_at = utcnow_iso()
                stage.error_message = message
                self.db.upsert_stage(stage)
            self.db.update_task_status(task.task_id, "failed", current_stage=stage_name, last_error=message)
            repaired.append(task.task_id)
        return repaired

    @contextmanager
    def _stage_heartbeat(self, task_id: str, stage_name: str):
        stop_event = threading.Event()

        def _heartbeat() -> None:
            while not stop_event.wait(self.heartbeat_interval_s):
                try:
                    self.db.touch_task(task_id, current_stage=stage_name)
                except Exception:
                    return

        thread = threading.Thread(target=_heartbeat, name=f"task-heartbeat-{task_id}-{stage_name}", daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop_event.set()
            thread.join(timeout=max(self.heartbeat_interval_s, 0.1))

    def get_global_prompt_template(self) -> PromptTemplateConfig:
        return self.db.get_global_prompt_template()

    def save_global_prompt_template(self, config: PromptTemplateConfig) -> PromptTemplateConfig:
        validate_prompt_template(config)
        saved = PromptTemplateConfig(
            system_prompt_template=config.system_prompt_template,
            user_prompt_template=config.user_prompt_template,
            version=config.version,
            updated_at=utcnow_iso(),
            source="global_default",
        )
        self.db.upsert_global_prompt_template(saved)
        return saved

    def reset_global_prompt_template(self) -> PromptTemplateConfig:
        builtin = build_builtin_prompt_config()
        builtin.source = "global_default"
        builtin.updated_at = utcnow_iso()
        self.db.upsert_global_prompt_template(builtin)
        return builtin

    def get_task_prompt_template(self, task_id: str) -> PromptTemplateConfig:
        prompt = self.db.get_task_prompt_template(task_id)
        if prompt is not None:
            return prompt
        task = self.db.get_task(task_id)
        if task and task.mode == "demo":
            return build_builtin_prompt_config()
        prompt = self.db.get_global_prompt_template()
        if task:
            self.db.upsert_task_prompt_template(task_id, prompt)
        return prompt

    def save_extraction_payload(self, task_id: str, payload: ExtractionPayload) -> None:
        layout = self.ensure_task_layout(task_id)
        artifact_path = layout["artifacts"] / "extraction_payload.json"
        save_json(artifact_path, payload.model_dump(mode="json"))
        self.db.upsert_stage(
            StageRecord(
                task_id=task_id,
                stage_name="extraction",
                status="completed",
                artifact_path=str(artifact_path),
                item_count=len(payload.entities) + len(payload.relations),
                warning_count=sum(
                    1
                    for item in [*payload.entities, *payload.relations]
                    if item.review_status in {"pending", "rejected"}
                ),
                metrics=payload.stage_metrics,
            )
        )
        self._sync_extraction_reviews(task_id, payload)

    def load_fusion_clusters(self, task_id: str) -> dict[str, Any]:
        layout = self.ensure_task_layout(task_id)
        return load_json(layout["artifacts"] / "fusion_clusters.json")

    def save_fusion_clusters(self, task_id: str, data: dict[str, Any]) -> None:
        layout = self.ensure_task_layout(task_id)
        artifact_path = layout["artifacts"] / "fusion_clusters.json"
        save_json(artifact_path, data)
        self.db.upsert_stage(
            StageRecord(
                task_id=task_id,
                stage_name="fusion",
                status="completed",
                artifact_path=str(artifact_path),
                item_count=len(data.get("clusters", [])),
                warning_count=sum(
                    1
                    for item in data.get("clusters", [])
                    if item.get("review_status") == "pending_review"
                ),
                metrics=data.get("metrics", {}),
            )
        )
        self._sync_fusion_reviews(task_id, data)

    def apply_fusion_decision(self, task_id: str, cluster_id: str, decision: str) -> None:
        task = self.db.get_task(task_id)
        if task is None:
            raise ValueError(f"Task not found: {task_id}")
        extraction = self.load_extraction_payload(task_id)
        entity_lookup = {entity.mention_id: entity for entity in extraction.entities}
        fusion_data = self.load_fusion_clusters(task_id)
        updated_clusters: list[dict[str, Any]] = []
        updated_mapping = dict(fusion_data.get("mention_to_entity_key", {}))
        changed = False
        for cluster_raw in fusion_data.get("clusters", []):
            cluster = FusionCluster.model_validate(cluster_raw)
            if cluster.cluster_id != cluster_id:
                updated_clusters.append(cluster.model_dump(mode="json"))
                continue
            changed = True
            if decision == "approved":
                cluster.review_status = "approved"
                updated_clusters.append(cluster.model_dump(mode="json"))
                for member in cluster.members:
                    updated_mapping[member.mention_id] = cluster.canonical_entity.entity_key
            elif decision == "later":
                cluster.review_status = "pending_review"
                updated_clusters.append(cluster.model_dump(mode="json"))
                for member in cluster.members:
                    updated_mapping[member.mention_id] = cluster.canonical_entity.entity_key
            elif decision == "rejected":
                for idx, member in enumerate(cluster.members, start=1):
                    entity = entity_lookup.get(member.mention_id)
                    if entity is None:
                        continue
                    singleton = self.fusion_service.singleton_cluster(
                        entity,
                        task.pdf_name,
                        f"{cluster.cluster_id}-split-{idx}",
                    )
                    updated_clusters.append(singleton.model_dump(mode="json"))
                    updated_mapping[member.mention_id] = singleton.canonical_entity.entity_key
            else:
                raise ValueError(f"Unknown decision: {decision}")
            self.db.upsert_review(
                task_id,
                "fusion_cluster",
                "fusion",
                cluster_id,
                "pending_review" if decision == "later" else decision,
                {"cluster_id": cluster_id, "decision": decision},
            )
        if not changed:
            raise ValueError(f"Cluster not found: {cluster_id}")
        fusion_data["clusters"] = updated_clusters
        fusion_data["mention_to_entity_key"] = updated_mapping
        fusion_data["metrics"]["cluster_count"] = len(updated_clusters)
        fusion_data["metrics"]["pending_review_count"] = sum(
            1 for item in updated_clusters if item.get("review_status") == "pending_review"
        )
        self.save_fusion_clusters(task_id, fusion_data)
        self._refresh_task_review_summary(task_id)

    def save_extraction_reviews(
        self,
        task_id: str,
        entities: list[dict[str, Any]],
        relations: list[dict[str, Any]],
    ) -> None:
        payload = self.load_extraction_payload(task_id)
        payload.entities = [ExtractedEntity.model_validate(item) for item in entities]
        payload.relations = [ExtractedRelation.model_validate(item) for item in relations]
        self.save_extraction_payload(task_id, payload)
        self._refresh_task_review_summary(task_id)

    def _sync_extraction_reviews(self, task_id: str, payload: ExtractionPayload) -> None:
        self.db.clear_reviews(task_id, "extraction")
        for entity in payload.entities:
            self.db.upsert_review(
                task_id,
                "entity",
                "extraction",
                entity.mention_id,
                entity.review_status,
                entity.model_dump(mode="json"),
            )
        for relation in payload.relations:
            subject_key = f"{relation.source_mention_id}-{relation.predicate}-{relation.target_mention_id}"
            self.db.upsert_review(
                task_id,
                "relation",
                "extraction",
                subject_key,
                relation.review_status,
                relation.model_dump(mode="json"),
            )

    def _sync_fusion_reviews(self, task_id: str, data: dict[str, Any]) -> None:
        self.db.clear_reviews(task_id, "fusion")
        for cluster in data.get("clusters", []):
            self.db.upsert_review(
                task_id,
                "fusion_cluster",
                "fusion",
                cluster["cluster_id"],
                cluster["review_status"],
                cluster,
            )

    def _resolve_prompt_snapshot(self, prompt_config: PromptTemplateConfig | None) -> PromptTemplateConfig:
        global_prompt = self.db.get_global_prompt_template()
        if prompt_config is None:
            return PromptTemplateConfig(
                system_prompt_template=global_prompt.system_prompt_template,
                user_prompt_template=global_prompt.user_prompt_template,
                version=global_prompt.version,
                updated_at=utcnow_iso(),
                source="global_default",
            )
        validate_prompt_template(prompt_config)
        source = "global_default"
        version = global_prompt.version
        if (
            prompt_config.system_prompt_template != global_prompt.system_prompt_template
            or prompt_config.user_prompt_template != global_prompt.user_prompt_template
        ):
            source = "task_override"
            version = f"task-{datetime.now().strftime('%Y%m%d%H%M%S')}"
        elif prompt_config.version and prompt_config.version.startswith("builtin-"):
            version = prompt_config.version
        return PromptTemplateConfig(
            system_prompt_template=prompt_config.system_prompt_template,
            user_prompt_template=prompt_config.user_prompt_template,
            version=version,
            updated_at=utcnow_iso(),
            source=source,
        )

    def _expected_stage_artifact(self, artifacts_dir: Path, stage_name: str, mode: str) -> Path:
        mapping = {
            "pdf_parse": artifacts_dir / "pdf_parse.json",
            "extraction": artifacts_dir / "extraction_payload.json",
            "fusion": artifacts_dir / "fusion_clusters.json",
            "graph_write": artifacts_dir / ("demo_graph_preview.json" if mode == "demo" else "graph_write_result.json"),
        }
        return mapping[stage_name]
