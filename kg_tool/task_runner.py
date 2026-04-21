from __future__ import annotations

import argparse
import traceback

from kg_tool.bootstrap import get_pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a task in the background.")
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--start-stage", default="pdf_parse")
    args = parser.parse_args(argv)

    pipeline = get_pipeline()
    print(f"[task_runner] start task_id={args.task_id} stage={args.start_stage}", flush=True)
    try:
        pipeline.run_task(args.task_id, args.start_stage)
    except Exception:
        traceback.print_exc()
        return 1
    print(f"[task_runner] completed task_id={args.task_id}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
