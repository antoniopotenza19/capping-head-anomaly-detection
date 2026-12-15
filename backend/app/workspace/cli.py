"""Explicit commands: preparation never starts training or inference."""

from __future__ import annotations

import argparse
import json
import time

from app.workspace.inference_jobs import InferenceJobs
from app.workspace.inference_plan import InferencePlanner
from app.workspace.pipeline_config import PipelineSettings
from app.workspace.sources import SourceRegistry
from app.workspace.training import TrainingService


def main() -> None:
    """Dispatch explicit CLI commands; execution requires confirmation flags."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=["config-init", "config-check", "infer-plan", "infer", "train-plan", "train"],
    )
    parser.add_argument("--plan", help="ID del piano preparato e congelato prima dell'esecuzione")
    parser.add_argument(
        "--execute", action="store_true", help="Avvia davvero il calcolo (mai implicito)"
    )
    args = parser.parse_args()
    registry = SourceRegistry()
    try:
        config = registry.load()
        registry.validate_paths(config["paths"])
        settings = PipelineSettings.model_validate(config["pipeline"])
        if args.command == "config-init":
            config["pipeline"] = settings.serialized()
            registry.write(config)
            print(registry.config_file)
        elif args.command == "config-check":
            print("Configurazione valida:", registry.config_file)
        elif args.command == "train-plan":
            plan = TrainingService(registry).prepare()
            print("Piano training:", plan["id"], "· nessun fit avviato")
            print("Avvio: npm run model:train -- --plan", plan["id"], "--execute")
        elif args.command == "infer-plan":
            plan = InferencePlanner(registry).create()
            print(
                json.dumps(
                    {
                        "plan_id": plan["id"],
                        "ready_days": plan["ready_days"],
                        "blocked_days": plan["blocked_days"],
                        "machines": [
                            {
                                key: m[key]
                                for key in (
                                    "machine",
                                    "last_day",
                                    "next_day",
                                    "authorized_end",
                                    "ready_days",
                                    "blocked_days",
                                    "issue",
                                )
                            }
                            for m in plan["machines"]
                        ],
                    },
                    indent=2,
                )
            )
        else:
            if not args.execute or not args.plan:
                parser.error("Servono --plan ID e --execute; usare prima il comando *-plan.")
            if args.command == "train":
                print(TrainingService(registry).run(args.plan))
            else:
                manager = InferenceJobs(registry)
                job = manager.start(args.plan)
                while job["status"] in {"QUEUED", "RUNNING"}:
                    time.sleep(1)
                    job = manager.detail(job["id"])
                print(json.dumps(job, ensure_ascii=False, indent=2))
                if job["status"] != "COMPLETE":
                    raise ValueError("Inferenza non completata; consultare stato ed errore.")
    except (ValueError, OSError) as exc:
        parser.exit(1, str(exc) + "\n")


if __name__ == "__main__":
    main()
