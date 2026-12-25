"""Command-line interface for Peripheral Variable Discovery (PVD)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

from .schemas import Hypothesis, PVDConfig, Scale
from .connectors import TabularConnector
from .workflow import PVDEngine


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        prog="pvd",
        description="Peripheral Variable Discovery (PVD) — multiscale autonomous variable discovery engine.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # Run against a CSV file
    run_p = sub.add_parser("run-csv", help="Run a 5-stage PVD cycle on a local CSV dataset.")
    run_p.add_argument("--csv", required=True, type=Path, help="Path to CSV file.")
    run_p.add_argument("--timestamp-col", required=True, help="Timestamp column name.")
    run_p.add_argument("--target", required=True, help="Target variable Y column name.")
    run_p.add_argument("--predictors", required=True, help="Comma-separated baseline predictors X.")
    run_p.add_argument("--scales-json", required=True, type=Path, help="JSON mapping column -> scale.")
    run_p.add_argument("--statement", default="Baseline hypothesis X -> Y", help="Hypothesis statement.")
    run_p.add_argument("--out", type=Path, default=None, help="Optional output JSON report path.")

    # Start HTTP service
    serve_p = sub.add_parser("serve", help="Start the PVD FastAPI microservice.")
    serve_p.add_argument("--host", default="0.0.0.0")
    serve_p.add_argument("--port", type=int, default=8080)

    args = parser.parse_args(argv)

    if args.command == "run-csv":
        scale_map_raw = json.loads(args.scales_json.read_text(encoding="utf-8"))
        scale_map = {k: Scale(v) for k, v in scale_map_raw.items()}
        connector = TabularConnector(
            data=args.csv,
            timestamp_col=args.timestamp_col,
            column_scales=scale_map,
        )
        engine = PVDEngine(config=PVDConfig())
        engine.observe(connector.fetch_all())
        hyp = Hypothesis(
            hypothesis_id="H_CLI_001",
            statement=args.statement,
            target_id=args.target,
            predictor_ids=[p.strip() for p in args.predictors.split(",") if p.strip()],
        )
        report = engine.run_cycle(hyp)
        output = report.model_dump_json(indent=2)
        if args.out:
            args.out.write_text(output, encoding="utf-8")
            print(f"Wrote PVD report to {args.out}")
        else:
            print(output)
    elif args.command == "serve":
        import uvicorn

        uvicorn.run("pvd.api:app", host=args.host, port=args.port)
