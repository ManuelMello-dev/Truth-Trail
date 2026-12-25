"""
FastAPI REST service exposing the Peripheral Variable Discovery (PVD) engine
for deployment as an independent microservice or mesh node.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .schemas import CycleReport, Hypothesis, PVDConfig, VariableSeries
from .workflow import PVDEngine


class ObserveRequest(BaseModel):
    series: List[VariableSeries]


class RunCycleRequest(BaseModel):
    hypothesis: Hypothesis
    config: Optional[PVDConfig] = None
    resample_freq: Optional[str] = None


def create_app(initial_config: Optional[PVDConfig] = None) -> FastAPI:
    app = FastAPI(
        title="Peripheral Variable Discovery (PVD) Service",
        version="0.1.0",
        description="Multiscale autonomous peripheral analysis, causal identification, and anti-confirmation-bias engine.",
    )
    engine = PVDEngine(config=initial_config or PVDConfig())

    @app.get("/health")
    def health() -> Dict[str, object]:
        return {
            "status": "ok",
            "registered_series": len(engine.registry),
            "cycles_completed": len(engine.history),
        }

    @app.post("/observe")
    def observe(req: ObserveRequest) -> Dict[str, object]:
        total = engine.observe(req.series)
        return {"ingested": len(req.series), "total_registered": total}

    @app.get("/registry")
    def list_registry() -> List[Dict[str, object]]:
        return [
            {
                "variable_id": vs.variable_id,
                "name": vs.name,
                "scale": vs.scale.value,
                "source": vs.source,
                "domain": vs.domain,
                "observations": len(vs.values),
                "start": vs.timestamps[0].isoformat(),
                "end": vs.timestamps[-1].isoformat(),
            }
            for vs in engine.registry.values()
        ]

    @app.post("/run-cycle", response_model=CycleReport)
    def run_cycle(req: RunCycleRequest) -> CycleReport:
        if req.config is not None:
            engine.config = req.config
        try:
            return engine.run_cycle(req.hypothesis, resample_freq=req.resample_freq)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/history", response_model=List[CycleReport])
    def get_history() -> List[CycleReport]:
        return engine.history

    return app


app = create_app()
