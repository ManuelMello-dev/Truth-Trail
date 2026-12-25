"""
Lightweight Streaming-First Public API (FastAPI + Server-Sent Events).

Streams compact structured EvidenceEvents rather than full documents (Section 10).
Exposes:
  - GET  /health
  - GET  /events           (with optional as_of_published_at availability mask)
  - POST /events           (ingest signed EvidenceEvents)
  - GET  /stream           (SSE live feed of compact structured events)
  - GET  /entities
  - GET  /graph/edges      (point-in-time semantic edge query)
  - GET  /graph/multiscale (S0..S4 projections & cross-scale consistency report)
  - POST /investigate      (run recursive H_t -> Q_{t+1} -> E_{t+1} -> G_{t+1} -> H_{t+1} cycle)
  - GET  /hypotheses/{id}  (inspect full 8-field anti-echo-chamber hypothesis record)
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from typing import AsyncGenerator, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .graph.multiscale import MultiscaleConsistencyReport, evaluate_multiscale_consistency
from .graph.store import Entity, TemporalEdge, TemporalGraphStore
from .nodes import GovernmentRegulatoryNode, NewsWireNode, SECOwnershipNode
from .protocol.events import EpistemicClass, EvidenceEvent
from .protocol.hypothesis import RichHypothesis
from .protocol.messages import InvestigationRequest
from .reasoning.orchestrator import InvestigationReport, MeshOrchestrator


class InvestigateRequest(BaseModel):
    hypothesis: RichHypothesis
    initial_requests: List[InvestigationRequest] = []
    auto_dispatch_followup: bool = True


def create_app(
    db_path: str = ":memory:",
    register_default_nodes: bool = True,
) -> FastAPI:
    app = FastAPI(
        title="Truth Trail: Sovereign Intelligence Mesh API",
        version="0.1.0",
        description="Open evidence protocol, versioned temporal graph, 6-agent reasoning mesh with PVD, and Z³ adjudication.",
    )
    store = TemporalGraphStore(db_path=db_path)
    nodes = {}
    if register_default_nodes:
        for n in (GovernmentRegulatoryNode(), SECOwnershipNode(), NewsWireNode()):
            nodes[n.node_id] = n
    orchestrator = MeshOrchestrator(store=store, nodes=nodes)
    sse_subscribers: List[asyncio.Queue] = []

    def _broadcast_compact(event: EvidenceEvent) -> None:
        compact = {
            "event_id": event.event_id,
            "node_id": event.node_id,
            "epistemic_class": event.epistemic_class.value,
            "event_type": event.event_type,
            "subject": event.subject,
            "objects": event.objects,
            "publisher": event.source.publisher,
            "lineage_id": event.source.lineage_id,
            "published_at": event.time.published_at.isoformat(),
            "source_url": event.source.url,
        }
        for q in list(sse_subscribers):
            try:
                q.put_nowait(compact)
            except asyncio.QueueFull:
                continue

    @app.get("/health")
    def health() -> Dict[str, object]:
        return {
            "status": "ok",
            "nodes": sorted(orchestrator.nodes.keys()),
            "entities": len(store.list_entities()),
            "events": len(store.list_events(limit=1000)),
        }

    @app.post("/events")
    def ingest_events(events: List[EvidenceEvent]) -> Dict[str, int]:
        try:
            n = orchestrator.ingest_events(events)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        for ev in events:
            _broadcast_compact(ev)
        return {"ingested": n}

    @app.get("/events", response_model=List[EvidenceEvent])
    def list_events(
        node_id: Optional[str] = None,
        epistemic_class: Optional[EpistemicClass] = None,
        as_of_published_at: Optional[datetime] = None,
        limit: int = 50,
    ) -> List[EvidenceEvent]:
        return store.list_events(
            node_id=node_id,
            epistemic_class=epistemic_class,
            as_of_published_at=as_of_published_at,
            limit=limit,
        )

    @app.get("/stream")
    async def stream_events() -> StreamingResponse:
        """Server-Sent Events stream emitting compact structured event envelopes."""
        q: asyncio.Queue = asyncio.Queue(maxsize=100)
        sse_subscribers.append(q)

        async def event_gen() -> AsyncGenerator[str, None]:
            try:
                # Emit recent snapshot immediately on connect
                for ev in store.list_events(limit=10):
                    compact = {
                        "event_id": ev.event_id,
                        "node_id": ev.node_id,
                        "epistemic_class": ev.epistemic_class.value,
                        "event_type": ev.event_type,
                        "publisher": ev.source.publisher,
                        "lineage_id": ev.source.lineage_id,
                        "published_at": ev.time.published_at.isoformat(),
                    }
                    yield f"data: {json.dumps(compact)}\n\n"
                while True:
                    item = await asyncio.wait_for(q.get(), timeout=15.0)
                    yield f"data: {json.dumps(item)}\n\n"
            except (asyncio.TimeoutError, asyncio.CancelledError):
                yield ": keepalive\n\n"
            finally:
                if q in sse_subscribers:
                    sse_subscribers.remove(q)

        return StreamingResponse(event_gen(), media_type="text/event-stream")

    @app.get("/entities", response_model=List[Entity])
    def get_entities(entity_type: Optional[str] = None) -> List[Entity]:
        return store.list_entities(entity_type=entity_type)

    @app.get("/graph/edges", response_model=List[TemporalEdge])
    def get_edges(
        entity_id: Optional[str] = None,
        relation_type: Optional[str] = None,
        as_of_published_at: Optional[datetime] = None,
        direct_only: bool = False,
    ) -> List[TemporalEdge]:
        return store.query_edges(
            entity_id=entity_id,
            relation_type=relation_type,
            as_of_published_at=as_of_published_at,
            direct_only=direct_only,
        )

    @app.get("/graph/multiscale", response_model=MultiscaleConsistencyReport)
    def get_multiscale() -> MultiscaleConsistencyReport:
        return evaluate_multiscale_consistency(store)

    @app.post("/investigate", response_model=InvestigationReport)
    def investigate(req: InvestigateRequest) -> InvestigationReport:
        report = orchestrator.run_investigation(
            hypothesis=req.hypothesis,
            initial_requests=req.initial_requests,
            auto_dispatch_followup=req.auto_dispatch_followup,
        )
        for resp in report.node_responses:
            for ev in resp.events:
                _broadcast_compact(ev)
        return report

    @app.get("/hypotheses/{hypothesis_id}", response_model=RichHypothesis)
    def get_hypothesis(hypothesis_id: str, version: Optional[int] = None) -> RichHypothesis:
        hyp = store.get_hypothesis(hypothesis_id, version=version)
        if hyp is None:
            raise HTTPException(status_code=404, detail=f"Hypothesis '{hypothesis_id}' not found.")
        return hyp

    return app


app = create_app()
