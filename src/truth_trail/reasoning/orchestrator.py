"""
Recursive Investigation Orchestrator (Section 16):
  H_t -> Q_{t+1} -> E_{t+1} -> G_{t+1} -> H_{t+1}

Coordinates the bidirectional exchange between specialized ObservationNodes
and the 6 Reasoning Agents + Z³ Adjudicator without owning truth claims.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional

from pvd import PVDConfig, VariableSeries
from pydantic import BaseModel, Field

from ..graph.multiscale import MultiscaleConsistencyReport
from ..graph.store import TemporalGraphStore
from ..nodes.base import ObservationNode
from ..protocol.events import EvidenceEvent
from ..protocol.hypothesis import ConfidencePoint, RichHypothesis
from ..protocol.messages import (
    AdjudicationAction,
    AdjudicationMessage,
    InvestigationRequest,
    NodeResponse,
)
from .adjudicator import Z3Adjudicator
from .agents import (
    AdversarialAgent,
    CorrelationAgent,
    CorrelationFinding,
    MultiscaleAgent,
    PeripheralDiscoveryAgent,
    ScenarioAgent,
    TemporalAgent,
    TemporalFinding,
)


class InvestigationReport(BaseModel):
    investigation_id: str
    hypothesis: RichHypothesis
    adjudication: AdjudicationMessage
    requests_dispatched: List[InvestigationRequest] = Field(default_factory=list)
    node_responses: List[NodeResponse] = Field(default_factory=list)
    correlations: List[CorrelationFinding] = Field(default_factory=list)
    temporal: TemporalFinding = Field(default_factory=TemporalFinding)
    multiscale: Optional[MultiscaleConsistencyReport] = None
    pvd_summary: Dict[str, object] = Field(default_factory=dict)
    events_ingested: int = 0
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class MeshOrchestrator:
    """
    Coordinates the Truth Trail Sovereign Intelligence Mesh:
      Observe -> Connect -> Hypothesize -> Expand (PVD) -> Challenge -> Revise -> Adjudicate (Z³).
    """

    def __init__(
        self,
        store: TemporalGraphStore,
        nodes: Optional[Dict[str, ObservationNode]] = None,
        pvd_config: Optional[PVDConfig] = None,
    ) -> None:
        self.store = store
        self.nodes: Dict[str, ObservationNode] = nodes or {}
        self.correlation_agent = CorrelationAgent()
        self.peripheral_agent = PeripheralDiscoveryAgent(pvd_config=pvd_config)
        self.temporal_agent = TemporalAgent()
        self.multiscale_agent = MultiscaleAgent()
        self.adversarial_agent = AdversarialAgent()
        self.scenario_agent = ScenarioAgent()
        self.adjudicator = Z3Adjudicator()

    def register_node(self, node: ObservationNode) -> None:
        self.nodes[node.node_id] = node

    def ingest_events(self, events: List[EvidenceEvent]) -> int:
        """Verify node signature when node is registered, then persist into TemporalGraphStore."""
        count = 0
        for ev in events:
            node = self.nodes.get(ev.node_id)
            if node is not None and ev.signature:
                if not node.signer.verify(ev):
                    raise ValueError(f"Invalid cryptographic signature on event {ev.event_id} from {ev.node_id}.")
            self.store.ingest_event(ev)
            count += 1
        return count

    def dispatch_request(self, request: InvestigationRequest) -> NodeResponse:
        """Send a structured InvestigationRequest to a target ObservationNode and ingest its response."""
        self.store.save_request(request, status="pending")
        node = self.nodes.get(request.target)
        if node is None:
            resp = NodeResponse(
                request_id=request.request_id,
                node_id=request.target,
                status="rejected",
                reason=f"Target node '{request.target}' is not registered or offline.",
                events=[],
            )
            self.store.save_request(request, status="rejected")
            return resp

        resp = node.handle_request(request)
        if resp.events:
            self.ingest_events(resp.events)
        self.store.save_request(request, status=resp.status)
        return resp

    def run_investigation(
        self,
        hypothesis: RichHypothesis,
        initial_requests: Optional[List[InvestigationRequest]] = None,
        series_list: Optional[List[VariableSeries]] = None,
        pvd_target_id: Optional[str] = None,
        pvd_predictor_ids: Optional[List[str]] = None,
        resample_freq: Optional[str] = None,
        auto_dispatch_followup: bool = True,
    ) -> InvestigationReport:
        """
        Execute one full recursive investigation cycle:
          H_t -> Q_{t+1} -> E_{t+1} -> G_{t+1} -> H_{t+1}.
        """
        inv_id = f"inv-{uuid.uuid4().hex[:10]}"
        dispatched: List[InvestigationRequest] = []
        responses: List[NodeResponse] = []
        new_events_total = 0

        # Step 1: Execute any initial directed investigation requests (Q_{t+1} -> E_{t+1})
        for req in initial_requests or []:
            dispatched.append(req)
            resp = self.dispatch_request(req)
            responses.append(resp)
            new_events_total += len(resp.events)

        # Step 2: Cross-domain correlation & missing-domain request generation
        correlations, missing_domain_reqs = self.correlation_agent.analyze(self.store, hypothesis)
        if auto_dispatch_followup:
            for req in missing_domain_reqs:
                if req.target in self.nodes:
                    dispatched.append(req)
                    resp = self.dispatch_request(req)
                    responses.append(resp)
                    new_events_total += len(resp.events)
            # Re-run correlation once new node evidence lands in G_{t+1}
            if missing_domain_reqs:
                correlations, _ = self.correlation_agent.analyze(self.store, hypothesis)

        # Step 3: Peripheral Variable Discovery (quantitative pvd-mesh + structural graph gaps)
        peripheral_proposals, pvd_meta = self.peripheral_agent.analyze(
            store=self.store,
            hypothesis=hypothesis,
            series_list=series_list,
            pvd_target_id=pvd_target_id,
            pvd_predictor_ids=pvd_predictor_ids,
            resample_freq=resample_freq,
        )

        # Step 4: Temporal & Multiscale S0..S4 analysis
        temporal_finding = self.temporal_agent.analyze(self.store)
        multiscale_report = self.multiscale_agent.analyze(self.store)

        # Step 5: Adversarial challenge & mandatory 8-field anti-echo-chamber population
        revised_hyp = self.adversarial_agent.analyze(
            store=self.store,
            hypothesis=hypothesis,
            peripheral_proposals=peripheral_proposals,
        )
        revised_hyp.missing_variables = peripheral_proposals

        # Step 6: Conditional Anticipatory Scenario Tree
        revised_hyp.scenario_tree = self.scenario_agent.build_tree(revised_hyp, peripheral_proposals)

        # Step 7: Z³ Adjudication
        pvd_ran = bool(pvd_meta) or len(peripheral_proposals) > 0
        adjudication = self.adjudicator.adjudicate(
            hypothesis=revised_hyp,
            multiscale_report=multiscale_report,
            new_events_count=new_events_total,
            pvd_ran=pvd_ran,
        )

        # Update hypothesis version, confidence, uncertainty, and status from adjudication
        revised_hyp.version += 1
        revised_hyp.uncertainty = adjudication.sigma
        revised_hyp.confidence = round(
            max(0.05, min(0.95, adjudication.phi * (1.0 - 0.55 * adjudication.contradiction_load))),
            4,
        )
        status_map = {
            AdjudicationAction.HOLD_STABLE: "strengthened",
            AdjudicationAction.NEW_EVIDENCE: "under_investigation",
            AdjudicationAction.EXPAND_HYPOTHESIS: "revised",
            AdjudicationAction.REQUEST_PERIPHERAL_ANALYSIS: "under_investigation",
            AdjudicationAction.REQUEST_COUNTEREVIDENCE: "under_investigation",
            AdjudicationAction.REVISE_MODEL: "weakened" if adjudication.contradiction_load >= 0.50 else "revised",
            AdjudicationAction.REJECT_HYPOTHESIS: "rejected",
        }
        revised_hyp.status = status_map[adjudication.action]
        revised_hyp.z3_metrics = {
            "action": adjudication.action.value,
            "novelty": adjudication.novelty,
            "phi": adjudication.phi,
            "sigma": adjudication.sigma,
            "source_independence": adjudication.source_independence,
            "contradiction_load": adjudication.contradiction_load,
            "coherence_warning": adjudication.coherence_warning,
        }
        revised_hyp.confidence_history.append(
            ConfidencePoint(
                version=revised_hyp.version,
                confidence=revised_hyp.confidence,
                uncertainty=revised_hyp.uncertainty,
                reason=f"Z³={adjudication.action.value}: {adjudication.rationale[:160]}",
            )
        )
        revised_hyp.updated_at = datetime.now(timezone.utc)

        # Persist revised hypothesis & adjudication into append-only TemporalGraphStore
        self.store.save_hypothesis(revised_hyp)
        self.store.save_adjudication(adjudication)

        return InvestigationReport(
            investigation_id=inv_id,
            hypothesis=revised_hyp,
            adjudication=adjudication,
            requests_dispatched=dispatched,
            node_responses=responses,
            correlations=correlations,
            temporal=temporal_finding,
            multiscale=multiscale_report,
            pvd_summary=pvd_meta,
            events_ingested=new_events_total,
        )
