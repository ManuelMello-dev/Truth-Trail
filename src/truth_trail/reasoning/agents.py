"""
The Six Specialized Reasoning Agents of the Truth Trail Mesh (Section 5).

  1. CorrelationAgent          - Cross-domain relationship discovery (direct vs inferred)
  2. PeripheralDiscoveryAgent  - Quantitative PVD (via pvd-mesh) + graph-structural latent variable discovery
  3. TemporalAgent             - Sequence ordering, filing-availability lags, delayed propagation
  4. MultiscaleAgent           - S0..S4 graph projections & cross-scale consistency checks
  5. AdversarialAgent          - Counterevidence, strongest alternative explanations, lineage/echo-chamber audit
  6. ScenarioAgent             - Conditional anticipatory scenario trees with invalidation conditions
"""

from __future__ import annotations

import uuid
from collections import defaultdict
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from pvd import PVDConfig, VariableSeries
from pydantic import BaseModel, Field

from ..graph.multiscale import MultiscaleConsistencyReport, evaluate_multiscale_consistency
from ..graph.store import TemporalEdge, TemporalGraphStore
from ..protocol.events import EpistemicClass, EvidenceEvent
from ..protocol.hypothesis import (
    AlternativeExplanation,
    EvidenceCitation,
    PeripheralProposal,
    PeripheralVariableType,
    RichHypothesis,
    ScenarioBranch,
    ScenarioTree,
)
from ..protocol.messages import InvestigationRequest
from .pvd_bridge import TruthTrailPVDBridge


class CorrelationFinding(BaseModel):
    entity_a: str
    entity_b: str
    domains_bridged: List[str]
    direct_relations: List[str]
    inferred_relations: List[str]
    supporting_event_ids: List[str]
    is_direct: bool
    note: str


class TemporalFinding(BaseModel):
    earliest_event_time: Optional[datetime] = None
    latest_published_at: Optional[datetime] = None
    max_disclosure_lag_days: int = 0
    avg_disclosure_lag_days: float = 0.0
    chronological_sequence: List[str] = Field(default_factory=list)
    availability_warnings: List[str] = Field(default_factory=list)


class CorrelationAgent:
    """Identifies relationships across domains, strictly separating direct vs inferred co-mentions."""

    agent_id = "correlation-agent"

    def analyze(self, store: TemporalGraphStore, hypothesis: RichHypothesis) -> Tuple[List[CorrelationFinding], List[InvestigationRequest]]:
        edges = store.query_edges()
        events_by_id = {e.event_id: e for e in store.list_events(limit=500)}
        pair_edges: Dict[Tuple[str, str], List[TemporalEdge]] = defaultdict(list)

        for ed in edges:
            pair_edges[(ed.source_entity_id, ed.target_entity_id)].append(ed)

        findings: List[CorrelationFinding] = []
        for (src, tgt), grp in pair_edges.items():
            direct = sorted({e.relation_type for e in grp if e.is_direct})
            inferred = sorted({e.relation_type for e in grp if not e.is_direct})
            ev_ids = sorted({e.event_id for e in grp})
            nodes = sorted({events_by_id[eid].node_id for eid in ev_ids if eid in events_by_id})
            is_direct = len(direct) > 0
            note = (
                f"Direct sourced relation(s) {direct}."
                if is_direct
                else f"Inferred co-occurrence only ({inferred}); does NOT establish influence without primary corroboration."
            )
            findings.append(
                CorrelationFinding(
                    entity_a=src,
                    entity_b=tgt,
                    domains_bridged=nodes,
                    direct_relations=direct,
                    inferred_relations=inferred,
                    supporting_event_ids=ev_ids,
                    is_direct=is_direct,
                    note=note,
                )
            )

        # Generate cross-domain investigation requests if a domain node hasn't contributed yet
        observed_nodes = {e.node_id for e in events_by_id.values()}
        requests: List[InvestigationRequest] = []
        for target_node, domain_q, outputs in [
            (
                "gov-regulatory-01",
                f"Check proposed/enacted federal regulations affecting {', '.join(hypothesis.entity_scope) or hypothesis.statement[:60]}.",
                ["regulatory_proposals", "agency_timelines", "counterevidence"],
            ),
            (
                "sec-ownership-01",
                f"Check institutional ownership and SEC filings for {', '.join(hypothesis.entity_scope) or 'affected issuers'}.",
                ["ownership_changes", "filing_availability_lags", "corporate_actions"],
            ),
            (
                "news-wire-01",
                f"Check independent wire reporting and competing claims regarding {hypothesis.statement[:80]}.",
                ["independent_reports", "source_lineages", "contradictory_claims"],
            ),
        ]:
            if target_node not in observed_nodes:
                requests.append(
                    InvestigationRequest(
                        request_id=f"req-{uuid.uuid4().hex[:8]}",
                        origin=self.agent_id,
                        target=target_node,
                        question=domain_q,
                        entity_scope=list(hypothesis.entity_scope),
                        keywords=list(hypothesis.entity_scope),
                        requested_outputs=outputs,
                        priority=0.80,
                        hypothesis_id=hypothesis.hypothesis_id,
                    )
                )

        return findings, requests


class PeripheralDiscoveryAgent:
    """
    Finds omitted variables via TWO complementary channels:
      1. Quantitative PVD (`pvd-mesh` PVDEngine) whenever time-series data is supplied
      2. Graph-structural peripheral discovery over the Evidence Fabric (unlinked upstream
         agencies, missing node domains, high-lag disclosures, and unexamined constraints)
    """

    agent_id = "peripheral-discovery-agent"

    def __init__(self, pvd_config: Optional[PVDConfig] = None) -> None:
        self.bridge = TruthTrailPVDBridge(config=pvd_config)

    def analyze(
        self,
        store: TemporalGraphStore,
        hypothesis: RichHypothesis,
        series_list: Optional[List[VariableSeries]] = None,
        pvd_target_id: Optional[str] = None,
        pvd_predictor_ids: Optional[List[str]] = None,
        resample_freq: Optional[str] = None,
    ) -> Tuple[List[PeripheralProposal], Dict[str, object]]:
        proposals: List[PeripheralProposal] = []
        pvd_meta: Dict[str, object] = {}

        # Channel 1: Full quantitative PVD engine (5-stage OBSERVE..UPDATE + bias audit)
        if series_list and pvd_target_id and pvd_predictor_ids:
            q_props, pvd_report, bias_audit = self.bridge.discover_from_series(
                series_list=series_list,
                target_id=pvd_target_id,
                predictor_ids=pvd_predictor_ids,
                statement=hypothesis.statement,
                resample_freq=resample_freq,
            )
            proposals.extend(q_props)
            pvd_meta = {
                "pvd_cycle_id": pvd_report.cycle_id,
                "pvd_status": pvd_report.hypothesis.status.value,
                "baseline_brier": pvd_report.hypothesis.baseline_brier,
                "updated_brier": pvd_report.hypothesis.updated_brier,
                "cross_scale_triggers": len(pvd_report.triggers),
                "bias_audit": bias_audit.model_dump(),
            }

        # Channel 2: Graph-structural peripheral variable discovery (detects omitted evidence layers)
        events = store.list_events(limit=300)
        nodes_present = {e.node_id for e in events}
        edges = store.query_edges()
        rel_types = {e.relation_type for e in edges}

        # If we have regulatory proposals + ownership filings but no supply-chain or legal checks,
        # flag those omitted structural variables with explicit rejection tests.
        if "proposed_regulation" in rel_types and "supply_dependency" not in rel_types:
            proposals.append(
                PeripheralProposal(
                    variable_id="latent:upstream_supply_dependency",
                    name="Unobserved Upstream Supply-Chain & Infrastructure Constraints",
                    definition="Physical, utility, shipping, or supplier bottlenecks outside regulatory text.",
                    why_it_matters="Regulatory pressure interacts with physical capacity; alternative supply can absorb or amplify impact.",
                    variable_type=PeripheralVariableType.CONSTRAINT,
                    polarity="weakening",
                    score_S_z=0.55,
                    independent_lineages=["mesh:structural_gap_analysis"],
                    temporal_scope="forward_12m",
                    geographic_scope=["US", "Global"],
                    expected_direction="interrupting",
                    confidence=0.60,
                    uncertainty=0.40,
                    rejection_test="Reject if industry-node supplier audit confirms redundant domestic capacity > 125% of peak demand.",
                    accepted=True,
                )
            )

        if "sec-ownership-01" in nodes_present and "litigation" not in rel_types:
            proposals.append(
                PeripheralProposal(
                    variable_id="latent:legal_or_exemption_preemption",
                    name="Judicial Stay, Regulatory Exemption, or Lobbying Preemption",
                    definition="Administrative stay, court injunction, or compliance exemption delaying or neutralizing rule impact.",
                    why_it_matters="Proposed rules frequently face APA challenges or compliance extensions that break naive impact timelines.",
                    variable_type=PeripheralVariableType.PREEMPTION,
                    polarity="weakening",
                    score_S_z=0.58,
                    independent_lineages=["mesh:structural_gap_analysis"],
                    temporal_scope="policy_horizon",
                    geographic_scope=["US"],
                    expected_direction="interrupting",
                    confidence=0.62,
                    uncertainty=0.38,
                    rejection_test="Reject if final rule enters effect on schedule without administrative stay or federal court injunction.",
                    accepted=True,
                )
            )

        return proposals, pvd_meta


class TemporalAgent:
    """Analyzes event sequences, disclosure lags (published_at - event_time), and availability masks."""

    agent_id = "temporal-agent"

    def analyze(self, store: TemporalGraphStore) -> TemporalFinding:
        events = store.list_events(limit=300)
        if not events:
            return TemporalFinding()

        sorted_ev = sorted(events, key=lambda e: e.time.event_time)
        lags: List[int] = []
        warnings: List[str] = []
        seq: List[str] = []

        for ev in sorted_ev:
            lag_days = max(0, int((ev.time.published_at - ev.time.event_time).total_seconds() // 86400))
            lags.append(lag_days)
            if lag_days >= 30:
                warnings.append(
                    f"Material disclosure lag on {ev.event_id} ({ev.node_id}): occurred "
                    f"{ev.time.event_time.date().isoformat()}, publicly available "
                    f"{ev.time.published_at.date().isoformat()} ({lag_days}d lag)."
                )
            seq.append(
                f"{ev.time.event_time.date().isoformat()} [pub {ev.time.published_at.date().isoformat()}] "
                f"{ev.node_id}:{ev.event_type} ({ev.epistemic_class.value})"
            )

        return TemporalFinding(
            earliest_event_time=sorted_ev[0].time.event_time,
            latest_published_at=max(e.time.published_at for e in sorted_ev),
            max_disclosure_lag_days=max(lags) if lags else 0,
            avg_disclosure_lag_days=round(sum(lags) / max(len(lags), 1), 2),
            chronological_sequence=seq[:15],
            availability_warnings=warnings[:8],
        )


class MultiscaleAgent:
    """Projects the Temporal Graph across S0..S4 and exposes cross-scale divergences."""

    agent_id = "multiscale-agent"

    def analyze(self, store: TemporalGraphStore) -> MultiscaleConsistencyReport:
        return evaluate_multiscale_consistency(store)


class AdversarialAgent:
    """
    Constructs the strongest reasonable alternative explanations, audits source-lineage
    independence (anti-syndication), classifies contradictory evidence, and populates
    the mandatory anti-echo-chamber fields on every consequential hypothesis.
    """

    agent_id = "adversarial-agent"

    def analyze(
        self,
        store: TemporalGraphStore,
        hypothesis: RichHypothesis,
        peripheral_proposals: List[PeripheralProposal],
    ) -> RichHypothesis:
        updated = hypothesis.model_copy(deep=True)
        events = store.list_events(limit=300)

        supporting: List[EvidenceCitation] = []
        contradictory: List[EvidenceCitation] = []
        counter_terms = ("delay", "exempt", "reject", "withdraw", "decline", "drop", "oversupply", "oppose", "stay", "lawsuit", "challenge")

        for ev in events:
            text_blob = " ".join(c.text for c in ev.claims) or ev.event_type
            citation = EvidenceCitation(
                event_id=ev.event_id,
                node_id=ev.node_id,
                publisher=ev.source.publisher,
                lineage_id=ev.source.lineage_id,
                summary=text_blob[:220],
                confidence=ev.confidence,
                published_at=ev.time.published_at,
            )
            if any(term in text_blob.lower() for term in counter_terms):
                contradictory.append(citation)
            else:
                supporting.append(citation)

        updated.supporting_evidence = supporting
        updated.contradictory_evidence = contradictory
        updated.source_independence = store.audit_source_independence(events)

        # Build strongest reasonable alternative explanations
        alternatives: List[AlternativeExplanation] = []
        weakening_pvd = [
            p for p in peripheral_proposals
            if p.polarity in ("weakening", "falsifying", "interrupting", "confounding")
            or p.variable_type in (
                PeripheralVariableType.CONFOUNDER,
                PeripheralVariableType.COMMON_CAUSE,
                PeripheralVariableType.PREEMPTION,
            )
        ]

        if weakening_pvd:
            names = ", ".join(p.name for p in weakening_pvd[:3])
            alternatives.append(
                AlternativeExplanation(
                    explanation_id=f"alt-pvd-{uuid.uuid4().hex[:6]}",
                    proposed_by=self.agent_id,
                    statement=(
                        f"Observed dynamics may be driven, interrupted, or confounded by omitted peripheral "
                        f"variables ({names}) rather than the baseline hypothesis mechanism alone."
                    ),
                    supporting_event_ids=[eid for p in weakening_pvd for eid in p.evidence_event_ids][:6],
                    plausibility=round(min(0.85, max(p.score_S_z for p in weakening_pvd)), 3),
                    distinguishing_test=weakening_pvd[0].rejection_test,
                )
            )

        # Always generate market-already-priced / coincidental timing alternative
        alternatives.append(
            AlternativeExplanation(
                explanation_id=f"alt-timing-{uuid.uuid4().hex[:6]}",
                proposed_by=self.agent_id,
                statement=(
                    "Institutional filings reflect backward-looking reporting periods (with 15–45 day SEC disclosure lags) "
                    "and public markets may have already priced in or diverged from the regulatory timeline."
                ),
                supporting_event_ids=[e.event_id for e in events if e.node_id == "sec-ownership-01"][:4],
                plausibility=0.58,
                distinguishing_test=(
                    "Compare filing report_date vs regulatory publication_date using the availability mask; "
                    "reject causal link if positioning shifts strictly predate public rule notice without prior docket activity."
                ),
            )
        )

        if updated.source_independence.syndication_warning:
            alternatives.append(
                AlternativeExplanation(
                    explanation_id=f"alt-synd-{uuid.uuid4().hex[:6]}",
                    proposed_by=self.agent_id,
                    statement=(
                        "Apparent multi-source corroboration may be an artifact of wire syndication: "
                        + updated.source_independence.syndication_warning
                    ),
                    plausibility=0.65,
                    distinguishing_test="Require >= 2 primary-source lineages from distinct observation nodes before raising confidence.",
                )
            )

        updated.alternative_explanations = alternatives

        # Ensure assumptions and falsification conditions are always explicit
        if not updated.assumptions:
            updated.assumptions = [
                "Observed regulatory/filing signals are not fully preempted by exemptions, stays, or prior market pricing.",
                "Entity resolution accurately links issuer filings, agencies, and affected sector dependencies.",
                "Evidence lineages represent independent signals rather than circular reporting.",
            ]
        if not updated.falsification_conditions:
            updated.falsification_conditions = [
                "Proposed regulation is withdrawn, indefinitely delayed, or enjoined in federal court.",
                "Out-of-sample PVD validation shows omitted confounders attenuate baseline X -> Y effect by >= 45%.",
                "Subsequent primary filings (13F/10-K/8-K) show institutional exposure moving opposite to hypothesized direction.",
            ]

        return updated


class ScenarioAgent:
    """
    Constructs conditional Scenario Trees (Section 5C).
    Never claims deterministic prediction; every branch carries required conditions,
    evidence for/against, time horizon, likelihood range, observable indicators, and
    an explicit invalidation condition ("less plausible if condition Z occurs").
    """

    agent_id = "scenario-agent"

    def build_tree(
        self,
        hypothesis: RichHypothesis,
        peripheral_proposals: List[PeripheralProposal],
    ) -> ScenarioTree:
        supp_ids = [c.event_id for c in hypothesis.supporting_evidence[:4]]
        contra_ids = [c.event_id for c in hypothesis.contradictory_evidence[:4]]
        top_interrupt = next(
            (p for p in peripheral_proposals if p.variable_type == PeripheralVariableType.PREEMPTION),
            None,
        )
        top_constraint = next(
            (p for p in peripheral_proposals if p.variable_type == PeripheralVariableType.CONSTRAINT),
            None,
        )
        preempt_label = top_interrupt.name if top_interrupt else "Regulatory exemption, judicial stay, or macro regime break"
        constraint_label = top_constraint.name if top_constraint else "Upstream supply-chain or utility constraint"

        branches = [
            ScenarioBranch(
                branch_id="br_enacted_bottleneck",
                parent_branch_id=None,
                label="Baseline progression with compounding peripheral constraint",
                conditions_required=[
                    "Primary policy/structural catalyst proceeds without stay or exemption",
                    f"Peripheral constraint ({constraint_label}) remains tight or worsens",
                ],
                supporting_evidence=supp_ids,
                counter_evidence=contra_ids,
                time_horizon="3–12 months",
                likelihood_range=(0.25, 0.45),
                observable_indicators=[
                    "Final rule publication in Federal Register without extended compliance grace period",
                    "Rising capacity utilization / input cost spreads in primary industrial series",
                    "Sequential institutional exposure shifts in next quarterly 13F-HR cycle",
                ],
                invalidation_condition=(
                    f"This scenario becomes less plausible if {preempt_label} occurs or alternative supply absorbs >= 50% of demand."
                ),
            ),
            ScenarioBranch(
                branch_id="br_absorbed_mitigated",
                parent_branch_id=None,
                label="Partial absorption via substitution, inventory buffers, or adaptive capacity",
                conditions_required=[
                    "Catalyst proceeds, but affected institutions/suppliers substitute inputs or draw inventories",
                    "Credit conditions remain orderly enough to finance transition",
                ],
                supporting_evidence=supp_ids[:2],
                counter_evidence=contra_ids[:2],
                time_horizon="3–9 months",
                likelihood_range=(0.30, 0.50),
                observable_indicators=[
                    "Rising inventory-to-sales buffers or supplier diversification disclosures in 10-K/8-K filings",
                    "Stable or narrowing credit spreads alongside muted price pass-through",
                ],
                invalidation_condition=(
                    "This scenario becomes less plausible if inventory buffers draw down below historical 25th percentile while prices accelerate."
                ),
            ),
            ScenarioBranch(
                branch_id="br_preempted_invalidated",
                parent_branch_id=None,
                label="Preemption, delay, or macro regime reversal",
                conditions_required=[
                    f"Preemptive factor triggers: {preempt_label}",
                    "Demand cooling, exemption, or legal injunction interrupts baseline progression",
                ],
                supporting_evidence=contra_ids,
                counter_evidence=supp_ids[:2],
                time_horizon="1–6 months",
                likelihood_range=(0.20, 0.40),
                observable_indicators=[
                    "Federal Register withdrawal/extension notice or court stay docket entry",
                    "Sharp widening of corporate credit spreads or macro demand contraction",
                ],
                invalidation_condition=(
                    "This scenario becomes less plausible if enforcement begins on schedule with no legal stay and tightening physical constraints."
                ),
            ),
        ]

        return ScenarioTree(
            tree_id=f"scen-{uuid.uuid4().hex[:8]}",
            hypothesis_id=hypothesis.hypothesis_id,
            root_trigger=hypothesis.statement,
            branches=branches,
        )
