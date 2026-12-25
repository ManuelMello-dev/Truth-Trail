"""
Z³ Adjudication Layer (Section 7).

Evaluates the state of evidence and hypotheses using:
  - novelty            : how much new non-redundant information recent evidence introduces
  - phi (Φ)            : structural coherence across observations and multiscale projections
  - sigma (σ)          : uncertainty, disagreement, and noise load
  - source_independence: true lineage diversity (immune to syndicated reprint inflation)
  - contradiction_load : proportion of contradictory evidence + adversarial PVD findings

Explicit anti-coherence-trap guard:
  "A perfectly coherent model can still be wrong."
  High Φ with low source independence or zero adversarial/peripheral coverage NEVER yields
  HOLD_STABLE — instead it triggers REQUEST_COUNTEREVIDENCE or REQUEST_PERIPHERAL_ANALYSIS.

Operational outputs (exact 7 transitions):
  HOLD_STABLE
  NEW_EVIDENCE
  EXPAND_HYPOTHESIS
  REQUEST_PERIPHERAL_ANALYSIS
  REQUEST_COUNTEREVIDENCE
  REVISE_MODEL
  REJECT_HYPOTHESIS
"""

from __future__ import annotations

import uuid
from typing import List, Optional

import numpy as np

from ..graph.multiscale import MultiscaleConsistencyReport
from ..protocol.hypothesis import PeripheralVariableType, RichHypothesis
from ..protocol.messages import AdjudicationAction, AdjudicationMessage, InvestigationRequest


class Z3Adjudicator:
    """Operational coherence, uncertainty, and state-transition adjudicator."""

    def adjudicate(
        self,
        hypothesis: RichHypothesis,
        multiscale_report: Optional[MultiscaleConsistencyReport] = None,
        new_events_count: int = 0,
        pvd_ran: bool = False,
    ) -> AdjudicationMessage:
        supp = hypothesis.supporting_evidence
        contra = hypothesis.contradictory_evidence
        total_ev = len(supp) + len(contra)

        # 1. Source independence (true lineage diversity, not raw citation count)
        indep_audit = hypothesis.source_independence
        source_indep = float(indep_audit.independence_ratio) if total_ev > 0 else 0.0
        multi_node_factor = min(1.0, indep_audit.unique_nodes / 3.0)
        effective_independence = float(np.clip(0.65 * source_indep + 0.35 * multi_node_factor, 0.0, 1.0))

        # 2. Novelty: bounded saturation of newly ingested evidence + newly discovered variables
        novelty = float(
            np.clip(
                1.0 - np.exp(-(new_events_count + 0.8 * len(hypothesis.missing_variables)) / 5.0),
                0.0,
                1.0,
            )
        )

        # 3. Contradiction load: contradictory citations + adversarial/falsifying PVD proposals
        ev_contra_ratio = len(contra) / max(total_ev, 1)
        falsifiers = [
            p for p in hypothesis.missing_variables
            if p.polarity == "falsifying"
            or p.variable_type in (PeripheralVariableType.COMMON_CAUSE, PeripheralVariableType.CONFOUNDER)
        ]
        interrupters = [
            p for p in hypothesis.missing_variables
            if p.polarity in ("weakening", "interrupting")
            or p.variable_type in (PeripheralVariableType.PREEMPTION, PeripheralVariableType.CONSTRAINT)
        ]
        pvd_contra = min(1.0, 0.40 * len(falsifiers) + 0.15 * len(interrupters))
        contradiction_load = float(np.clip(0.50 * ev_contra_ratio + 0.50 * pvd_contra, 0.0, 1.0))

        # 4. Coherence Φ: alignment of supporting evidence confidence + multiscale consistency
        mean_supp_conf = float(np.mean([c.confidence for c in supp])) if supp else 0.30
        scale_consistency = multiscale_report.overall_consistency if multiscale_report else 0.75
        phi = float(np.clip(0.50 * mean_supp_conf + 0.30 * scale_consistency + 0.20 * (1.0 - ev_contra_ratio), 0.0, 1.0))

        # 5. Uncertainty / Noise σ: epistemic uncertainty + contradiction + scale anomalies + low independence
        scale_anomaly_pen = min(0.35, 0.10 * (multiscale_report.anomalies_detected if multiscale_report else 0))
        sigma = float(
            np.clip(
                0.35 * (1.0 - effective_independence)
                + 0.35 * contradiction_load
                + 0.20 * hypothesis.uncertainty
                + scale_anomaly_pen,
                0.05,
                1.0,
            )
        )

        # Anti-coherence-trap check
        coherence_warning: Optional[str] = None
        if phi >= 0.75 and (effective_independence < 0.55 or len(hypothesis.alternative_explanations) == 0):
            coherence_warning = (
                f"Coherence trap guard: Φ={phi:.2f} is high, but source independence ({effective_independence:.2f}) "
                f"or adversarial coverage is insufficient. High coherence does not imply accuracy."
            )

        # Operational state transition decision
        recommended_requests: List[InvestigationRequest] = []
        if len(falsifiers) >= 1 and contradiction_load >= 0.65:
            action = AdjudicationAction.REJECT_HYPOTHESIS
            rationale = (
                f"Rejected: {len(falsifiers)} falsifying confounder/common-cause variable(s) and "
                f"contradiction_load={contradiction_load:.2f} collapse the baseline hypothesis."
            )
        elif not pvd_ran and len(hypothesis.missing_variables) == 0:
            action = AdjudicationAction.REQUEST_PERIPHERAL_ANALYSIS
            rationale = (
                "No peripheral variable analysis has been completed; hypothesis boundary may be incomplete."
            )
        elif coherence_warning is not None or (total_ev >= 2 and effective_independence < 0.45):
            action = AdjudicationAction.REQUEST_COUNTEREVIDENCE
            rationale = (
                f"Independent corroboration insufficient (independence={effective_independence:.2f}, Φ={phi:.2f}); "
                f"requesting independent counterevidence before stabilizing."
            )
            recommended_requests.append(
                InvestigationRequest(
                    request_id=f"req-z3-contra-{uuid.uuid4().hex[:6]}",
                    origin="z3-adjudicator",
                    target="news-wire-01",
                    question=f"Search independent source lineages for counterevidence or alternative accounts of: {hypothesis.statement[:90]}",
                    entity_scope=list(hypothesis.entity_scope),
                    requested_outputs=["counterevidence", "independent_lineages"],
                    priority=0.88,
                    hypothesis_id=hypothesis.hypothesis_id,
                )
            )
        elif contradiction_load >= 0.40 or (multiscale_report and multiscale_report.anomalies_detected > 0):
            action = AdjudicationAction.REVISE_MODEL
            rationale = (
                f"Material counterevidence/interrupters (contradiction_load={contradiction_load:.2f}) or "
                f"cross-scale divergences detected; revise model structure and conditional weights."
            )
        elif len(hypothesis.missing_variables) > 0 and novelty >= 0.35:
            action = AdjudicationAction.EXPAND_HYPOTHESIS
            rationale = (
                f"Novelty={novelty:.2f} with {len(hypothesis.missing_variables)} validated peripheral variable(s); "
                f"expand hypothesis boundary X -> X*."
            )
        elif new_events_count > 0 and sigma >= 0.45:
            action = AdjudicationAction.NEW_EVIDENCE
            rationale = (
                f"Ingested {new_events_count} new sourced event(s), but σ={sigma:.2f} remains elevated; "
                f"continue targeted monitoring."
            )
        else:
            action = AdjudicationAction.HOLD_STABLE
            rationale = (
                f"Evidence is multi-lineage independent ({effective_independence:.2f}), adversarial audit passed, "
                f"and Φ={phi:.2f} / σ={sigma:.2f} are within stable bounds."
            )

        return AdjudicationMessage(
            adjudication_id=f"adj-{uuid.uuid4().hex[:10]}",
            hypothesis_id=hypothesis.hypothesis_id,
            hypothesis_version=hypothesis.version,
            action=action,
            novelty=round(novelty, 4),
            phi=round(phi, 4),
            sigma=round(sigma, 4),
            source_independence=round(effective_independence, 4),
            contradiction_load=round(contradiction_load, 4),
            coherence_warning=coherence_warning,
            rationale=rationale,
            recommended_requests=recommended_requests,
        )
