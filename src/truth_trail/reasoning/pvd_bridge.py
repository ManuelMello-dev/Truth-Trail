"""
PVD Bridge: Integrates the independent `pvd` (Peripheral Variable Discovery) engine
into Truth Trail's Cross-Domain Reasoning Mesh (Section 5B).

Responsibilities:
  - Maps PVD `ValidationResult` (CausalRole + Polarity + ScoreBreakdown + OutcomeShift)
    into Truth Trail's 7-type `PeripheralVariableType` taxonomy:
      confounder | mediator | moderator | constraint | preemption | common_cause | latent_variable
  - Produces complete `PeripheralProposal` records including definition, why_it_matters,
    independent source lineages, temporal/geographic scope, confidence/uncertainty,
    and an explicit falsifiable `rejection_test`.
  - Enforces PVD's anti-confirmation-bias audit alongside Truth Trail's anti-echo-chamber rules.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from pvd import (
    BiasAuditReport,
    CausalRole,
    CycleReport,
    Hypothesis as PVDHypothesis,
    Polarity,
    PVDConfig,
    PVDEngine,
    ValidationResult,
    VariableSeries,
)

from ..protocol.hypothesis import PeripheralProposal, PeripheralVariableType


def map_causal_role_to_variable_type(res: ValidationResult) -> PeripheralVariableType:
    """Map PVD causal identification + polarity onto Truth Trail's 7-role taxonomy."""
    role = res.causal.causal_role
    pol = res.polarity

    if role == CausalRole.CONFOUNDER:
        if res.causal.x_effect_attenuation >= 0.55:
            return PeripheralVariableType.COMMON_CAUSE
        return PeripheralVariableType.CONFOUNDER
    if role == CausalRole.MEDIATOR:
        return PeripheralVariableType.MEDIATOR
    if role == CausalRole.AMPLIFIER:
        return PeripheralVariableType.MODERATOR
    if role == CausalRole.INTERRUPTER:
        return PeripheralVariableType.PREEMPTION
    if role == CausalRole.DIRECT_DRIVER:
        if pol in (Polarity.WEAKENING, Polarity.FALSIFYING, Polarity.INTERRUPTING):
            return PeripheralVariableType.CONSTRAINT
        return PeripheralVariableType.CONSTRAINT if res.scale.value in ("industrial", "local") else PeripheralVariableType.MODERATOR
    return PeripheralVariableType.LATENT_VARIABLE


def _build_rejection_test(res: ValidationResult, var_type: PeripheralVariableType) -> str:
    """Generate a concrete empirical test that could reject the proposed peripheral variable."""
    vid = res.variable_id
    if var_type in (PeripheralVariableType.CONFOUNDER, PeripheralVariableType.COMMON_CAUSE):
        return (
            f"Reject '{vid}' as a confounder if controlling for it on held-out periods fails to "
            f"attenuate X -> Y partial coefficients by >= 20% or if temporal precedence reverses."
        )
    if var_type == PeripheralVariableType.PREEMPTION:
        return (
            f"Reject '{vid}' as a preemption/interrupter if the X -> Y correlation remains statistically "
            f"intact (Fisher-z p >= 0.05) during future top-quartile shocks of '{vid}'."
        )
    if var_type == PeripheralVariableType.MODERATOR:
        return (
            f"Reject '{vid}' as a moderator if the interaction term (X_proj * {vid}) loses significance "
            f"(p >= 0.05) on out-of-sample data."
        )
    return (
        f"Reject '{vid}' if adding it to X fails to maintain |ΔP(Y)| >= 0.03 or degrades "
        f"out-of-sample Brier score (ΔBrier < -0.005) over the next evaluation window."
    )


def validation_result_to_proposal(
    res: ValidationResult,
    geography: Optional[List[str]] = None,
    temporal_scope: str = "observed_window",
) -> PeripheralProposal:
    var_type = map_causal_role_to_variable_type(res)
    shift = res.outcome_shift

    if res.polarity == Polarity.INTERRUPTING:
        direction = "interrupting"
    elif res.polarity == Polarity.AMPLIFYING:
        direction = "nonlinear"
    elif shift.delta_p_high_z > 0.01:
        direction = "positive"
    elif shift.delta_p_high_z < -0.01:
        direction = "negative"
    else:
        direction = "unknown"

    why = (
        f"Detected at {res.scale.value} scale as {var_type.value} ({res.polarity.value}): "
        f"S(z)={res.score.S_z:.3f}, ΔP(+1σ)={shift.delta_p_high_z:+.3f}, "
        f"FWL partial r={res.causal.partial_corr:+.2f}, OOS ΔBrier={shift.oos_delta_brier:+.4f}."
    )

    confidence = float(res.score.C_z)
    uncertainty = round(max(0.05, min(0.95, 1.0 - confidence)), 4)

    return PeripheralProposal(
        variable_id=res.variable_id,
        name=res.variable_name,
        definition=f"Peripheral observable '{res.variable_name}' sourced from {res.source} at {res.scale.value} scale.",
        why_it_matters=why,
        variable_type=var_type,
        polarity=res.polarity.value,
        score_S_z=res.score.S_z,
        delta_p=round(shift.delta_p_high_z, 4),
        oos_delta_brier=round(shift.oos_delta_brier, 5),
        evidence_event_ids=[],
        independent_lineages=[res.source],
        temporal_scope=temporal_scope,
        geographic_scope=geography or ["US"],
        expected_direction=direction,
        confidence=round(confidence, 4),
        uncertainty=uncertainty,
        rejection_test=_build_rejection_test(res, var_type),
        accepted=res.accepted,
    )


class TruthTrailPVDBridge:
    """Runs the quantitative PVDEngine and translates its discoveries into Truth Trail contracts."""

    def __init__(self, config: Optional[PVDConfig] = None) -> None:
        self.engine = PVDEngine(config=config or PVDConfig())

    def discover_from_series(
        self,
        series_list: List[VariableSeries],
        target_id: str,
        predictor_ids: List[str],
        statement: str,
        resample_freq: Optional[str] = None,
        geography: Optional[List[str]] = None,
    ) -> Tuple[List[PeripheralProposal], CycleReport, BiasAuditReport]:
        self.engine.observe(series_list)
        pvd_hyp = PVDHypothesis(
            hypothesis_id=f"pvd_{target_id}",
            statement=statement,
            target_id=target_id,
            predictor_ids=predictor_ids,
        )
        report = self.engine.run_cycle(pvd_hyp, resample_freq=resample_freq)
        scope = f"{report.time_range[0][:10]} -> {report.time_range[1][:10]}" if report.time_range else "observed_window"
        proposals = [
            validation_result_to_proposal(r, geography=geography, temporal_scope=scope)
            for r in report.accepted
        ]
        return proposals, report, report.bias_audit
