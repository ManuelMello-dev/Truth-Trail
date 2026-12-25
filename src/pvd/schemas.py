"""
Strict data contracts for Peripheral Variable Discovery (PVD).

Covers all five analytical stages (OBSERVE, HYPOTHESIZE, PERIPHERAL, VALIDATE, UPDATE),
multiscale agents, candidate evaluation S(z) = f(R_z, T_z, I_z, C_z, D_z),
outcome shift ΔP(Y) = P(Y|X, z) - P(Y|X), causal identification diagnostics,
cross-scale triggers, and anti-confirmation-bias auditing.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class WorkflowStage(str, Enum):
    OBSERVE = "OBSERVE"
    HYPOTHESIZE = "HYPOTHESIZE"
    PERIPHERAL = "PERIPHERAL"
    VALIDATE = "VALIDATE"
    UPDATE = "UPDATE"


class Scale(str, Enum):
    LOCAL = "local"
    ORGANIZATIONAL = "organizational"
    INDUSTRIAL = "industrial"
    GLOBAL = "global"
    TEMPORAL = "temporal"


class Polarity(str, Enum):
    STRENGTHENING = "strengthening"
    AMPLIFYING = "amplifying"
    WEAKENING = "weakening"
    FALSIFYING = "falsifying"
    INTERRUPTING = "interrupting"
    CONFOUNDING = "confounding"
    NEUTRAL = "neutral"


class CausalRole(str, Enum):
    DIRECT_DRIVER = "direct_driver"
    CONFOUNDER = "confounder"
    MEDIATOR = "mediator"
    AMPLIFIER = "amplifier"
    INTERRUPTER = "interrupter"
    POTENTIAL_COLLIDER = "potential_collider"
    REVERSE_CAUSAL = "reverse_causal"
    NOISE = "noise"


class HypothesisStatus(str, Enum):
    INITIAL = "initial"
    STRENGTHENED = "strengthened"
    REVISED = "revised"
    WEAKENED = "weakened"
    FALSIFIED = "falsified"
    UNCHANGED = "unchanged"


class VariableSeries(BaseModel):
    """A sourced, timestamped observable series registered in the PVD mesh."""

    variable_id: str
    name: str
    scale: Scale
    source: str = Field(
        ...,
        description="Provenance identifier (e.g. 'fred:BLS_PPI', 'worldbank:WDI', 'sensor:fab_1').",
    )
    domain: str = "general"
    unit: str = ""
    reliability: float = Field(default=0.9, ge=0.05, le=1.0)
    timestamps: List[datetime]
    values: List[float]
    transform: Literal["level", "pct_change", "diff", "zscore", "lag", "rolling_stress"] = "level"
    parent_variable_id: Optional[str] = None
    lag_steps: int = 0
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("values")
    @classmethod
    def _validate_lengths(cls, v: List[float], info: Any) -> List[float]:
        timestamps = info.data.get("timestamps")
        if timestamps is not None and len(v) != len(timestamps):
            raise ValueError(
                f"timestamps length ({len(timestamps)}) must equal values length ({len(v)})"
            )
        if len(v) == 0:
            raise ValueError("VariableSeries must contain at least one observation")
        return v


class Hypothesis(BaseModel):
    """Core hypothesis H: X -> Y with baseline and post-PVD revised state."""

    hypothesis_id: str
    statement: str
    target_id: str
    predictor_ids: List[str] = Field(..., min_length=1)
    event_direction: Literal["above", "below"] = "above"
    event_threshold: Optional[float] = None
    event_quantile: float = Field(default=0.70, gt=0.05, lt=0.95)
    expected_effect_sign: Literal["positive", "negative"] = "positive"

    # Populated during HYPOTHESIZE
    resolved_threshold: Optional[float] = None
    baseline_probability_mean: Optional[float] = None
    baseline_probability_latest: Optional[float] = None
    baseline_brier: Optional[float] = None
    baseline_logloss: Optional[float] = None
    baseline_entropy: Optional[float] = None
    baseline_predictor_weights: Dict[str, float] = Field(default_factory=dict)

    # Populated during UPDATE
    expanded_predictor_ids: List[str] = Field(default_factory=list)
    updated_probability_mean: Optional[float] = None
    updated_probability_latest: Optional[float] = None
    updated_brier: Optional[float] = None
    updated_logloss: Optional[float] = None
    updated_entropy: Optional[float] = None
    updated_predictor_weights: Dict[str, float] = Field(default_factory=dict)
    status: HypothesisStatus = HypothesisStatus.INITIAL
    revision_summary: str = ""


class CandidateProposal(BaseModel):
    """Candidate peripheral variable z in Z proposed by a scale discovery agent."""

    candidate_id: str
    variable_id: str
    scale: Scale
    probe_track: Literal["supporting", "adversarial"]
    rationale: str
    triggered_by: Optional[str] = None
    trigger_depth: int = 0


class ScoreBreakdown(BaseModel):
    """Evaluation S(z) = f(R_z, T_z, I_z, C_z, D_z) with full component transparency."""

    R_z: float = Field(..., ge=0.0, le=1.0, description="Relationship strength")
    T_z: float = Field(..., ge=0.0, le=1.0, description="Temporal relevance")
    I_z: float = Field(..., ge=0.0, le=1.0, description="Potential impact")
    C_z: float = Field(..., ge=0.0, le=1.0, description="Evidence confidence")
    D_z: float = Field(..., ge=0.0, le=1.0, description="Independence from existing evidence")
    gate_multiplier: float = Field(..., ge=0.0, le=1.0)
    S_z: float = Field(..., ge=0.0, le=1.0, description="Composite evaluation score")
    weights: Dict[str, float] = Field(default_factory=dict)


class OutcomeShift(BaseModel):
    """Probabilistic shift ΔP(Y) = P(Y | X, z) - P(Y | X) and out-of-sample calibration gain."""

    delta_p_latest: float
    delta_p_high_z: float
    delta_p_low_z: float
    mean_abs_delta_p: float = Field(..., ge=0.0)
    ci_low: float
    ci_high: float
    sign_stability: float = Field(..., ge=0.0, le=1.0)
    oos_delta_brier: float
    oos_delta_logloss: float


class CausalDiagnostics(BaseModel):
    """Identification diagnostics stronger than raw conditional probability shift."""

    partial_corr: float = Field(..., ge=-1.0, le=1.0)
    partial_p_value: float = Field(..., ge=0.0, le=1.0)
    cond_mutual_info: float = Field(..., ge=0.0, le=1.0)
    optimal_lag: int
    granger_forward_f: float = Field(..., ge=0.0)
    granger_forward_p: float = Field(..., ge=0.0, le=1.0)
    granger_reverse_f: float = Field(..., ge=0.0)
    granger_reverse_p: float = Field(..., ge=0.0, le=1.0)
    temporal_precedence_ratio: float = Field(..., ge=0.0, le=1.0)
    x_effect_attenuation: float
    interaction_strength: float
    interaction_p_value: float = Field(..., ge=0.0, le=1.0)
    interrupter_score: float = Field(..., ge=0.0, le=1.0)
    collinearity_r2: float = Field(..., ge=0.0, le=1.0)
    source_independent: bool
    causal_role: CausalRole
    warnings: List[str] = Field(default_factory=list)


class ValidationResult(BaseModel):
    """Complete validation dossier for a single peripheral candidate variable z."""

    candidate_id: str
    variable_id: str
    variable_name: str
    scale: Scale
    source: str
    probe_track: Literal["supporting", "adversarial"]
    polarity: Polarity
    score: ScoreBreakdown
    outcome_shift: OutcomeShift
    causal: CausalDiagnostics
    accepted: bool
    rejection_reasons: List[str] = Field(default_factory=list)
    triggered_by: Optional[str] = None
    trigger_depth: int = 0
    sample_size: int = 0


class CrossScaleTrigger(BaseModel):
    """Typed cross-scale investigation trigger emitted when one scale makes a discovery."""

    trigger_id: str
    source_scale: Scale
    target_scale: Scale
    source_variable_id: str
    source_polarity: Polarity
    source_score: float
    reason: str
    depth: int
    dispatched_candidates: List[str] = Field(default_factory=list)


class BiasAuditReport(BaseModel):
    """Audit verifying the anti-confirmation-bias architectural invariant."""

    supporting_searched: int
    adversarial_searched: int
    supporting_evaluated: int
    adversarial_evaluated: int
    supporting_accepted: int
    adversarial_accepted: int
    weakening_or_falsifying_accepted: int
    search_parity_ratio: float
    evaluation_parity_ratio: float
    min_required_ratio: float
    confirmation_bias_risk: Literal["LOW", "MODERATE", "HIGH"]
    invariant_satisfied: bool
    notes: List[str] = Field(default_factory=list)


class PVDConfig(BaseModel):
    """Configuration governing PVD discovery, scoring, causal guards, and bias parity."""

    # Acceptance thresholds
    min_score: float = Field(default=0.38, ge=0.0, le=1.0)
    min_abs_delta_p: float = Field(default=0.03, ge=0.0, le=1.0)
    min_confidence: float = Field(default=0.35, ge=0.0, le=1.0)
    min_independence: float = Field(default=0.25, ge=0.0, le=1.0)
    max_collinearity_r2: float = Field(default=0.85, ge=0.1, le=0.99)
    require_oos_non_degradation: bool = True
    oos_brier_tolerance: float = Field(default=-0.005)
    reject_reverse_causal: bool = True

    # Scoring weights for S(z) = f(R_z, T_z, I_z, C_z, D_z)
    weight_R: float = 0.25
    weight_T: float = 0.15
    weight_I: float = 0.25
    weight_C: float = 0.20
    weight_D: float = 0.15
    arithmetic_blend: float = Field(default=0.55, ge=0.0, le=1.0)

    # Multiscale & cross-scale cascade limits
    max_candidates_per_scale: int = Field(default=12, ge=2)
    max_accepted_variables: int = Field(default=8, ge=1)
    max_trigger_depth: int = Field(default=2, ge=0, le=5)
    trigger_score_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    temporal_lags: List[int] = Field(default_factory=lambda: [1, 3, 6])
    enable_temporal_synthesis: bool = True

    # Anti-confirmation-bias parity invariant
    min_adversarial_ratio: float = Field(default=0.50, ge=0.50, le=1.0)

    # Statistical computation settings
    bootstrap_samples: int = Field(default=80, ge=20, le=1000)
    cv_splits: int = Field(default=4, ge=2, le=10)
    max_granger_lag: int = Field(default=4, ge=1, le=12)
    l2_reg: float = Field(default=1.0, gt=0.0)
    random_seed: int = 42
    recency_half_life_days: float = Field(default=180.0, gt=0.0)


class CycleReport(BaseModel):
    """Full structured output of one 5-stage PVD analytical cycle."""

    cycle_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    stages_executed: List[WorkflowStage]
    stage_durations_ms: Dict[str, float] = Field(default_factory=dict)
    aligned_observations: int
    time_range: Optional[List[str]] = None
    hypothesis: Hypothesis
    accepted: List[ValidationResult] = Field(default_factory=list)
    rejected: List[ValidationResult] = Field(default_factory=list)
    triggers: List[CrossScaleTrigger] = Field(default_factory=list)
    bias_audit: BiasAuditReport
    scale_summary: Dict[str, Dict[str, int]] = Field(default_factory=dict)
