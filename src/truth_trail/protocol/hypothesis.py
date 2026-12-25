"""
Anti-Echo-Chamber Hypothesis Record, 7-Type Peripheral Variable Proposal,
and Conditional Scenario Tree Contracts.

Every consequential hypothesis MUST carry all 8 mandatory self-critique fields:
  1. supporting_evidence
  2. contradictory_evidence
  3. alternative_explanations
  4. missing_variables
  5. assumptions
  6. falsification_conditions
  7. confidence_history
  8. source_independence
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field


class PeripheralVariableType(str, Enum):
    """Truth Trail Section 5B 7-class variable taxonomy."""

    CONFOUNDER = "confounder"
    MEDIATOR = "mediator"
    MODERATOR = "moderator"
    CONSTRAINT = "constraint"
    PREEMPTION = "preemption"
    COMMON_CAUSE = "common_cause"
    LATENT_VARIABLE = "latent_variable"


class EvidenceCitation(BaseModel):
    event_id: str
    node_id: str
    publisher: str
    lineage_id: str
    summary: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    published_at: datetime


class AlternativeExplanation(BaseModel):
    explanation_id: str
    proposed_by: str
    statement: str
    supporting_event_ids: List[str] = Field(default_factory=list)
    plausibility: float = Field(..., ge=0.0, le=1.0)
    distinguishing_test: str


class PeripheralProposal(BaseModel):
    """
    Structured output required from the Peripheral Discovery Agent (Section 5B).
    Includes causal role classification, source lineage, scope, and a concrete rejection test.
    """

    variable_id: str
    name: str
    definition: str
    why_it_matters: str
    variable_type: PeripheralVariableType
    polarity: str
    score_S_z: float = Field(..., ge=0.0, le=1.0)
    delta_p: Optional[float] = None
    oos_delta_brier: Optional[float] = None
    evidence_event_ids: List[str] = Field(default_factory=list)
    independent_lineages: List[str] = Field(default_factory=list)
    temporal_scope: str = "unspecified"
    geographic_scope: List[str] = Field(default_factory=list)
    expected_direction: Literal["positive", "negative", "nonlinear", "interrupting", "unknown"] = "unknown"
    confidence: float = Field(..., ge=0.0, le=1.0)
    uncertainty: float = Field(..., ge=0.0, le=1.0)
    rejection_test: str
    accepted: bool = True


class ConfidencePoint(BaseModel):
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    version: int
    confidence: float = Field(..., ge=0.0, le=1.0)
    uncertainty: float = Field(..., ge=0.0, le=1.0)
    reason: str


class SourceIndependenceAudit(BaseModel):
    total_citations: int = 0
    unique_lineages: int = 0
    unique_publishers: int = 0
    unique_nodes: int = 0
    independence_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    syndication_warning: Optional[str] = None


class ScenarioBranch(BaseModel):
    """Single conditional future branch in an anticipatory scenario tree (Section 5C)."""

    branch_id: str
    parent_branch_id: Optional[str] = None
    label: str
    conditions_required: List[str]
    supporting_evidence: List[str] = Field(default_factory=list)
    counter_evidence: List[str] = Field(default_factory=list)
    time_horizon: str
    likelihood_range: Tuple[float, float] = Field(default=(0.2, 0.5))
    observable_indicators: List[str] = Field(default_factory=list)
    invalidation_condition: str


class ScenarioTree(BaseModel):
    tree_id: str
    hypothesis_id: str
    root_trigger: str
    branches: List[ScenarioBranch] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class RichHypothesis(BaseModel):
    """Full Truth Trail hypothesis carrying all 8 mandatory anti-echo-chamber fields."""

    hypothesis_id: str
    version: int = 1
    statement: str
    entity_scope: List[str] = Field(default_factory=list)
    status: Literal[
        "proposed",
        "under_investigation",
        "strengthened",
        "revised",
        "weakened",
        "rejected",
    ] = "proposed"
    confidence: float = Field(default=0.50, ge=0.0, le=1.0)
    uncertainty: float = Field(default=0.50, ge=0.0, le=1.0)

    # ── 8 Mandatory Anti-Echo-Chamber Fields (Section 12) ──
    supporting_evidence: List[EvidenceCitation] = Field(default_factory=list)
    contradictory_evidence: List[EvidenceCitation] = Field(default_factory=list)
    alternative_explanations: List[AlternativeExplanation] = Field(default_factory=list)
    missing_variables: List[PeripheralProposal] = Field(default_factory=list)
    assumptions: List[str] = Field(default_factory=list)
    falsification_conditions: List[str] = Field(default_factory=list)
    confidence_history: List[ConfidencePoint] = Field(default_factory=list)
    source_independence: SourceIndependenceAudit = Field(default_factory=SourceIndependenceAudit)

    # Anticipatory & Z³ attachments
    scenario_tree: Optional[ScenarioTree] = None
    z3_metrics: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
