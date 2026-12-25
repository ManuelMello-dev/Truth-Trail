"""
Truth Trail Mesh Communication Protocol.

Four structured message types for inter-agent and node-to-mesh exchange:
  1. ObservationMessage      - Reports sourced EvidenceEvents
  2. HypothesisMessage       - Proposes or updates an explanation
  3. InvestigationRequest    - Asks a specialist node to investigate a scoped question
  4. AdjudicationMessage     - Reports Z³ evaluation, revision, or rejection
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from .events import EvidenceEvent


class MeshMessageType(str, Enum):
    OBSERVATION = "observation"
    HYPOTHESIS = "hypothesis"
    INVESTIGATION_REQUEST = "investigation_request"
    ADJUDICATION = "adjudication"


class AdjudicationAction(str, Enum):
    """Exact 7 operational state transitions emitted by the Z³ Adjudicator."""

    HOLD_STABLE = "HOLD_STABLE"
    NEW_EVIDENCE = "NEW_EVIDENCE"
    EXPAND_HYPOTHESIS = "EXPAND_HYPOTHESIS"
    REQUEST_PERIPHERAL_ANALYSIS = "REQUEST_PERIPHERAL_ANALYSIS"
    REQUEST_COUNTEREVIDENCE = "REQUEST_COUNTEREVIDENCE"
    REVISE_MODEL = "REVISE_MODEL"
    REJECT_HYPOTHESIS = "REJECT_HYPOTHESIS"


class ObservationMessage(BaseModel):
    message_type: Literal["observation"] = "observation"
    origin: str
    events: List[EvidenceEvent]
    sent_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class HypothesisMessage(BaseModel):
    message_type: Literal["hypothesis"] = "hypothesis"
    origin: str
    hypothesis_id: str
    version: int
    statement: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    sent_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class InvestigationRequest(BaseModel):
    message_type: Literal["investigation_request"] = "investigation_request"
    request_id: str
    origin: str
    target: str
    question: str
    entity_scope: List[str] = Field(default_factory=list)
    keywords: List[str] = Field(default_factory=list)
    time_horizon: Dict[str, str] = Field(default_factory=dict)
    requested_outputs: List[str] = Field(default_factory=list)
    priority: float = Field(default=0.7, ge=0.0, le=1.0)
    hypothesis_id: Optional[str] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class NodeResponse(BaseModel):
    """Response returned by an ObservationNode after accepting, deferring, or rejecting a request."""

    request_id: str
    node_id: str
    status: Literal["accepted", "completed", "deferred", "rejected"]
    reason: str = ""
    events: List[EvidenceEvent] = Field(default_factory=list)
    responded_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class AdjudicationMessage(BaseModel):
    message_type: Literal["adjudication"] = "adjudication"
    adjudication_id: str
    hypothesis_id: str
    hypothesis_version: int
    action: AdjudicationAction
    novelty: float = Field(..., ge=0.0, le=1.0)
    phi: float = Field(..., ge=0.0, le=1.0, description="Model coherence / structural alignment")
    sigma: float = Field(..., ge=0.0, le=1.0, description="Uncertainty / noise / disagreement")
    source_independence: float = Field(..., ge=0.0, le=1.0)
    contradiction_load: float = Field(..., ge=0.0, le=1.0)
    coherence_warning: Optional[str] = None
    rationale: str
    recommended_requests: List[InvestigationRequest] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
