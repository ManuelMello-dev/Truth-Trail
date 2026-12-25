"""
Truth Trail Evidence Protocol: EvidenceEvent, Epistemic Separation,
Multidimensional Time, Source Lineage, and Cryptographic Node Signatures.

Core invariants:
  1. Strict epistemic separation: OBSERVATION != CLAIM != HYPOTHESIS.
     A model-generated hypothesis can never silently become a verified fact.
  2. Multidimensional time: event_time, effective_time, published_at,
     observed_at, recorded_at prevent confusing occurrence with public availability.
  3. Source lineage: distinguishes 10 reprints of 1 wire story from 10 independent sources.
  4. Operator signature: proves source authenticity (who published it), never source accuracy.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class EpistemicClass(str, Enum):
    """Three non-collapsible epistemic layers."""

    OBSERVATION = "observation"   # What happened: sourced record/filing/measurement
    CLAIM = "claim"               # What someone claims happened: attributed statement
    HYPOTHESIS = "hypothesis"     # What the mesh infers might be happening


class EvidenceClass(str, Enum):
    PRIMARY = "primary"           # Official filing, statute, court docket, primary measurement
    SECONDARY = "secondary"       # Independent reporting or analysis citing primary sources
    DERIVED = "derived"           # Aggregated or mesh-computed signal


class Claim(BaseModel):
    claim_id: str
    text: str
    attributed_to: str = "unspecified"
    status: Literal["reported", "corroborated", "disputed", "retracted", "corrected"] = "reported"
    confidence: float = Field(default=0.75, ge=0.0, le=1.0)


class SourceProvenance(BaseModel):
    publisher: str
    url: str
    source_id: str
    lineage_id: str = Field(
        ...,
        description="Canonical source-family ID grouping syndicated reprints of the same origin.",
    )
    directness: Literal["direct", "syndicated", "cited"] = "direct"
    reliability: float = Field(default=0.85, ge=0.05, le=1.0)


class MultidimensionalTime(BaseModel):
    """Five-dimensional temporal envelope preventing lookahead and availability bias."""

    event_time: datetime
    effective_time: Optional[datetime] = None
    published_at: datetime
    observed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    recorded_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class RelationshipAssertion(BaseModel):
    source_entity_id: str
    target_entity_id: str
    relation_type: str
    is_direct: bool = True
    effective_start: Optional[datetime] = None
    effective_end: Optional[datetime] = None
    confidence: float = Field(default=0.80, ge=0.0, le=1.0)
    attributes: Dict[str, Any] = Field(default_factory=dict)


class EvidenceEvent(BaseModel):
    """Fundamental interoperable unit published by every Truth Trail observation node."""

    event_id: str
    node_id: str
    epistemic_class: EpistemicClass = EpistemicClass.OBSERVATION
    evidence_class: EvidenceClass = EvidenceClass.PRIMARY
    event_type: str
    subject: List[str] = Field(default_factory=list)
    objects: List[str] = Field(default_factory=list)
    claims: List[Claim] = Field(default_factory=list)
    source: SourceProvenance
    time: MultidimensionalTime
    geography: List[str] = Field(default_factory=list)
    topics: List[str] = Field(default_factory=list)
    relationships: List[RelationshipAssertion] = Field(default_factory=list)
    revision: int = Field(default=1, ge=1)
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    operator_id: str = "unassigned-operator"
    signature: str = ""
    payload: Dict[str, Any] = Field(default_factory=dict)

    def canonical_signing_bytes(self) -> bytes:
        """Deterministic JSON representation excluding signature itself."""
        data = self.model_dump(mode="json", exclude={"signature"})
        return json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")


class NodeSigner:
    """
    Cryptographic operator signer for EvidenceEvents.
    Verifies authenticity and tamper resistance (distinct from factual accuracy).
    """

    def __init__(self, operator_id: str, secret_key: str) -> None:
        self.operator_id = operator_id
        self._key = secret_key.encode("utf-8")

    def sign(self, event: EvidenceEvent) -> EvidenceEvent:
        signed = event.model_copy(deep=True)
        signed.operator_id = self.operator_id
        digest = hmac.new(self._key, signed.canonical_signing_bytes(), hashlib.sha256).hexdigest()
        signed.signature = f"hmac-sha256:{digest}"
        return signed

    def verify(self, event: EvidenceEvent) -> bool:
        if not event.signature.startswith("hmac-sha256:"):
            return False
        expected = hmac.new(self._key, event.canonical_signing_bytes(), hashlib.sha256).hexdigest()
        provided = event.signature.split(":", 1)[1]
        return hmac.compare_digest(expected, provided)


def compute_lineage_id(title_or_text: str, origin_hint: Optional[str] = None) -> str:
    """
    Compute a canonical source-family lineage_id so syndicated reprints of the same
    wire story or press release collapse into one lineage instead of inflating confirmation counts.
    """
    cleaned = re.sub(r"\b(reuters|associated press|ap|bloomberg|pr newswire|business wire)\b", "", title_or_text.lower())
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    tokens = [t for t in cleaned.split() if len(t) >= 4][:10]
    key = "|".join(sorted(set(tokens))) if tokens else cleaned.strip()
    if origin_hint:
        key = f"{origin_hint.lower()}::{key}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:14]
    return f"lin_{digest}"
