"""
Government & Regulatory Observation Node (Live Federal Register API).

Observes proposed rules, final rules, agency notices, effective dates,
comment deadlines, and CFR citations directly from federalregister.gov/api/v1.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import List, Optional

import httpx

from ..protocol.events import (
    Claim,
    EpistemicClass,
    EvidenceClass,
    EvidenceEvent,
    MultidimensionalTime,
    RelationshipAssertion,
    SourceProvenance,
)
from ..protocol.messages import InvestigationRequest, NodeResponse
from .base import ObservationNode


FR_API_URL = "https://www.federalregister.gov/api/v1/documents.json"


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:48] or "unknown"


def _parse_date(date_str: Optional[str], fallback: datetime) -> datetime:
    if not date_str:
        return fallback
    try:
        dt = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return fallback


class GovernmentRegulatoryNode(ObservationNode):
    """Live Federal Register specialist node supporting autonomous ingestion and mesh queries."""

    def __init__(
        self,
        node_id: str = "gov-regulatory-01",
        operator_id: str = "op-truthtrail-gov",
        secret_key: str = "truthtrail-gov-key-v1",
        timeout_seconds: float = 15.0,
    ) -> None:
        super().__init__(node_id=node_id, domain="government_legislation", operator_id=operator_id, secret_key=secret_key)
        self.timeout_seconds = timeout_seconds

    def observe(
        self,
        query: str = "",
        limit: int = 5,
        doc_types: Optional[List[str]] = None,
    ) -> List[EvidenceEvent]:
        params: list[tuple[str, str]] = [("per_page", str(limit))]
        if query:
            params.append(("conditions[term]", query))
        for dt in (doc_types or ["PRORULE", "RULE"]):
            params.append(("conditions[type][]", dt))

        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.get(FR_API_URL, params=params, follow_redirects=True)
            resp.raise_for_status()
            data = resp.json()

        now = datetime.now(timezone.utc)
        events: List[EvidenceEvent] = []
        for doc in data.get("results", [])[:limit]:
            doc_num = str(doc.get("document_number") or _slug(doc.get("title", "doc")))
            title = str(doc.get("title") or "Untitled Regulatory Action")
            abstract = str(doc.get("abstract") or title)[:400]
            doc_type = str(doc.get("type") or "Rule")
            html_url = str(doc.get("html_url") or f"https://www.federalregister.gov/d/{doc_num}")

            pub_dt = _parse_date(doc.get("publication_date"), now)
            eff_dt = _parse_date(doc.get("effective_on"), pub_dt)

            agencies = doc.get("agencies") or []
            agency_ids: List[str] = []
            for ag in agencies:
                slug = ag.get("slug") or _slug(ag.get("name", "us-agency"))
                agency_ids.append(f"agency:{slug}")
            if not agency_ids:
                agency_ids = ["agency:us-federal-government"]

            rule_entity_id = f"reg:fr-{doc_num}"
            relation_type = "proposed_regulation" if "proposed" in doc_type.lower() else "enacted_regulation"
            relationships = [
                RelationshipAssertion(
                    source_entity_id=ag_id,
                    target_entity_id=rule_entity_id,
                    relation_type=relation_type,
                    is_direct=True,
                    effective_start=eff_dt,
                    confidence=0.96,
                    attributes={
                        "document_number": doc_num,
                        "doc_type": doc_type,
                        "title": title,
                        "docket_ids": doc.get("docket_ids") or [],
                        "cfr_references": doc.get("cfr_references") or [],
                    },
                )
                for ag_id in agency_ids
            ]

            ev = EvidenceEvent(
                event_id=f"fr-{doc_num}",
                node_id=self.node_id,
                epistemic_class=EpistemicClass.OBSERVATION,
                evidence_class=EvidenceClass.PRIMARY,
                event_type=f"federal_register_{_slug(doc_type)}",
                subject=agency_ids,
                objects=[rule_entity_id],
                claims=[
                    Claim(
                        claim_id=f"claim-fr-{doc_num}",
                        text=f"{doc_type}: {title} — {abstract}",
                        attributed_to=agencies[0].get("name", "Federal Register") if agencies else "Federal Register",
                        status="reported",
                        confidence=0.96,
                    )
                ],
                source=SourceProvenance(
                    publisher="Federal Register (NARA/OFR)",
                    url=html_url,
                    source_id=f"federalregister:{doc_num}",
                    lineage_id=f"lin_fr_{doc_num}",
                    directness="direct",
                    reliability=0.98,
                ),
                time=MultidimensionalTime(
                    event_time=pub_dt,
                    effective_time=eff_dt,
                    published_at=pub_dt,
                    observed_at=now,
                    recorded_at=now,
                ),
                geography=["US"],
                topics=[t for t in (doc.get("topics") or []) if isinstance(t, str)] or [doc_type.lower()],
                relationships=relationships,
                confidence=0.96,
                payload={
                    "document_number": doc_num,
                    "title": title,
                    "type": doc_type,
                    "abstract": abstract,
                    "agencies": [a.get("name") for a in agencies if a.get("name")],
                    "comments_close_on": doc.get("comments_close_on"),
                    "effective_on": doc.get("effective_on"),
                },
            )
            events.append(ev)

        return self._emit(events)

    def handle_request(self, request: InvestigationRequest) -> NodeResponse:
        terms = " ".join(request.keywords or request.entity_scope) or request.question
        # Trim long question into focused search terms
        clean_terms = " ".join(re.findall(r"[A-Za-z0-9]{4,}", terms)[:6])
        try:
            events = self.observe(query=clean_terms, limit=5)
            return NodeResponse(
                request_id=request.request_id,
                node_id=self.node_id,
                status="completed",
                reason=f"Retrieved {len(events)} Federal Register record(s) for '{clean_terms}'.",
                events=events,
            )
        except Exception as exc:
            return NodeResponse(
                request_id=request.request_id,
                node_id=self.node_id,
                status="deferred",
                reason=f"Federal Register fetch failed: {exc}",
                events=[],
            )
