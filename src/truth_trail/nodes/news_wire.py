"""
News & Wire Observation Node (Live Multi-Publisher RSS / Wire Feeds).

Extracts:
  - Reported events, publication dates, publishers, and attributed claims
  - Strict epistemic classification: news claims are tagged EpistemicClass.CLAIM,
    never silently promoted to verified OBSERVATION
  - Source lineage clustering (`compute_lineage_id`): ten publications repeating
    the same wire story share one `lineage_id` rather than counting as 10 confirmations
"""

from __future__ import annotations

import email.utils
import hashlib
import re
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import List, Optional, Tuple

import httpx

from ..protocol.events import (
    Claim,
    EpistemicClass,
    EvidenceClass,
    EvidenceEvent,
    MultidimensionalTime,
    RelationshipAssertion,
    SourceProvenance,
    compute_lineage_id,
)
from ..protocol.messages import InvestigationRequest, NodeResponse
from .base import ObservationNode


GNEWS_RSS_SEARCH = "https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
DEFAULT_FEEDS = [
    ("BBC Business", "https://feeds.bbci.co.uk/news/business/rss.xml"),
    ("NPR News", "https://feeds.npr.org/1001/rss.xml"),
]


def _parse_rss_date(raw: Optional[str], fallback: datetime) -> datetime:
    if not raw:
        return fallback
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt
    except Exception:
        return fallback


def _extract_entities_from_headline(text: str) -> List[str]:
    """Deterministic lightweight proper-noun / institutional phrase extractor."""
    matches = re.findall(r"\b(?:[A-Z][a-zA-Z0-9&]{2,}(?:\s+[A-Z][a-zA-Z0-9&]{2,}){0,2})\b", text)
    stop = {"The", "This", "That", "With", "From", "Into", "Over", "Under", "After", "Before", "News", "Update"}
    entities: List[str] = []
    for m in matches:
        if m in stop or len(m) < 3:
            continue
        slug = re.sub(r"[^a-z0-9]+", "-", m.lower()).strip("-")
        if slug and f"ent:{slug}" not in entities:
            entities.append(f"ent:{slug}")
    return entities[:5]


class NewsWireNode(ObservationNode):
    """Live RSS & multi-publisher wire search node with source-lineage clustering."""

    def __init__(
        self,
        node_id: str = "news-wire-01",
        operator_id: str = "op-truthtrail-news",
        secret_key: str = "truthtrail-news-key-v1",
        timeout_seconds: float = 15.0,
    ) -> None:
        super().__init__(node_id=node_id, domain="news_and_wires", operator_id=operator_id, secret_key=secret_key)
        self.timeout_seconds = timeout_seconds

    def _parse_rss_xml(
        self,
        xml_text: str,
        default_publisher: str,
        limit: int,
        topic_tag: str,
    ) -> List[EvidenceEvent]:
        root = ET.fromstring(xml_text)
        now = datetime.now(timezone.utc)
        items = root.findall(".//item")[:limit]
        events: List[EvidenceEvent] = []

        for item in items:
            raw_title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub_raw = item.findtext("pubDate")
            pub_dt = _parse_rss_date(pub_raw, now)
            source_el = item.find("source")

            # Google News RSS formats titles as "Headline - Publisher"
            publisher = default_publisher
            title = raw_title
            if source_el is not None and source_el.text:
                publisher = source_el.text.strip()
            if " - " in raw_title:
                head, tail = raw_title.rsplit(" - ", 1)
                if len(tail) <= 45:
                    title = head.strip()
                    if publisher == default_publisher:
                        publisher = tail.strip()

            # Compute canonical source lineage (groups wire syndications of same story)
            lineage_id = compute_lineage_id(title)
            ev_hash = hashlib.sha256(f"{publisher}|{title}|{link}".encode("utf-8")).hexdigest()[:12]
            event_id = f"news-{ev_hash}"

            entities = _extract_entities_from_headline(title)
            subjects = entities[:1] or [f"pub:{re.sub(r'[^a-z0-9]+', '-', publisher.lower()).strip('-')}"]
            objects = entities[1:4]

            # Co-occurrence in news is explicitly marked as `is_direct=False` ("co_mentioned")
            # so the mesh never confuses co-appearance with established influence!
            relationships: List[RelationshipAssertion] = []
            if len(entities) >= 2:
                for obj in entities[1:3]:
                    relationships.append(
                        RelationshipAssertion(
                            source_entity_id=entities[0],
                            target_entity_id=obj,
                            relation_type="co_mentioned",
                            is_direct=False,
                            confidence=0.55,
                            attributes={"headline": title, "publisher": publisher},
                        )
                    )

            is_wire = any(w in publisher.lower() for w in ("reuters", "associated press", "ap news", "bloomberg"))
            directness = "syndicated" if ("yahoo" in publisher.lower() or "msn" in publisher.lower()) else "direct"

            ev = EvidenceEvent(
                event_id=event_id,
                node_id=self.node_id,
                epistemic_class=EpistemicClass.CLAIM,
                evidence_class=EvidenceClass.SECONDARY,
                event_type="news_report",
                subject=subjects,
                objects=objects,
                claims=[
                    Claim(
                        claim_id=f"claim-{event_id}",
                        text=title,
                        attributed_to=publisher,
                        status="reported",
                        confidence=0.82 if is_wire else 0.72,
                    )
                ],
                source=SourceProvenance(
                    publisher=publisher,
                    url=link or "https://news.google.com",
                    source_id=f"rss:{ev_hash}",
                    lineage_id=lineage_id,
                    directness=directness,
                    reliability=0.85 if is_wire else 0.75,
                ),
                time=MultidimensionalTime(
                    event_time=pub_dt,
                    published_at=pub_dt,
                    observed_at=now,
                    recorded_at=now,
                ),
                geography=["US"],
                topics=[topic_tag] if topic_tag else ["news"],
                relationships=relationships,
                confidence=0.78 if is_wire else 0.70,
                payload={"headline": title, "publisher": publisher},
            )
            events.append(ev)

        return events

    def observe(self, query: str = "", limit: int = 6) -> List[EvidenceEvent]:
        events: List[EvidenceEvent] = []
        with httpx.Client(timeout=self.timeout_seconds) as client:
            if query.strip():
                url = GNEWS_RSS_SEARCH.format(query=urllib.parse.quote_plus(query.strip()))
                resp = client.get(url, follow_redirects=True)
                resp.raise_for_status()
                events.extend(self._parse_rss_xml(resp.text, "Google News Wire", limit=limit, topic_tag=query.strip()))
            else:
                per_feed = max(2, limit // len(DEFAULT_FEEDS))
                for pub, url in DEFAULT_FEEDS:
                    try:
                        resp = client.get(url, follow_redirects=True)
                        resp.raise_for_status()
                        events.extend(self._parse_rss_xml(resp.text, pub, limit=per_feed, topic_tag="general"))
                    except Exception:
                        continue
        return self._emit(events[:limit])

    def handle_request(self, request: InvestigationRequest) -> NodeResponse:
        query_terms = " ".join(request.keywords or request.entity_scope) or request.question
        clean_query = " ".join(re.findall(r"[A-Za-z0-9]{3,}", query_terms)[:6])
        try:
            events = self.observe(query=clean_query, limit=6)
            return NodeResponse(
                request_id=request.request_id,
                node_id=self.node_id,
                status="completed",
                reason=f"Extracted {len(events)} news/wire claim(s) for '{clean_query}'.",
                events=events,
            )
        except Exception as exc:
            return NodeResponse(
                request_id=request.request_id,
                node_id=self.node_id,
                status="deferred",
                reason=f"News/wire retrieval failed: {exc}",
                events=[],
            )
