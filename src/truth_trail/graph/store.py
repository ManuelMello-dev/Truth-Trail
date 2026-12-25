"""
Shared Temporal Graph & Evidence Store (SQLite zero-config / PostgreSQL schema-aligned).

Provides:
  - Canonical Entity Registry with alias and external-ID resolution (CIK, ticker, agency slug)
  - Append-only versioned EvidenceEvent persistence with strict epistemic separation
  - Typed semantic TemporalEdges (never collapsing distinct relation types into generic weights)
  - Point-in-time public-availability queries (as_of_published_at) preventing lookahead bias
  - Source-lineage independence auditing (reprints of one wire story count as one lineage)
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from pydantic import BaseModel, Field

from ..protocol.events import EpistemicClass, EvidenceEvent
from ..protocol.hypothesis import RichHypothesis, SourceIndependenceAudit
from ..protocol.messages import AdjudicationMessage, InvestigationRequest


class ScaleLevel(str, Enum):
    """Truth Trail Section 6 five graph resolution scales."""

    S0_ENTITY = "S0"          # Individual companies, filings, events, public officials
    S1_INSTITUTIONAL = "S1"   # Ownership networks, corporate groups, agencies, lobbying orgs
    S2_SECTOR = "S2"          # Industries, supply chains, competitors, shared dependencies
    S3_NATIONAL = "S3"        # Policy, markets, infrastructure, national regulatory systems
    S4_GLOBAL = "S4"          # Cross-border capital, resource flows, geopolitical dependencies


class Entity(BaseModel):
    entity_id: str
    canonical_name: str
    entity_type: str
    scale_level: ScaleLevel = ScaleLevel.S0_ENTITY
    parent_entity_id: Optional[str] = None
    external_ids: Dict[str, str] = Field(default_factory=dict)
    aliases: List[str] = Field(default_factory=list)
    geography: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class TemporalEdge(BaseModel):
    edge_id: str
    revision: int = 1
    source_entity_id: str
    target_entity_id: str
    relation_type: str
    is_direct: bool = True
    epistemic_class: EpistemicClass = EpistemicClass.OBSERVATION
    event_id: str
    source_publisher: str
    lineage_id: str
    effective_start: Optional[datetime] = None
    effective_end: Optional[datetime] = None
    published_at: datetime
    observed_at: datetime
    confidence: float = Field(default=0.80, ge=0.0, le=1.0)
    attributes: Dict[str, Any] = Field(default_factory=dict)


def _iso(dt: Optional[datetime]) -> Optional[str]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.isoformat()


def _parse_dt(val: Optional[str]) -> Optional[datetime]:
    if not val:
        return None
    dt = datetime.fromisoformat(val)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


class TemporalGraphStore:
    """
    Append-only versioned SQLite store mirroring sql/schema.sql (PostgreSQL-portable).
    Pass ':memory:' for in-memory testing or a file Path for persistent storage.
    """

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS entities (
                entity_id        TEXT PRIMARY KEY,
                canonical_name   TEXT NOT NULL,
                entity_type      TEXT NOT NULL,
                scale_level      TEXT NOT NULL DEFAULT 'S0',
                parent_entity_id TEXT,
                external_ids     TEXT NOT NULL DEFAULT '{}',
                aliases          TEXT NOT NULL DEFAULT '[]',
                geography        TEXT NOT NULL DEFAULT '[]',
                metadata         TEXT NOT NULL DEFAULT '{}',
                updated_at       TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS source_lineages (
                lineage_id       TEXT PRIMARY KEY,
                origin_publisher TEXT NOT NULL,
                origin_url       TEXT,
                first_seen_at    TEXT NOT NULL,
                reprint_count    INTEGER NOT NULL DEFAULT 1
            );

            CREATE TABLE IF NOT EXISTS evidence_events (
                event_id         TEXT NOT NULL,
                revision         INTEGER NOT NULL DEFAULT 1,
                node_id          TEXT NOT NULL,
                epistemic_class  TEXT NOT NULL,
                evidence_class   TEXT NOT NULL,
                event_type       TEXT NOT NULL,
                lineage_id       TEXT NOT NULL,
                published_at     TEXT NOT NULL,
                event_time       TEXT NOT NULL,
                raw_json         TEXT NOT NULL,
                PRIMARY KEY (event_id, revision)
            );

            CREATE TABLE IF NOT EXISTS temporal_edges (
                edge_id          TEXT NOT NULL,
                revision         INTEGER NOT NULL DEFAULT 1,
                source_entity_id TEXT NOT NULL,
                target_entity_id TEXT NOT NULL,
                relation_type    TEXT NOT NULL,
                is_direct        INTEGER NOT NULL DEFAULT 1,
                epistemic_class  TEXT NOT NULL,
                event_id         TEXT NOT NULL,
                source_publisher TEXT NOT NULL,
                lineage_id       TEXT NOT NULL,
                effective_start  TEXT,
                effective_end    TEXT,
                published_at     TEXT NOT NULL,
                observed_at      TEXT NOT NULL,
                confidence       REAL NOT NULL,
                attributes       TEXT NOT NULL DEFAULT '{}',
                PRIMARY KEY (edge_id, revision)
            );

            CREATE TABLE IF NOT EXISTS hypotheses (
                hypothesis_id    TEXT NOT NULL,
                version          INTEGER NOT NULL,
                status           TEXT NOT NULL,
                raw_json         TEXT NOT NULL,
                created_at       TEXT NOT NULL,
                PRIMARY KEY (hypothesis_id, version)
            );

            CREATE TABLE IF NOT EXISTS investigation_requests (
                request_id       TEXT PRIMARY KEY,
                hypothesis_id    TEXT,
                target_node      TEXT NOT NULL,
                status           TEXT NOT NULL,
                raw_json         TEXT NOT NULL,
                created_at       TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS adjudications (
                adjudication_id  TEXT PRIMARY KEY,
                hypothesis_id    TEXT NOT NULL,
                action           TEXT NOT NULL,
                raw_json         TEXT NOT NULL,
                created_at       TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    # ── Entities & Resolution ─────────────────────────────────────────────────
    def upsert_entity(self, entity: Entity) -> Entity:
        existing = self.get_entity(entity.entity_id)
        if existing is not None:
            merged_aliases = sorted(set(existing.aliases + entity.aliases))
            merged_ext = {**existing.external_ids, **entity.external_ids}
            merged_geo = sorted(set(existing.geography + entity.geography))
            merged_meta = {**existing.metadata, **entity.metadata}
            entity = entity.model_copy(
                update={
                    "aliases": merged_aliases,
                    "external_ids": merged_ext,
                    "geography": merged_geo,
                    "metadata": merged_meta,
                    "parent_entity_id": entity.parent_entity_id or existing.parent_entity_id,
                }
            )
        self.conn.execute(
            """
            INSERT OR REPLACE INTO entities
            (entity_id, canonical_name, entity_type, scale_level, parent_entity_id,
             external_ids, aliases, geography, metadata, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                entity.entity_id,
                entity.canonical_name,
                entity.entity_type,
                entity.scale_level.value,
                entity.parent_entity_id,
                json.dumps(entity.external_ids),
                json.dumps(entity.aliases),
                json.dumps(entity.geography),
                json.dumps(entity.metadata),
                _iso(datetime.now(timezone.utc)),
            ),
        )
        self.conn.commit()
        return entity

    def get_entity(self, entity_id: str) -> Optional[Entity]:
        row = self.conn.execute("SELECT * FROM entities WHERE entity_id = ?", (entity_id,)).fetchone()
        if row is None:
            return None
        return Entity(
            entity_id=row["entity_id"],
            canonical_name=row["canonical_name"],
            entity_type=row["entity_type"],
            scale_level=ScaleLevel(row["scale_level"]),
            parent_entity_id=row["parent_entity_id"],
            external_ids=json.loads(row["external_ids"]),
            aliases=json.loads(row["aliases"]),
            geography=json.loads(row["geography"]),
            metadata=json.loads(row["metadata"]),
        )

    def list_entities(self, entity_type: Optional[str] = None, scale_level: Optional[ScaleLevel] = None) -> List[Entity]:
        q = "SELECT * FROM entities WHERE 1=1"
        params: List[Any] = []
        if entity_type:
            q += " AND entity_type = ?"
            params.append(entity_type)
        if scale_level:
            q += " AND scale_level = ?"
            params.append(scale_level.value)
        rows = self.conn.execute(q, params).fetchall()
        return [
            Entity(
                entity_id=r["entity_id"],
                canonical_name=r["canonical_name"],
                entity_type=r["entity_type"],
                scale_level=ScaleLevel(r["scale_level"]),
                parent_entity_id=r["parent_entity_id"],
                external_ids=json.loads(r["external_ids"]),
                aliases=json.loads(r["aliases"]),
                geography=json.loads(r["geography"]),
                metadata=json.loads(r["metadata"]),
            )
            for r in rows
        ]

    def resolve_entity(self, name_or_id: str) -> Optional[Entity]:
        """Resolve an entity by exact ID, external ID (ticker/CIK), canonical name, or alias."""
        direct = self.get_entity(name_or_id)
        if direct:
            return direct
        needle = name_or_id.strip().lower()
        for ent in self.list_entities():
            if ent.canonical_name.lower() == needle:
                return ent
            if any(a.lower() == needle for a in ent.aliases):
                return ent
            if any(str(v).lower() == needle for v in ent.external_ids.values()):
                return ent
        return None

    # ── Evidence Events & Lineage ─────────────────────────────────────────────
    def ingest_event(self, event: EvidenceEvent) -> List[TemporalEdge]:
        """
        Persist an EvidenceEvent (append-only revision), track its source lineage,
        ensure referenced entities exist, and materialize its typed TemporalEdges.
        """
        # Track source lineage (increment reprint count when same lineage_id reappears)
        lin_row = self.conn.execute(
            "SELECT reprint_count FROM source_lineages WHERE lineage_id = ?",
            (event.source.lineage_id,),
        ).fetchone()
        if lin_row is None:
            self.conn.execute(
                """
                INSERT INTO source_lineages (lineage_id, origin_publisher, origin_url, first_seen_at, reprint_count)
                VALUES (?, ?, ?, ?, 1)
                """,
                (
                    event.source.lineage_id,
                    event.source.publisher,
                    event.source.url,
                    _iso(event.time.published_at),
                ),
            )
        else:
            self.conn.execute(
                "UPDATE source_lineages SET reprint_count = reprint_count + 1 WHERE lineage_id = ?",
                (event.source.lineage_id,),
            )

        self.conn.execute(
            """
            INSERT OR REPLACE INTO evidence_events
            (event_id, revision, node_id, epistemic_class, evidence_class, event_type,
             lineage_id, published_at, event_time, raw_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event.event_id,
                event.revision,
                event.node_id,
                event.epistemic_class.value,
                event.evidence_class.value,
                event.event_type,
                event.source.lineage_id,
                _iso(event.time.published_at),
                _iso(event.time.event_time),
                event.model_dump_json(),
            ),
        )

        # Ensure placeholder canonical entities exist if not yet registered
        for eid in set(event.subject + event.objects):
            if self.get_entity(eid) is None:
                self.upsert_entity(
                    Entity(
                        entity_id=eid,
                        canonical_name=eid.replace("-", " ").replace("_", " ").title(),
                        entity_type="unknown",
                        scale_level=ScaleLevel.S0_ENTITY,
                        geography=list(event.geography),
                    )
                )

        # Materialize typed temporal edges
        created_edges: List[TemporalEdge] = []
        for idx, rel in enumerate(event.relationships):
            for eid in (rel.source_entity_id, rel.target_entity_id):
                if self.get_entity(eid) is None:
                    self.upsert_entity(
                        Entity(
                            entity_id=eid,
                            canonical_name=eid.replace("-", " ").replace("_", " ").title(),
                            entity_type="unknown",
                            scale_level=ScaleLevel.S0_ENTITY,
                        )
                    )
            edge_id = f"edge_{event.event_id}_{idx}_{rel.relation_type}"
            edge = TemporalEdge(
                edge_id=edge_id,
                revision=event.revision,
                source_entity_id=rel.source_entity_id,
                target_entity_id=rel.target_entity_id,
                relation_type=rel.relation_type,
                is_direct=rel.is_direct,
                epistemic_class=event.epistemic_class,
                event_id=event.event_id,
                source_publisher=event.source.publisher,
                lineage_id=event.source.lineage_id,
                effective_start=rel.effective_start or event.time.effective_time or event.time.event_time,
                effective_end=rel.effective_end,
                published_at=event.time.published_at,
                observed_at=event.time.observed_at,
                confidence=rel.confidence,
                attributes=rel.attributes,
            )
            self.conn.execute(
                """
                INSERT OR REPLACE INTO temporal_edges
                (edge_id, revision, source_entity_id, target_entity_id, relation_type,
                 is_direct, epistemic_class, event_id, source_publisher, lineage_id,
                 effective_start, effective_end, published_at, observed_at, confidence, attributes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    edge.edge_id,
                    edge.revision,
                    edge.source_entity_id,
                    edge.target_entity_id,
                    edge.relation_type,
                    1 if edge.is_direct else 0,
                    edge.epistemic_class.value,
                    edge.event_id,
                    edge.source_publisher,
                    edge.lineage_id,
                    _iso(edge.effective_start),
                    _iso(edge.effective_end),
                    _iso(edge.published_at),
                    _iso(edge.observed_at),
                    edge.confidence,
                    json.dumps(edge.attributes),
                ),
            )
            created_edges.append(edge)

        self.conn.commit()
        return created_edges

    def list_events(
        self,
        node_id: Optional[str] = None,
        epistemic_class: Optional[EpistemicClass] = None,
        as_of_published_at: Optional[datetime] = None,
        limit: int = 200,
    ) -> List[EvidenceEvent]:
        q = "SELECT raw_json FROM evidence_events WHERE 1=1"
        params: List[Any] = []
        if node_id:
            q += " AND node_id = ?"
            params.append(node_id)
        if epistemic_class:
            q += " AND epistemic_class = ?"
            params.append(epistemic_class.value)
        if as_of_published_at is not None:
            q += " AND published_at <= ?"
            params.append(_iso(as_of_published_at))
        q += " ORDER BY published_at DESC LIMIT ?"
        params.append(limit)
        rows = self.conn.execute(q, params).fetchall()
        return [EvidenceEvent.model_validate_json(r["raw_json"]) for r in rows]

    def query_edges(
        self,
        entity_id: Optional[str] = None,
        relation_type: Optional[str] = None,
        as_of_published_at: Optional[datetime] = None,
        direct_only: bool = False,
        epistemic_classes: Optional[List[EpistemicClass]] = None,
    ) -> List[TemporalEdge]:
        """
        Point-in-time query over typed TemporalEdges.
        Passing `as_of_published_at` enforces the public-availability mask so edges
        disclosed after the cutoff are strictly invisible.
        """
        q = "SELECT * FROM temporal_edges WHERE 1=1"
        params: List[Any] = []
        if entity_id:
            q += " AND (source_entity_id = ? OR target_entity_id = ?)"
            params.extend([entity_id, entity_id])
        if relation_type:
            q += " AND relation_type = ?"
            params.append(relation_type)
        if as_of_published_at is not None:
            q += " AND published_at <= ?"
            params.append(_iso(as_of_published_at))
        if direct_only:
            q += " AND is_direct = 1"
        if epistemic_classes:
            placeholders = ",".join("?" for _ in epistemic_classes)
            q += f" AND epistemic_class IN ({placeholders})"
            params.extend([e.value for e in epistemic_classes])
        q += " ORDER BY published_at DESC"
        rows = self.conn.execute(q, params).fetchall()
        return [
            TemporalEdge(
                edge_id=r["edge_id"],
                revision=r["revision"],
                source_entity_id=r["source_entity_id"],
                target_entity_id=r["target_entity_id"],
                relation_type=r["relation_type"],
                is_direct=bool(r["is_direct"]),
                epistemic_class=EpistemicClass(r["epistemic_class"]),
                event_id=r["event_id"],
                source_publisher=r["source_publisher"],
                lineage_id=r["lineage_id"],
                effective_start=_parse_dt(r["effective_start"]),
                effective_end=_parse_dt(r["effective_end"]),
                published_at=_parse_dt(r["published_at"]),  # type: ignore[arg-type]
                observed_at=_parse_dt(r["observed_at"]),    # type: ignore[arg-type]
                confidence=float(r["confidence"]),
                attributes=json.loads(r["attributes"]),
            )
            for r in rows
        ]

    def audit_source_independence(self, events: List[EvidenceEvent]) -> SourceIndependenceAudit:
        """
        Compute true source independence across a set of EvidenceEvents.
        Explicitly detects wire syndication where multiple publishers share one lineage_id.
        """
        if not events:
            return SourceIndependenceAudit()

        lineages: Set[str] = {e.source.lineage_id for e in events}
        publishers: Set[str] = {e.source.publisher for e in events}
        nodes: Set[str] = {e.node_id for e in events}
        ratio = len(lineages) / max(len(events), 1)
        warning: Optional[str] = None
        if len(events) >= 2 and len(lineages) < len(publishers):
            warning = (
                f"Syndication overlap detected: {len(events)} items across {len(publishers)} publishers "
                f"collapse to {len(lineages)} independent source lineage(s)."
            )
        elif len(events) >= 2 and len(lineages) == 1:
            warning = f"Single source lineage ({next(iter(lineages))}); no independent corroboration yet."

        return SourceIndependenceAudit(
            total_citations=len(events),
            unique_lineages=len(lineages),
            unique_publishers=len(publishers),
            unique_nodes=len(nodes),
            independence_ratio=round(ratio, 4),
            syndication_warning=warning,
        )

    # ── Hypotheses, Requests, Adjudications ───────────────────────────────────
    def save_hypothesis(self, hypothesis: RichHypothesis) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO hypotheses (hypothesis_id, version, status, raw_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                hypothesis.hypothesis_id,
                hypothesis.version,
                hypothesis.status,
                hypothesis.model_dump_json(),
                _iso(hypothesis.updated_at),
            ),
        )
        self.conn.commit()

    def get_hypothesis(self, hypothesis_id: str, version: Optional[int] = None) -> Optional[RichHypothesis]:
        if version is not None:
            row = self.conn.execute(
                "SELECT raw_json FROM hypotheses WHERE hypothesis_id = ? AND version = ?",
                (hypothesis_id, version),
            ).fetchone()
        else:
            row = self.conn.execute(
                "SELECT raw_json FROM hypotheses WHERE hypothesis_id = ? ORDER BY version DESC LIMIT 1",
                (hypothesis_id,),
            ).fetchone()
        if row is None:
            return None
        return RichHypothesis.model_validate_json(row["raw_json"])

    def save_request(self, req: InvestigationRequest, status: str = "pending") -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO investigation_requests
            (request_id, hypothesis_id, target_node, status, raw_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                req.request_id,
                req.hypothesis_id,
                req.target,
                status,
                req.model_dump_json(),
                _iso(req.created_at),
            ),
        )
        self.conn.commit()

    def save_adjudication(self, adj: AdjudicationMessage) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO adjudications (adjudication_id, hypothesis_id, action, raw_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                adj.adjudication_id,
                adj.hypothesis_id,
                adj.action.value,
                adj.model_dump_json(),
                _iso(adj.created_at),
            ),
        )
        self.conn.commit()
