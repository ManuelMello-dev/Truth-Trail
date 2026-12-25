"""Tests for Truth Trail Protocol Layer, Temporal Graph Store, and S0..S4 Multiscale Engine."""

from __future__ import annotations

from datetime import datetime, timezone

from truth_trail.graph import (
    Entity,
    ScaleLevel,
    TemporalGraphStore,
    evaluate_multiscale_consistency,
)
from truth_trail.protocol import (
    Claim,
    EpistemicClass,
    EvidenceClass,
    EvidenceEvent,
    MultidimensionalTime,
    NodeSigner,
    RelationshipAssertion,
    SourceProvenance,
    compute_lineage_id,
)


def _make_event(
    event_id: str,
    node_id: str,
    epistemic: EpistemicClass,
    publisher: str,
    headline: str,
    event_time: datetime,
    published_at: datetime,
    subject: str = "company:acme",
    obj: str = "agency:epa",
    rel_type: str = "proposed_regulation",
    is_direct: bool = True,
    signer: NodeSigner | None = None,
) -> EvidenceEvent:
    lineage = compute_lineage_id(headline)
    ev = EvidenceEvent(
        event_id=event_id,
        node_id=node_id,
        epistemic_class=epistemic,
        evidence_class=EvidenceClass.PRIMARY if epistemic == EpistemicClass.OBSERVATION else EvidenceClass.SECONDARY,
        event_type=rel_type,
        subject=[subject],
        objects=[obj],
        claims=[Claim(claim_id=f"c-{event_id}", text=headline, attributed_to=publisher)],
        relationships=[
            RelationshipAssertion(
                source_entity_id=subject,
                target_entity_id=obj,
                relation_type=rel_type,
                is_direct=is_direct,
                confidence=0.85,
            )
        ],
        time=MultidimensionalTime(
            event_time=event_time,
            published_at=published_at,
            observed_at=published_at,
        ),
        source=SourceProvenance(
            publisher=publisher,
            url=f"https://example.org/{event_id}",
            source_id=event_id,
            lineage_id=lineage,
        ),
        confidence=0.85,
    )
    return signer.sign(ev) if signer else ev


def test_node_signer_detects_tampering():
    signer = NodeSigner(operator_id="op-test", secret_key="unit-test-secret")
    now = datetime(2026, 3, 1, tzinfo=timezone.utc)
    ev = _make_event(
        "ev-sig-1", "gov-regulatory-01", EpistemicClass.OBSERVATION,
        "Federal Register", "EPA proposes grid emissions rule", now, now, signer=signer,
    )
    assert signer.verify(ev) is True

    tampered = ev.model_copy(deep=True)
    tampered.confidence = 0.10
    assert signer.verify(tampered) is False


def test_syndicated_reprints_share_lineage_and_trigger_audit_warning():
    store = TemporalGraphStore(":memory:")
    now = datetime(2026, 4, 1, tzinfo=timezone.utc)
    headline = "Federal agency proposes grid compliance standard for industrial utilities"
    events = [
        _make_event("ev-s1", "news-wire-01", EpistemicClass.CLAIM, "Wire Outlet A", headline, now, now, rel_type="co_mentioned", is_direct=False),
        _make_event("ev-s2", "news-wire-01", EpistemicClass.CLAIM, "Wire Outlet B", headline + "!", now, now, rel_type="co_mentioned", is_direct=False),
        _make_event("ev-s3", "news-wire-01", EpistemicClass.CLAIM, "Wire Outlet C", headline.upper(), now, now, rel_type="co_mentioned", is_direct=False),
    ]
    for e in events:
        store.ingest_event(e)

    audit = store.audit_source_independence(events)
    assert audit.total_citations == 3
    assert audit.unique_lineages == 1
    assert audit.independence_ratio < 0.5
    assert audit.syndication_warning is not None


def test_point_in_time_availability_mask_prevents_leakage():
    """A 13F filing for period-end Mar 31 published May 15 MUST NOT appear as_of Apr 15."""
    store = TemporalGraphStore(":memory:")
    period_end = datetime(2026, 3, 31, tzinfo=timezone.utc)
    published = datetime(2026, 5, 15, tzinfo=timezone.utc)
    ev = _make_event(
        "ev-13f-lag",
        "sec-ownership-01",
        EpistemicClass.OBSERVATION,
        "SEC EDGAR",
        "Form 13F-HR quarterly holdings",
        event_time=period_end,
        published_at=published,
        rel_type="reported_ownership",
    )
    store.ingest_event(ev)

    before_disclosure = store.list_events(as_of_published_at=datetime(2026, 4, 15, tzinfo=timezone.utc))
    after_disclosure = store.list_events(as_of_published_at=datetime(2026, 5, 16, tzinfo=timezone.utc))
    assert len(before_disclosure) == 0
    assert len(after_disclosure) == 1
    assert len(store.query_edges(as_of_published_at=datetime(2026, 4, 15, tzinfo=timezone.utc))) == 0
    assert len(store.query_edges(as_of_published_at=datetime(2026, 5, 16, tzinfo=timezone.utc))) == 1


def test_multiscale_s0_to_s4_projection_and_consistency():
    store = TemporalGraphStore(":memory:")
    store.upsert_entity(Entity(entity_id="sector:grid", canonical_name="Electric Grid", entity_type="sector", scale_level=ScaleLevel.S2_SECTOR, geography=["US"]))
    store.upsert_entity(Entity(entity_id="company:util1", canonical_name="Utility One", entity_type="company", scale_level=ScaleLevel.S0_ENTITY, parent_entity_id="sector:grid", metadata={"sector": "grid"}, geography=["US"]))
    store.upsert_entity(Entity(entity_id="agency:ferc", canonical_name="FERC", entity_type="agency", scale_level=ScaleLevel.S3_NATIONAL, geography=["US"]))

    now = datetime(2026, 4, 10, tzinfo=timezone.utc)
    store.ingest_event(
        _make_event("ev-ms-1", "gov-regulatory-01", EpistemicClass.OBSERVATION, "Federal Register", "FERC rule on Utility One", now, now, subject="agency:ferc", obj="company:util1")
    )

    ms_report = evaluate_multiscale_consistency(store)
    assert set(ms_report.projections.keys()) == {"S0", "S1", "S2", "S3", "S4"}
    assert ms_report.projections["S0"].edge_count == 1
    assert 0.0 <= ms_report.overall_consistency <= 1.0
    for proj in ms_report.projections.values():
        assert 0.0 <= proj.density <= 1.0
