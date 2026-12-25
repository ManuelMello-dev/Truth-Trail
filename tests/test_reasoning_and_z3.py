"""Tests for the 6 Reasoning Agents, PVD Bridge, Z³ Adjudicator, and FastAPI API."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from pvd import PVDConfig, Scale, VariableSeries
from truth_trail.api import create_app
from truth_trail.graph import TemporalGraphStore
from truth_trail.protocol import (
    AdjudicationAction,
    Claim,
    EpistemicClass,
    EvidenceCitation,
    EvidenceClass,
    EvidenceEvent,
    MultidimensionalTime,
    PeripheralProposal,
    PeripheralVariableType,
    RelationshipAssertion,
    RichHypothesis,
    SourceIndependenceAudit,
    SourceProvenance,
)
from truth_trail.reasoning import MeshOrchestrator, Z3Adjudicator


def _build_synthetic_pvd_series() -> list[VariableSeries]:
    rng = np.random.default_rng(7)
    n = 160
    dates = pd.date_range("2012-01-01", periods=n, freq="MS").strftime("%Y-%m-%d").tolist()
    z_conf = rng.normal(0, 1, n)
    x = 0.8 * z_conf + rng.normal(0, 0.5, n)
    z_driver = rng.normal(0, 1, n)
    z_noise = rng.normal(0, 1, n)
    y = np.zeros(n)
    for t in range(2, n):
        y[t] = 1.4 * z_conf[t - 1] - 1.1 * z_driver[t - 1] + 0.15 * x[t - 1] + rng.normal(0, 0.4)
    return [
        VariableSeries(variable_id="Y", name="Target Cost", scale=Scale.INDUSTRIAL, source="test:y", timestamps=dates, values=y.tolist()),
        VariableSeries(variable_id="X", name="Baseline Predictor", scale=Scale.GLOBAL, source="test:x", timestamps=dates, values=x.tolist()),
        VariableSeries(variable_id="Z_CONF", name="Omitted Macro Confounder", scale=Scale.GLOBAL, source="test:conf", timestamps=dates, values=z_conf.tolist()),
        VariableSeries(variable_id="Z_CONSTR", name="Omitted Constraint", scale=Scale.LOCAL, source="test:constr", timestamps=dates, values=z_driver.tolist()),
        VariableSeries(variable_id="Z_NOISE", name="Pure Noise", scale=Scale.ORGANIZATIONAL, source="test:noise", timestamps=dates, values=z_noise.tolist()),
    ]


def test_z3_coherence_trap_blocks_hold_stable():
    """High Φ with low source independence MUST NOT emit HOLD_STABLE."""
    z3 = Z3Adjudicator()
    now = datetime(2026, 4, 1, tzinfo=timezone.utc)
    hyp = RichHypothesis(
        hypothesis_id="hyp-trap",
        statement="Single-syndication echo chamber claim",
        supporting_evidence=[
            EvidenceCitation(event_id="e1", node_id="news-wire-01", publisher="A", lineage_id="same", summary="s", confidence=0.95, published_at=now),
            EvidenceCitation(event_id="e2", node_id="news-wire-01", publisher="B", lineage_id="same", summary="s", confidence=0.95, published_at=now),
            EvidenceCitation(event_id="e3", node_id="news-wire-01", publisher="C", lineage_id="same", summary="s", confidence=0.95, published_at=now),
        ],
        missing_variables=[
            PeripheralProposal(
                variable_id="z1",
                name="Sample",
                definition="d",
                why_it_matters="w",
                variable_type=PeripheralVariableType.CONSTRAINT,
                polarity="strengthening",
                score_S_z=0.55,
                confidence=0.70,
                uncertainty=0.30,
                rejection_test="test",
            )
        ],
        source_independence=SourceIndependenceAudit(
            total_citations=3,
            unique_lineages=1,
            unique_publishers=3,
            unique_nodes=1,
            independence_ratio=0.3333,
            syndication_warning="Syndication detected",
        ),
    )
    msg = z3.adjudicate(hyp, pvd_ran=True)
    assert msg.phi >= 0.75
    assert msg.coherence_warning is not None
    assert msg.action == AdjudicationAction.REQUEST_COUNTEREVIDENCE


def test_z3_requests_pvd_when_omitted_and_rejects_when_falsified():
    z3 = Z3Adjudicator()
    hyp_no_pvd = RichHypothesis(hypothesis_id="hyp-1", statement="Test")
    res1 = z3.adjudicate(hyp_no_pvd, pvd_ran=False)
    assert res1.action == AdjudicationAction.REQUEST_PERIPHERAL_ANALYSIS

    now = datetime(2026, 4, 1, tzinfo=timezone.utc)
    hyp_falsified = RichHypothesis(
        hypothesis_id="hyp-2",
        statement="Confounded hypothesis",
        contradictory_evidence=[
            EvidenceCitation(event_id="c1", node_id="gov-regulatory-01", publisher="FR", lineage_id="l1", summary="withdrawn", confidence=0.9, published_at=now),
            EvidenceCitation(event_id="c2", node_id="sec-ownership-01", publisher="SEC", lineage_id="l2", summary="declined", confidence=0.9, published_at=now),
        ],
        missing_variables=[
            PeripheralProposal(
                variable_id="conf1",
                name="Common Cause",
                definition="d",
                why_it_matters="w",
                variable_type=PeripheralVariableType.COMMON_CAUSE,
                polarity="falsifying",
                score_S_z=0.82,
                confidence=0.85,
                uncertainty=0.15,
                rejection_test="t",
            )
        ],
        source_independence=SourceIndependenceAudit(
            total_citations=2, unique_lineages=2, unique_publishers=2, unique_nodes=2, independence_ratio=1.0
        ),
    )
    res2 = z3.adjudicate(hyp_falsified, pvd_ran=True)
    assert res2.action == AdjudicationAction.REJECT_HYPOTHESIS


def test_orchestrator_integrates_pvd_and_populates_all_8_anti_echo_fields():
    store = TemporalGraphStore(":memory:")
    now = datetime(2026, 4, 1, tzinfo=timezone.utc)
    for idx, (nid, pub, txt, rel) in enumerate([
        ("gov-regulatory-01", "Federal Register", "DOE proposes industrial efficiency standard", "proposed_regulation"),
        ("sec-ownership-01", "SEC EDGAR", "Form 10-K risk disclosure on grid compliance", "regulatory_filing"),
        ("news-wire-01", "BBC Business", "Industry groups challenge rule timeline with delay request", "co_mentioned"),
    ]):
        is_news = nid == "news-wire-01"
        store.ingest_event(
            EvidenceEvent(
                event_id=f"ev-seed-{idx}",
                node_id=nid,
                epistemic_class=EpistemicClass.CLAIM if is_news else EpistemicClass.OBSERVATION,
                evidence_class=EvidenceClass.SECONDARY if is_news else EvidenceClass.PRIMARY,
                event_type=rel,
                subject=["agency:doe"],
                objects=["company:gridco"],
                claims=[Claim(claim_id=f"cl-{idx}", text=txt, attributed_to=pub)],
                relationships=[RelationshipAssertion(source_entity_id="agency:doe", target_entity_id="company:gridco", relation_type=rel, is_direct=(not is_news))],
                time=MultidimensionalTime(event_time=now, published_at=now, observed_at=now),
                source=SourceProvenance(publisher=pub, url=f"https://example.org/{idx}", source_id=f"src-{idx}", lineage_id=f"lin-{idx}"),
                confidence=0.85,
            )
        )

    mesh = MeshOrchestrator(
        store=store,
        pvd_config=PVDConfig(min_score=0.35, bootstrap_samples=40, temporal_lags=[1]),
    )
    hyp = RichHypothesis(hypothesis_id="hyp-mesh-1", statement="Baseline predictor X drives target cost Y")
    report = mesh.run_investigation(
        hypothesis=hyp,
        series_list=_build_synthetic_pvd_series(),
        pvd_target_id="Y",
        pvd_predictor_ids=["X"],
        auto_dispatch_followup=False,
    )

    h = report.hypothesis
    assert len(h.supporting_evidence) >= 1
    assert len(h.contradictory_evidence) >= 1
    assert len(h.alternative_explanations) >= 1
    assert len(h.missing_variables) >= 1
    assert len(h.assumptions) >= 1
    assert len(h.falsification_conditions) >= 1
    assert len(h.confidence_history) >= 1
    assert h.source_independence.unique_nodes == 3
    assert h.scenario_tree is not None and len(h.scenario_tree.branches) == 3
    assert report.pvd_summary.get("pvd_cycle_id") is not None


def test_fastapi_endpoints():
    app = create_app(db_path=":memory:", register_default_nodes=False)
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    now = datetime(2026, 4, 1, tzinfo=timezone.utc).isoformat()
    ev_payload = [{
        "event_id": "ev-api-1",
        "node_id": "gov-regulatory-01",
        "epistemic_class": "observation",
        "evidence_class": "primary",
        "event_type": "proposed_regulation",
        "subject": ["agency:epa"],
        "objects": ["sector:energy"],
        "claims": [{"claim_id": "cl-api-1", "text": "EPA notice on energy grid", "attributed_to": "Federal Register"}],
        "relationships": [{"source_entity_id": "agency:epa", "target_entity_id": "sector:energy", "relation_type": "proposed_regulation", "is_direct": True}],
        "time": {"event_time": now, "published_at": now, "observed_at": now},
        "source": {"publisher": "Federal Register", "url": "https://www.federalregister.gov/d/test", "source_id": "fr-test", "lineage_id": "lin-api-1"},
        "confidence": 0.9,
    }]
    r_post = client.post("/events", json=ev_payload)
    assert r_post.status_code == 200
    assert r_post.json()["ingested"] == 1

    r_ms = client.get("/graph/multiscale")
    assert r_ms.status_code == 200
    assert "S0" in r_ms.json()["projections"]
