"""Live integration tests against real public Federal Register, SEC EDGAR, News RSS, and FRED APIs."""

from __future__ import annotations

import pytest

from truth_trail import (
    EpistemicClass,
    GovernmentRegulatoryNode,
    InvestigationRequest,
    NewsWireNode,
    SECOwnershipNode,
)


@pytest.mark.live
def test_live_three_observation_nodes_signed_events():
    gov = GovernmentRegulatoryNode()
    sec = SECOwnershipNode()
    news = NewsWireNode()

    gov_resp = gov.handle_request(
        InvestigationRequest(
            request_id="live-gov",
            origin="pytest",
            target=gov.node_id,
            question="Recent energy rules",
            keywords=["energy"],
        )
    )
    assert gov_resp.status == "completed"
    assert len(gov_resp.events) >= 1
    assert all(e.epistemic_class == EpistemicClass.OBSERVATION for e in gov_resp.events)
    assert all(gov.signer.verify(e) for e in gov_resp.events)

    sec_resp = sec.handle_request(
        InvestigationRequest(
            request_id="live-sec",
            origin="pytest",
            target=sec.node_id,
            question="Recent NextEra filings",
            entity_scope=["NEE"],
        )
    )
    assert sec_resp.status == "completed"
    assert len(sec_resp.events) >= 1
    assert all(e.epistemic_class == EpistemicClass.OBSERVATION for e in sec_resp.events)
    assert all(sec.signer.verify(e) for e in sec_resp.events)

    news_resp = news.handle_request(
        InvestigationRequest(
            request_id="live-news",
            origin="pytest",
            target=news.node_id,
            question="US electric grid news",
            keywords=["US", "electric", "grid"],
        )
    )
    assert news_resp.status == "completed"
    assert len(news_resp.events) >= 1
    assert all(e.epistemic_class == EpistemicClass.CLAIM for e in news_resp.events)
    assert all(news.signer.verify(e) for e in news_resp.events)
