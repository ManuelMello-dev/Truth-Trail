"""
SEC Ownership & Institutional Filings Node (Live SEC EDGAR API).

Observes 13F-HR, SC 13G, SC 13D, 10-K, 10-Q, and 8-K filings directly from
data.sec.gov/submissions/ and sec.gov/files/company_tickers.json.

Preserves:
  - Filing availability mask: `event_time` = reportDate (period end),
    `published_at` = filingDate (when the public could actually know).
  - Specialized ownership heads (`w1` allocation, `w2` ownership/control exposure,
    `w3` availability-masked exposure delta) attached strictly as domain attributes
    on `reported_ownership` / `sec_filing` edges — never treated as universal graph weights.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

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


SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik10}.json"

# Canonical major institutional holders for default 13F/13G tracking
DEFAULT_INSTITUTIONS: Dict[str, Tuple[str, str]] = {
    "VANGUARD": ("0000102909", "The Vanguard Group, Inc."),
    "BLACKROCK": ("0001364742", "BlackRock, Inc."),
    "STATESTREET": ("0000093751", "State Street Corp"),
}


def _parse_sec_date(val: Optional[str], fallback: datetime) -> datetime:
    if not val:
        return fallback
    try:
        dt = datetime.fromisoformat(val)
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt
    except ValueError:
        return fallback


class SECOwnershipNode(ObservationNode):
    """Live SEC EDGAR specialist node with ticker/CIK resolution and availability-masked filings."""

    def __init__(
        self,
        node_id: str = "sec-ownership-01",
        operator_id: str = "op-truthtrail-sec",
        secret_key: str = "truthtrail-sec-key-v1",
        user_agent: str = "TruthTrailMesh/0.1 (research@truthtrail.org)",
        timeout_seconds: float = 15.0,
    ) -> None:
        super().__init__(node_id=node_id, domain="institutional_ownership", operator_id=operator_id, secret_key=secret_key)
        self.headers = {"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"}
        self.timeout_seconds = timeout_seconds
        self._ticker_cache: Dict[str, Tuple[str, str]] = {}

    def _load_tickers(self, client: httpx.Client) -> Dict[str, Tuple[str, str]]:
        if self._ticker_cache:
            return self._ticker_cache
        resp = client.get(SEC_TICKERS_URL, headers=self.headers, follow_redirects=True)
        resp.raise_for_status()
        raw = resp.json()
        for entry in raw.values():
            ticker = str(entry.get("ticker", "")).upper()
            cik10 = str(entry.get("cik_str", "")).zfill(10)
            title = str(entry.get("title", ticker))
            if ticker:
                self._ticker_cache[ticker] = (cik10, title)
        return self._ticker_cache

    def _resolve_target(self, client: httpx.Client, token: str) -> Optional[Tuple[str, str, str]]:
        """Resolve ticker, institution alias, or numeric CIK to (entity_id, cik10, canonical_name)."""
        clean = token.strip().upper().replace("COMPANY:", "").replace("INST:", "")
        if clean in DEFAULT_INSTITUTIONS:
            cik10, name = DEFAULT_INSTITUTIONS[clean]
            return f"inst:{clean.lower()}", cik10, name
        if clean.isdigit():
            cik10 = clean.zfill(10)
            return f"issuer:cik-{cik10}", cik10, f"CIK {cik10}"
        tickers = self._load_tickers(client)
        if clean in tickers:
            cik10, name = tickers[clean]
            return f"company:{clean.lower()}", cik10, name
        # Partial name match against SEC company list
        needle = token.strip().lower()
        if len(needle) >= 4:
            for tkr, (cik10, title) in tickers.items():
                if needle in title.lower():
                    return f"company:{tkr.lower()}", cik10, title
        return None

    def fetch_entity_filings(
        self,
        identifier: str,
        forms: Optional[List[str]] = None,
        limit: int = 5,
    ) -> List[EvidenceEvent]:
        target_forms = set(forms or ["13F-HR", "SC 13G", "SC 13G/A", "SC 13D", "SC 13D/A", "10-K", "10-Q", "8-K"])
        now = datetime.now(timezone.utc)
        events: List[EvidenceEvent] = []

        with httpx.Client(timeout=self.timeout_seconds) as client:
            resolved = self._resolve_target(client, identifier)
            if resolved is None:
                return []
            entity_id, cik10, canonical_name = resolved

            resp = client.get(SEC_SUBMISSIONS_URL.format(cik10=cik10), headers=self.headers, follow_redirects=True)
            resp.raise_for_status()
            sub = resp.json()

        sic_desc = str(sub.get("sicDescription") or "Institutional / Public Issuer")
        recent = (sub.get("filings") or {}).get("recent") or {}
        form_list = recent.get("form") or []
        filing_dates = recent.get("filingDate") or []
        report_dates = recent.get("reportDate") or []
        acc_nums = recent.get("accessionNumber") or []
        primary_docs = recent.get("primaryDocument") or []
        sizes = recent.get("size") or []

        matched_indices = [i for i, f in enumerate(form_list) if f in target_forms][:limit]
        for rank, idx in enumerate(matched_indices):
            form = str(form_list[idx])
            acc = str(acc_nums[idx])
            acc_nodash = acc.replace("-", "")
            pdoc = str(primary_docs[idx]) if idx < len(primary_docs) else ""
            f_date = _parse_sec_date(filing_dates[idx] if idx < len(filing_dates) else None, now)
            r_date = _parse_sec_date(report_dates[idx] if idx < len(report_dates) else None, f_date)
            doc_size = int(sizes[idx]) if idx < len(sizes) and sizes[idx] else 0

            # Disclosure lag in days (filing availability mask metric)
            disclosure_lag_days = max(0, int((f_date - r_date).total_seconds() // 86400))
            age_days = max(0.0, (now - f_date).total_seconds() / 86400.0)
            decay = round(math.exp(-age_days / 180.0), 4)

            is_ownership = form.startswith(("13F", "SC 13"))
            relation_type = "reported_ownership" if is_ownership else "regulatory_filing"
            filing_entity_id = f"sec-filing:{acc}"
            url = f"https://www.sec.gov/Archives/edgar/data/{int(cik10)}/{acc_nodash}/{pdoc}"

            # Specialized institutional heads (w1, w2, w3) scoped strictly to ownership edges
            edge_attrs = {
                "form": form,
                "cik": cik10,
                "sic_description": sic_desc,
                "accession_number": acc,
                "report_date": r_date.date().isoformat(),
                "filing_date": f_date.date().isoformat(),
                "disclosure_lag_days": disclosure_lag_days,
                "availability_decay": decay,
                "document_bytes": doc_size,
            }
            if is_ownership:
                edge_attrs["ownership_heads"] = {
                    "w1_allocation_available": True,
                    "w2_control_exposure_form": "active_13D" if "13D" in form else "institutional_13F_13G",
                    "w3_decay_adjusted_recency": decay,
                }

            ev = EvidenceEvent(
                event_id=f"sec-{acc}",
                node_id=self.node_id,
                epistemic_class=EpistemicClass.OBSERVATION,
                evidence_class=EvidenceClass.PRIMARY,
                event_type=f"sec_{form.lower().replace(' ', '_').replace('/', '_')}",
                subject=[entity_id],
                objects=[filing_entity_id],
                claims=[
                    Claim(
                        claim_id=f"claim-sec-{acc}",
                        text=(
                            f"{canonical_name} (CIK {cik10}) filed Form {form} on {f_date.date().isoformat()} "
                            f"(period {r_date.date().isoformat()}, disclosure lag {disclosure_lag_days}d)."
                        ),
                        attributed_to=canonical_name,
                        status="reported",
                        confidence=0.98,
                    )
                ],
                source=SourceProvenance(
                    publisher="SEC EDGAR",
                    url=url,
                    source_id=f"sec:{acc}",
                    lineage_id=f"lin_sec_{acc}",
                    directness="direct",
                    reliability=0.99,
                ),
                time=MultidimensionalTime(
                    event_time=r_date,
                    effective_time=r_date,
                    published_at=f_date,
                    observed_at=now,
                    recorded_at=now,
                ),
                geography=["US"],
                topics=[form, sic_desc],
                relationships=[
                    RelationshipAssertion(
                        source_entity_id=entity_id,
                        target_entity_id=filing_entity_id,
                        relation_type=relation_type,
                        is_direct=True,
                        effective_start=r_date,
                        confidence=0.98,
                        attributes=edge_attrs,
                    )
                ],
                confidence=0.98,
                payload={
                    "entity_name": canonical_name,
                    "cik": cik10,
                    "sic_description": sic_desc,
                    "form": form,
                    "disclosure_lag_days": disclosure_lag_days,
                },
            )
            events.append(ev)

        return self._emit(events)

    def observe(self, query: str = "VANGUARD", limit: int = 4) -> List[EvidenceEvent]:
        target = query.strip() or "VANGUARD"
        return self.fetch_entity_filings(identifier=target, limit=limit)

    def handle_request(self, request: InvestigationRequest) -> NodeResponse:
        targets = list(request.entity_scope) or list(request.keywords) or ["VANGUARD"]
        all_events: List[EvidenceEvent] = []
        errors: List[str] = []

        for tok in targets[:3]:
            try:
                all_events.extend(self.fetch_entity_filings(tok, limit=3))
            except Exception as exc:
                errors.append(f"{tok}: {exc}")

        if all_events:
            return NodeResponse(
                request_id=request.request_id,
                node_id=self.node_id,
                status="completed",
                reason=f"Retrieved {len(all_events)} SEC EDGAR filing(s) across {targets[:3]}.",
                events=all_events,
            )
        return NodeResponse(
            request_id=request.request_id,
            node_id=self.node_id,
            status="deferred" if errors else "rejected",
            reason="; ".join(errors) if errors else f"No matching SEC EDGAR entities for {targets}.",
            events=[],
        )
