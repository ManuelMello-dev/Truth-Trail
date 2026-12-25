"""
Truth Trail Section 15 — First End-to-End Live Investigation

Executes the full recursive mesh loop (H_t -> Q_{t+1} -> E_{t+1} -> G_{t+1} -> H_{t+1})
against real public data sources with zero dummy records:
  1. Government Node (Federal Register API) publishes live regulatory developments
  2. SEC Ownership Node (SEC EDGAR API) retrieves institutional filings & disclosure lags
  3. News & Wire Node (multi-publisher RSS) extracts attributed claims & clusters lineages
  4. Peripheral Discovery Agent runs the quantitative `pvd` engine on live FRED macro/grid/energy
     series alongside structural graph-gap checks
  5. Adversarial Agent audits source independence and constructs alternative explanations
  6. Scenario Agent produces a conditional Scenario Tree with explicit invalidation conditions
  7. Z³ Adjudicator evaluates novelty, Φ, σ, independence, and contradiction load
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from pvd import FREDConnector, FREDSeriesSpec, PVDConfig, Scale
from truth_trail import (
    Entity,
    GovernmentRegulatoryNode,
    InvestigationReport,
    InvestigationRequest,
    MeshOrchestrator,
    NewsWireNode,
    RichHypothesis,
    ScaleLevel,
    SECOwnershipNode,
    TemporalGraphStore,
)


def build_live_energy_grid_series(cache_dir: Path):
    """Fetch live real FRED series for a US energy/grid regulatory cost investigation."""
    specs = [
        FREDSeriesSpec("WPU0543", "Industrial Electric Power Cost (YoY)", Scale.INDUSTRIAL, "fred:BLS_PPI_POWER", "energy_grid", transform="pct_change", transform_periods=12),
        FREDSeriesSpec("DCOILWTICO", "WTI Crude Oil Price (YoY)", Scale.GLOBAL, "fred:EIA_CRUDE", "energy", transform="pct_change", transform_periods=12),
        FREDSeriesSpec("MHHNGSP", "Henry Hub Natural Gas Spot Price (YoY)", Scale.GLOBAL, "fred:EIA_NATGAS", "energy", transform="pct_change", transform_periods=12),
        FREDSeriesSpec("IPUTIL", "Industrial Production: Electric & Gas Utilities (YoY)", Scale.INDUSTRIAL, "fred:FED_G17_UTIL", "utilities", transform="pct_change", transform_periods=12),
        # Peripheral candidates Z across scales
        FREDSeriesSpec("BAA10Y", "Moody's Baa Corporate Credit Spread", Scale.ORGANIZATIONAL, "fred:MOODYS_CREDIT", "credit", transform="diff", transform_periods=12),
        FREDSeriesSpec("PCU483111483111", "Deep Sea Freight Transportation Cost (YoY)", Scale.INDUSTRIAL, "fred:BLS_PPI_FREIGHT", "logistics", transform="pct_change", transform_periods=12),
        FREDSeriesSpec("PCU524126524126", "Property & Casualty Insurance Cost (YoY)", Scale.INDUSTRIAL, "fred:BLS_PPI_INSURANCE", "insurance", transform="pct_change", transform_periods=12),
        FREDSeriesSpec("CUSR0000SEHG", "Water & Sewer Utility Cost Index (YoY)", Scale.LOCAL, "fred:BLS_CPI_WATER", "water", transform="pct_change", transform_periods=12),
        FREDSeriesSpec("AWHMAN", "Manufacturing Weekly Hours (YoY diff)", Scale.LOCAL, "fred:BLS_HOURS", "operations", transform="diff", transform_periods=12),
        FREDSeriesSpec("FEDFUNDS", "Federal Funds Effective Rate (YoY diff)", Scale.GLOBAL, "fred:FED_H15", "monetary", transform="diff", transform_periods=12),
        FREDSeriesSpec("ISRATIO", "Business Inventory-to-Sales Ratio (YoY diff)", Scale.ORGANIZATIONAL, "fred:CENSUS_MTIS", "inventory", transform="diff", transform_periods=12),
    ]
    return FREDConnector(specs=specs, cache_dir=cache_dir, start_date="2000-01-01").fetch_all()


def run_live_investigation(
    db_path: str | Path = ":memory:",
    output_json: Optional[Path] = None,
) -> InvestigationReport:
    store = TemporalGraphStore(db_path=db_path)

    # Register canonical multiscale anchor entities (S0..S3)
    store.upsert_entity(Entity(entity_id="sector:energy-utilities", canonical_name="US Electric & Energy Utilities Sector", entity_type="sector", scale_level=ScaleLevel.S2_SECTOR, geography=["US"]))
    store.upsert_entity(Entity(entity_id="company:nee", canonical_name="NextEra Energy, Inc.", entity_type="company", scale_level=ScaleLevel.S0_ENTITY, parent_entity_id="sector:energy-utilities", external_ids={"ticker": "NEE"}, metadata={"sector": "energy-utilities"}, geography=["US"]))
    store.upsert_entity(Entity(entity_id="inst:vanguard", canonical_name="The Vanguard Group, Inc.", entity_type="institution", scale_level=ScaleLevel.S1_INSTITUTIONAL, external_ids={"cik": "0000102909"}, metadata={"institutional_group": "asset-managers"}, geography=["US"]))

    gov_node = GovernmentRegulatoryNode()
    sec_node = SECOwnershipNode()
    news_node = NewsWireNode()

    mesh = MeshOrchestrator(
        store=store,
        nodes={
            gov_node.node_id: gov_node,
            sec_node.node_id: sec_node,
            news_node.node_id: news_node,
        },
        pvd_config=PVDConfig(
            min_score=0.38,
            max_candidates_per_scale=8,
            max_accepted_variables=6,
            max_trigger_depth=2,
            temporal_lags=[3, 6],
            bootstrap_samples=60,
        ),
    )

    hypothesis = RichHypothesis(
        hypothesis_id="hyp-energy-reg-001",
        statement=(
            "Federal energy and electric grid regulatory changes, combined with oil, gas, and "
            "utility production dynamics, drive elevated US industrial electric power costs and "
            "expose major utility issuers and institutional holders."
        ),
        entity_scope=["NEE", "VANGUARD"],
    )

    # Bidirectional investigation requests sent to all 3 live nodes
    requests = [
        InvestigationRequest(
            request_id="req-gov-001",
            origin="orchestrator",
            target=gov_node.node_id,
            question="Retrieve recent proposed and enacted federal rules on electric grid and energy regulation.",
            keywords=["electric", "energy", "grid"],
            requested_outputs=["proposed_regulations", "effective_dates", "agencies"],
            priority=0.90,
            hypothesis_id=hypothesis.hypothesis_id,
        ),
        InvestigationRequest(
            request_id="req-sec-001",
            origin="orchestrator",
            target=sec_node.node_id,
            question="Retrieve recent SEC institutional ownership and issuer filings for NextEra Energy (NEE) and Vanguard.",
            entity_scope=["NEE", "VANGUARD"],
            requested_outputs=["13F-HR", "10-K", "8-K", "disclosure_lags"],
            priority=0.85,
            hypothesis_id=hypothesis.hypothesis_id,
        ),
        InvestigationRequest(
            request_id="req-news-001",
            origin="orchestrator",
            target=news_node.node_id,
            question="Retrieve multi-publisher reporting on US electric grid regulation and energy costs.",
            keywords=["US", "electric", "grid", "regulation"],
            requested_outputs=["claims", "source_lineages", "counterevidence"],
            priority=0.80,
            hypothesis_id=hypothesis.hypothesis_id,
        ),
    ]

    cache_dir = Path("/home/ubuntu/truth-trail/data/fred_cache")
    series_list = build_live_energy_grid_series(cache_dir=cache_dir)

    report = mesh.run_investigation(
        hypothesis=hypothesis,
        initial_requests=requests,
        series_list=series_list,
        pvd_target_id="WPU0543",
        pvd_predictor_ids=["DCOILWTICO", "MHHNGSP", "IPUTIL"],
        resample_freq="MS",
        auto_dispatch_followup=False,
    )

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report


def format_investigation(report: InvestigationReport) -> str:
    h = report.hypothesis
    z3 = report.adjudication
    indep = h.source_independence
    lines = [
        f"=== Truth Trail Live Investigation: {report.investigation_id} ===",
        f"Hypothesis ({h.hypothesis_id} v{h.version}): {h.status.upper()} | conf={h.confidence:.3f}, uncert={h.uncertainty:.3f}",
        f"Events Ingested   : {report.events_ingested} across {indep.unique_nodes} node(s), {indep.unique_publishers} publisher(s), {indep.unique_lineages} unique lineage(s) (ratio={indep.independence_ratio:.2f})",
        f"Z³ Adjudication   : {z3.action.value} | novelty={z3.novelty:.3f}, Φ={z3.phi:.3f}, σ={z3.sigma:.3f}, indep={z3.source_independence:.3f}, contra={z3.contradiction_load:.3f}",
        f"Z³ Rationale      : {z3.rationale}",
    ]
    if z3.coherence_warning:
        lines.append(f"Z³ Warning        : {z3.coherence_warning}")

    lines.append("")
    lines.append("--- Node Responses ---")
    for nr in report.node_responses:
        lines.append(f"  [{nr.node_id:18s}] {nr.status:10s} | events={len(nr.events)} | {nr.reason}")

    lines.append("")
    lines.append(f"--- Peripheral Variables Discovered ({len(h.missing_variables)}) ---")
    for p in h.missing_variables:
        lines.append(
            f"  {p.variable_id:28s} | type={p.variable_type.value:14s} | pol={p.polarity:12s} "
            f"| S(z)={p.score_S_z:.3f} | ΔP={p.delta_p if p.delta_p is not None else 'n/a'}"
        )

    lines.append("")
    lines.append(f"--- Alternative Explanations ({len(h.alternative_explanations)}) ---")
    for alt in h.alternative_explanations:
        lines.append(f"  (p={alt.plausibility:.2f}) {alt.statement}")

    if h.scenario_tree:
        lines.append("")
        lines.append(f"--- Conditional Scenario Tree ({len(h.scenario_tree.branches)} branches) ---")
        for br in h.scenario_tree.branches:
            lines.append(
                f"  [{br.branch_id}] ({br.likelihood_range[0]:.0%}-{br.likelihood_range[1]:.0%}, {br.time_horizon}) "
                f"{br.label} | Invalidated if: {br.invalidation_condition}"
            )

    if report.multiscale:
        ms = report.multiscale
        lines.append("")
        lines.append(
            f"--- Multiscale S0..S4 Consistency: overall={ms.overall_consistency:.3f}, anomalies={ms.anomalies_detected} ---"
        )
        for s_name, proj in ms.projections.items():
            lines.append(f"  {s_name}: nodes={proj.node_count}, edges={proj.edge_count}, density={proj.density:.3f}")

    return "\n".join(lines)


if __name__ == "__main__":
    out = Path("/home/ubuntu/truth-trail/data/live_investigation_report.json")
    rep = run_live_investigation(db_path="/home/ubuntu/truth-trail/data/truth_trail.db", output_json=out)
    print(format_investigation(rep))
    print(f"\nFull JSON written to: {out}")
