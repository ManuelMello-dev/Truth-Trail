"""
Multiscale Graph Intelligence (Section 6): S0..S4 Projections & Consistency Audit.

Scales:
  S0 : Entity        (companies, filings, events, public institutional actors)
  S1 : Institutional (ownership networks, corporate groups, agencies, lobbying orgs)
  S2 : Sector        (industries, supply chains, competitors, shared dependencies)
  S3 : National      (policy, markets, infrastructure, regulatory regimes)
  S4 : Global        (cross-border capital, resource flows, geopolitical dependencies)

Defines explicit projection operator G_{s+1} = R_s(G_s) and tests cross-scale
consistency:
  R_s(F_s(G_s)) ≈ F_{s+1}(R_s(G_s))

Exposes aggregation divergences instead of smoothing them away.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field

from .store import Entity, ScaleLevel, TemporalEdge, TemporalGraphStore


SCALE_ORDER: List[ScaleLevel] = [
    ScaleLevel.S0_ENTITY,
    ScaleLevel.S1_INSTITUTIONAL,
    ScaleLevel.S2_SECTOR,
    ScaleLevel.S3_NATIONAL,
    ScaleLevel.S4_GLOBAL,
]


class ProjectedEdge(BaseModel):
    source_group: str
    target_group: str
    relation_type: str
    edge_count: int
    unique_lineages: int
    mean_confidence: float
    confidence_std: float


class ScaleProjection(BaseModel):
    scale: ScaleLevel
    node_count: int
    edge_count: int
    nodes: List[str]
    edges: List[ProjectedEdge]
    density: float
    relation_entropy: float


class CrossScaleDivergence(BaseModel):
    lower_scale: ScaleLevel
    upper_scale: ScaleLevel
    relation_type: str
    lhs_aggregated_dynamic: float = Field(..., description="R_s(F_s(G_s)): aggregate of lower-scale signal")
    rhs_coarse_dynamic: float = Field(..., description="F_{s+1}(R_s(G_s)): signal computed directly on projected graph")
    divergence: float
    consistent: bool
    explanation: str


class MultiscaleConsistencyReport(BaseModel):
    projections: Dict[str, ScaleProjection]
    divergences: List[CrossScaleDivergence]
    overall_consistency: float
    anomalies_detected: int


def _resolve_group_at_scale(
    entity_id: str,
    target_scale: ScaleLevel,
    entity_map: Dict[str, Entity],
) -> str:
    """
    Coarse-graining operator R_s: maps an entity at scale s <= target_scale to its
    canonical group at target_scale using parent hierarchy, sector/geography metadata,
    or entity_type fallback.
    """
    ent = entity_map.get(entity_id)
    if ent is None:
        return f"{target_scale.value}:{entity_id}"

    # Walk parent chain up to target_scale if explicit hierarchy exists
    target_idx = SCALE_ORDER.index(target_scale)
    cur: Optional[Entity] = ent
    visited = set()
    while cur is not None and cur.entity_id not in visited:
        visited.add(cur.entity_id)
        if SCALE_ORDER.index(cur.scale_level) >= target_idx:
            return cur.entity_id
        if cur.parent_entity_id and cur.parent_entity_id in entity_map:
            cur = entity_map[cur.parent_entity_id]
        else:
            break

    # Semantic coarse-graining projections by scale
    if target_scale == ScaleLevel.S0_ENTITY:
        return ent.entity_id
    if target_scale == ScaleLevel.S1_INSTITUTIONAL:
        grp = ent.metadata.get("institutional_group") or ent.metadata.get("agency") or ent.entity_id
        return f"S1:{grp}"
    if target_scale == ScaleLevel.S2_SECTOR:
        sector = ent.metadata.get("sector") or ent.metadata.get("sic_description") or ent.entity_type
        return f"S2:{sector}"
    if target_scale == ScaleLevel.S3_NATIONAL:
        country = ent.geography[0] if ent.geography else ent.metadata.get("country", "US")
        return f"S3:{country}"
    # S4_GLOBAL
    region = ent.metadata.get("global_system") or (
        "global_policy" if ent.entity_type in ("agency", "legislation") else "global_capital_and_trade"
    )
    return f"S4:{region}"


def project_graph_to_scale(
    entities: List[Entity],
    edges: List[TemporalEdge],
    scale: ScaleLevel,
) -> ScaleProjection:
    """Compute graph projection G_s = R(G_0 -> s) preserving semantic relation types."""
    entity_map = {e.entity_id: e for e in entities}
    grouped_edges: Dict[Tuple[str, str, str], List[TemporalEdge]] = defaultdict(list)
    node_set = set()

    for e in entities:
        node_set.add(_resolve_group_at_scale(e.entity_id, scale, entity_map))

    for edge in edges:
        src_g = _resolve_group_at_scale(edge.source_entity_id, scale, entity_map)
        tgt_g = _resolve_group_at_scale(edge.target_entity_id, scale, entity_map)
        node_set.add(src_g)
        node_set.add(tgt_g)
        grouped_edges[(src_g, tgt_g, edge.relation_type)].append(edge)

    proj_edges: List[ProjectedEdge] = []
    rel_counts: Dict[str, int] = defaultdict(int)
    for (src_g, tgt_g, rel_type), grp in grouped_edges.items():
        confs = [ed.confidence for ed in grp]
        lineages = {ed.lineage_id for ed in grp}
        proj_edges.append(
            ProjectedEdge(
                source_group=src_g,
                target_group=tgt_g,
                relation_type=rel_type,
                edge_count=len(grp),
                unique_lineages=len(lineages),
                mean_confidence=round(float(np.mean(confs)), 4),
                confidence_std=round(float(np.std(confs)), 4),
            )
        )
        rel_counts[rel_type] += len(grp)

    n_nodes = len(node_set)
    n_edges = len(proj_edges)
    unique_pairs = {(e.source_group, e.target_group) for e in proj_edges}
    max_possible_pairs = max(n_nodes * n_nodes, 1)
    density = float(min(1.0, len(unique_pairs) / max_possible_pairs))

    # Shannon entropy over relation types
    total_r = sum(rel_counts.values())
    if total_r > 0 and len(rel_counts) > 1:
        probs = np.array([c / total_r for c in rel_counts.values()], dtype=np.float64)
        rel_entropy = float(-np.sum(probs * np.log2(probs)) / np.log2(len(rel_counts)))
    else:
        rel_entropy = 0.0

    return ScaleProjection(
        scale=scale,
        node_count=n_nodes,
        edge_count=n_edges,
        nodes=sorted(node_set),
        edges=proj_edges,
        density=round(density, 4),
        relation_entropy=round(rel_entropy, 4),
    )


def evaluate_multiscale_consistency(
    store: TemporalGraphStore,
    divergence_threshold: float = 0.15,
) -> MultiscaleConsistencyReport:
    """
    Build all five projections S0..S4 and evaluate cross-scale commutation:
      R_s(F_s(G_s)) ≈ F_{s+1}(R_s(G_s))

    Here F_s measures lineage-weighted relationship intensity per relation_type at scale s.
    Divergence > threshold signals aggregation effects, concentration/cancellation across
    entities, or hidden institutional dependencies that only appear at one scale.
    """
    entities = store.list_entities()
    edges = store.query_edges()

    projections: Dict[ScaleLevel, ScaleProjection] = {
        scale: project_graph_to_scale(entities, edges, scale) for scale in SCALE_ORDER
    }

    divergences: List[CrossScaleDivergence] = []
    for idx in range(len(SCALE_ORDER) - 1):
        s_lo = SCALE_ORDER[idx]
        s_hi = SCALE_ORDER[idx + 1]
        p_lo = projections[s_lo]
        p_hi = projections[s_hi]

        rel_types = sorted({e.relation_type for e in p_lo.edges} | {e.relation_type for e in p_hi.edges})
        for rtype in rel_types:
            lo_edges = [e for e in p_lo.edges if e.relation_type == rtype]
            hi_edges = [e for e in p_hi.edges if e.relation_type == rtype]
            if not lo_edges or not hi_edges:
                continue

            # LHS: R_s(F_s(G_s)) — edge-count-weighted mean effective confidence at lower scale
            lo_weights = np.array([e.unique_lineages for e in lo_edges], dtype=np.float64)
            lo_vals = np.array(
                [e.mean_confidence * (1.0 - min(0.5, e.confidence_std)) for e in lo_edges],
                dtype=np.float64,
            )
            lhs = float(np.average(lo_vals, weights=np.maximum(lo_weights, 1.0)))

            # RHS: F_{s+1}(R_s(G_s)) — concentration-adjusted signal computed on coarse graph
            hi_vals = np.array(
                [
                    e.mean_confidence
                    * (1.0 - min(0.5, e.confidence_std))
                    * min(1.0, e.unique_lineages / max(e.edge_count, 1) + 0.25)
                    for e in hi_edges
                ],
                dtype=np.float64,
            )
            rhs = float(np.mean(hi_vals))

            diff = abs(lhs - rhs)
            consistent = diff <= divergence_threshold
            if consistent:
                expl = f"Relation '{rtype}' scales coherently from {s_lo.value} to {s_hi.value} (|Δ|={diff:.3f})."
            else:
                expl = (
                    f"Cross-scale divergence on '{rtype}' between {s_lo.value} and {s_hi.value} (|Δ|={diff:.3f}): "
                    f"aggregation alters lineage concentration or hides heterogeneous entity-level variance."
                )
            divergences.append(
                CrossScaleDivergence(
                    lower_scale=s_lo,
                    upper_scale=s_hi,
                    relation_type=rtype,
                    lhs_aggregated_dynamic=round(lhs, 4),
                    rhs_coarse_dynamic=round(rhs, 4),
                    divergence=round(diff, 4),
                    consistent=consistent,
                    explanation=expl,
                )
            )

    if divergences:
        overall = float(np.mean([1.0 - min(1.0, d.divergence) for d in divergences]))
        anomalies = sum(1 for d in divergences if not d.consistent)
    else:
        overall = 1.0
        anomalies = 0

    return MultiscaleConsistencyReport(
        projections={k.value: v for k, v in projections.items()},
        divergences=divergences,
        overall_consistency=round(overall, 4),
        anomalies_detected=anomalies,
    )
