"""
Multiscale Variable-Discovery Agents and Cross-Scale Trigger Mesh.

Operates a dedicated discovery agent at every analytical scale:
  - LOCAL          : What immediate dependencies are missing?
  - ORGANIZATIONAL : What external relationships affect this institution?
  - INDUSTRIAL     : What upstream or downstream constraints exist?
  - GLOBAL         : What geopolitical, environmental, or economic conditions matter?
  - TEMPORAL       : What delayed effects have not yet appeared?

Discoveries at one scale emit typed CrossScaleTrigger events to target scales,
forming a bounded, cycle-safe investigative DAG.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from .bias_guard import PreScreenMetrics, prescreen_candidate, select_balanced_candidates
from .schemas import (
    CandidateProposal,
    CrossScaleTrigger,
    Polarity,
    PVDConfig,
    Scale,
    ValidationResult,
    VariableSeries,
)


SCALE_DIAGNOSTIC_QUESTIONS: Dict[Scale, str] = {
    Scale.LOCAL: "What immediate dependencies are missing?",
    Scale.ORGANIZATIONAL: "What external relationships affect this institution?",
    Scale.INDUSTRIAL: "What upstream or downstream constraints exist?",
    Scale.GLOBAL: "What geopolitical, environmental or economic conditions matter?",
    Scale.TEMPORAL: "What delayed effects have not yet appeared?",
}

# Directed cross-scale propagation routes: when source_scale finds a significant
# peripheral variable, which other scales should launch follow-up investigations?
CROSS_SCALE_ROUTES: Dict[Scale, List[Tuple[Scale, str]]] = {
    Scale.LOCAL: [
        (Scale.INDUSTRIAL, "Local dependency bottleneck may reflect upstream/downstream industrial constraint."),
        (Scale.ORGANIZATIONAL, "Local disruption may expose institutional or counterparty vulnerabilities."),
    ],
    Scale.ORGANIZATIONAL: [
        (Scale.LOCAL, "Institutional pressure may manifest as immediate local operational constraints."),
        (Scale.GLOBAL, "Organizational stress may stem from broader macro, credit, or regulatory conditions."),
    ],
    Scale.INDUSTRIAL: [
        (Scale.LOCAL, "Industrial constraint may directly cap local operational capacity."),
        (Scale.ORGANIZATIONAL, "Supply-chain or utility constraint may alter institutional financing/insurance exposure."),
        (Scale.TEMPORAL, "Industrial shock often propagates with delayed lag effects into downstream outcomes."),
    ],
    Scale.GLOBAL: [
        (Scale.INDUSTRIAL, "Global macro/geopolitical/environmental shift may transmit through industrial bottlenecks."),
        (Scale.ORGANIZATIONAL, "Global regime change may alter institutional risk and external relationships."),
        (Scale.TEMPORAL, "Global shocks frequently exhibit multi-period delayed pass-through."),
    ],
    Scale.TEMPORAL: [
        (Scale.INDUSTRIAL, "Detected delayed effect warrants inspection of upstream industrial precursors."),
        (Scale.LOCAL, "Delayed dynamic may already be visible in immediate local leading indicators."),
    ],
}


def synthesize_temporal_series(
    base_series: Dict[str, VariableSeries],
    aligned_df: pd.DataFrame,
    seed_variable_ids: List[str],
    lags: List[int],
    existing_ids: Set[str],
) -> Tuple[Dict[str, VariableSeries], pd.DataFrame]:
    """
    Generate TEMPORAL-scale delayed-effect candidates:
      - Lagged variables z_{t-τ} for τ in lags (detects delayed transmission)
      - Cumulative rolling stress (3-period rolling sum of standardized changes)
    Only operates on genuine observed series; never fabricates data.
    """
    new_series: Dict[str, VariableSeries] = {}
    new_cols: Dict[str, pd.Series] = {}
    n = len(aligned_df)

    for vid in seed_variable_ids:
        if vid not in base_series or vid not in aligned_df.columns:
            continue
        parent = base_series[vid]
        col = aligned_df[vid]

        for lag in lags:
            if lag <= 0 or lag >= n // 3:
                continue
            lag_id = f"{vid}__lag{lag}"
            if lag_id in existing_ids or lag_id in new_series:
                continue
            shifted = col.shift(lag)
            if shifted.notna().sum() < max(20, n // 2):
                continue
            valid = shifted.dropna()
            new_series[lag_id] = VariableSeries(
                variable_id=lag_id,
                name=f"{parent.name} (lag {lag})",
                scale=Scale.TEMPORAL,
                source=parent.source,
                domain=parent.domain,
                unit=parent.unit,
                reliability=parent.reliability,
                timestamps=[ts.to_pydatetime() for ts in valid.index],
                values=[float(v) for v in valid.values],
                transform="lag",
                parent_variable_id=vid,
                lag_steps=lag,
                metadata={**parent.metadata, "synthesized_from": vid, "lag": lag},
            )
            new_cols[lag_id] = shifted

        # Cumulative 3-step momentum / stress build-up (delayed accumulation)
        stress_id = f"{vid}__cumstress3"
        if stress_id not in existing_ids and stress_id not in new_series and n >= 30:
            rolled = col.rolling(window=3, min_periods=3).mean().shift(1)
            if rolled.notna().sum() >= max(20, n // 2):
                valid = rolled.dropna()
                new_series[stress_id] = VariableSeries(
                    variable_id=stress_id,
                    name=f"{parent.name} (3-period lagged accumulation)",
                    scale=Scale.TEMPORAL,
                    source=parent.source,
                    domain=parent.domain,
                    unit=parent.unit,
                    reliability=parent.reliability,
                    timestamps=[ts.to_pydatetime() for ts in valid.index],
                    values=[float(v) for v in valid.values],
                    transform="rolling_stress",
                    parent_variable_id=vid,
                    lag_steps=1,
                    metadata={**parent.metadata, "synthesized_from": vid, "window": 3},
                )
                new_cols[stress_id] = rolled

    if new_cols:
        extended_df = pd.concat([aligned_df, pd.DataFrame(new_cols, index=aligned_df.index)], axis=1)
    else:
        extended_df = aligned_df
    return new_series, extended_df


@dataclass
class ScaleDiscoveryAgent:
    """Specialized variable-discovery agent operating at a single scale."""

    scale: Scale
    diagnostic_question: str

    def discover(
        self,
        pool_variable_ids: List[str],
        X: np.ndarray,
        y_continuous: np.ndarray,
        y_resid: np.ndarray,
        aligned_df: pd.DataFrame,
        expected_effect_sign: str,
        config: PVDConfig,
        already_probed: Set[str],
        triggered_by: Optional[str] = None,
        trigger_depth: int = 0,
        budget_override: Optional[int] = None,
    ) -> Tuple[List[CandidateProposal], int, int]:
        """
        Screen candidate variables belonging to `self.scale` using dual-polarity
        (supporting + adversarial) probing and return balanced CandidateProposals.
        """
        unprobed = [vid for vid in pool_variable_ids if vid not in already_probed and vid in aligned_df.columns]
        if not unprobed:
            return [], 0, 0

        screened: List[PreScreenMetrics] = []
        for vid in unprobed:
            col = aligned_df[vid].values.astype(np.float64)
            # Align non-NaN rows for pre-screen
            mask = ~np.isnan(col)
            if int(np.sum(mask)) < 20:
                continue
            metrics = prescreen_candidate(
                variable_id=vid,
                X=X[mask],
                y_continuous=y_continuous[mask],
                y_resid=y_resid[mask],
                z=col[mask],
                expected_effect_sign=expected_effect_sign,
            )
            screened.append(metrics)

        budget = budget_override if budget_override is not None else config.max_candidates_per_scale
        chosen, supp_searched, adv_searched = select_balanced_candidates(
            screened,
            max_candidates=budget,
            min_adversarial_ratio=config.min_adversarial_ratio,
        )

        proposals: List[CandidateProposal] = []
        for idx, m in enumerate(chosen):
            proposals.append(
                CandidateProposal(
                    candidate_id=f"cand_{self.scale.value}_{trigger_depth}_{idx}_{m.variable_id}",
                    variable_id=m.variable_id,
                    scale=self.scale,
                    probe_track=m.assigned_track,
                    rationale=f"[{self.scale.value.upper()}: {self.diagnostic_question}] {m.rationale}",
                    triggered_by=triggered_by,
                    trigger_depth=trigger_depth,
                )
            )
        return proposals, supp_searched, adv_searched


class MultiscaleDiscoveryMesh:
    """Coordinates all 5 scale agents and cross-scale trigger propagation."""

    def __init__(self) -> None:
        self.agents: Dict[Scale, ScaleDiscoveryAgent] = {
            scale: ScaleDiscoveryAgent(scale=scale, diagnostic_question=question)
            for scale, question in SCALE_DIAGNOSTIC_QUESTIONS.items()
        }

    def initial_discovery(
        self,
        series_by_scale: Dict[Scale, List[str]],
        X: np.ndarray,
        y_continuous: np.ndarray,
        y_resid: np.ndarray,
        aligned_df: pd.DataFrame,
        expected_effect_sign: str,
        config: PVDConfig,
        already_probed: Set[str],
    ) -> Tuple[List[CandidateProposal], int, int]:
        """Run initial peripheral discovery across all 5 scales."""
        all_proposals: List[CandidateProposal] = []
        total_supp = 0
        total_adv = 0

        for scale in Scale:
            pool = series_by_scale.get(scale, [])
            if not pool:
                continue
            proposals, s_cnt, a_cnt = self.agents[scale].discover(
                pool_variable_ids=pool,
                X=X,
                y_continuous=y_continuous,
                y_resid=y_resid,
                aligned_df=aligned_df,
                expected_effect_sign=expected_effect_sign,
                config=config,
                already_probed=already_probed,
                triggered_by=None,
                trigger_depth=0,
            )
            all_proposals.extend(proposals)
            total_supp += s_cnt
            total_adv += a_cnt

        return all_proposals, total_supp, total_adv

    def plan_cross_scale_triggers(
        self,
        new_acceptances: List[ValidationResult],
        current_depth: int,
        config: PVDConfig,
        emitted_edges: Set[Tuple[Scale, Scale, str]],
    ) -> List[CrossScaleTrigger]:
        """
        Emit typed CrossScaleTrigger events for significant discoveries at one scale
        to investigate dependent scales. Deduplicates (source_scale, target_scale, var_id).
        """
        if current_depth >= config.max_trigger_depth:
            return []

        triggers: List[CrossScaleTrigger] = []
        next_depth = current_depth + 1

        for res in new_acceptances:
            is_critical_adversarial = res.polarity in (
                Polarity.FALSIFYING,
                Polarity.INTERRUPTING,
                Polarity.CONFOUNDING,
            )
            if res.score.S_z < config.trigger_score_threshold and not is_critical_adversarial:
                continue

            for target_scale, base_reason in CROSS_SCALE_ROUTES.get(res.scale, []):
                edge_key = (res.scale, target_scale, res.variable_id)
                if edge_key in emitted_edges:
                    continue
                emitted_edges.add(edge_key)
                triggers.append(
                    CrossScaleTrigger(
                        trigger_id=f"trig_d{next_depth}_{res.scale.value}_to_{target_scale.value}_{res.variable_id}",
                        source_scale=res.scale,
                        target_scale=target_scale,
                        source_variable_id=res.variable_id,
                        source_polarity=res.polarity,
                        source_score=res.score.S_z,
                        reason=f"{base_reason} Triggered by '{res.variable_name}' ({res.polarity.value}, S={res.score.S_z:.2f}).",
                        depth=next_depth,
                    )
                )

        return triggers
