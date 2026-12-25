"""
5-Stage Analytical Workflow Orchestrator: Peripheral Variable Discovery (PVD).

Workflow:
  1. OBSERVE             - Collect, validate, align, and index sourced measurements.
  2. HYPOTHESIZE         - Fit baseline P(Y | X), measure baseline uncertainty & residuals.
  3. PERIPHERAL ANALYSIS - Run multiscale agents (Local, Organizational, Industrial,
                           Global, Temporal) with dual-polarity adversarial parity and
                           cross-scale trigger cascades.
  4. VALIDATE            - Evaluate S(z) = f(R_z, T_z, I_z, C_z, D_z), ΔP(Y) = P(Y|X,z) - P(Y|X),
                           causal identification checks, and out-of-sample calibration.
  5. UPDATE              - Revise X* = X ∪ Z_accepted, refit P(Y | X*), update uncertainty,
                           classify hypothesis status, and emit BiasAuditReport.
"""

from __future__ import annotations

import time
import uuid
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from .bias_guard import (
    ADVERSARIAL_POLARITIES,
    build_bias_audit,
    retain_balanced_accepted,
)
from .math_core import (
    RegularizedLogisticModel,
    binarize_target,
    brier_score,
    compute_outcome_shift,
    log_loss,
    predictive_entropy,
    run_causal_diagnostics,
)
from .scales import MultiscaleDiscoveryMesh, synthesize_temporal_series
from .schemas import (
    CandidateProposal,
    CausalRole,
    CrossScaleTrigger,
    CycleReport,
    Hypothesis,
    HypothesisStatus,
    Polarity,
    PVDConfig,
    Scale,
    ValidationResult,
    VariableSeries,
    WorkflowStage,
)
from .scoring import classify_polarity, compute_score, decide_acceptance


class PVDEngine:
    """
    Autonomous Peripheral Variable Discovery Engine.

    Maintains observed sourced variable series and executes complete 5-stage
    analytical cycles over any user-supplied or mesh-generated hypothesis X -> Y.
    """

    def __init__(self, config: Optional[PVDConfig] = None) -> None:
        self.config = config or PVDConfig()
        self.registry: Dict[str, VariableSeries] = {}
        self.mesh = MultiscaleDiscoveryMesh()
        self.history: List[CycleReport] = []

    # ──────────────────────────────────────────────────────────────────────────
    # Stage 1: OBSERVE
    # ──────────────────────────────────────────────────────────────────────────
    def observe(self, series_list: List[VariableSeries]) -> int:
        """Ingest one or more sourced VariableSeries into the observation registry."""
        for s in series_list:
            self.registry[s.variable_id] = s
        return len(self.registry)

    def _align_registry(
        self,
        required_ids: List[str],
        resample_freq: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Align observed time series onto a common time index.
        - If `resample_freq` is provided (e.g. 'MS', 'W', 'D'), resamples all series
          to that cadence using last/mean aggregation.
        - Core required variables (Y and X) define the common overlapping window via inner join.
        - Peripheral candidates are aligned onto that window with forward-fill capped at 1 step
          (no future leakage).
        """
        frames: Dict[str, pd.Series] = {}
        for vid, vs in self.registry.items():
            idx = pd.DatetimeIndex(vs.timestamps)
            s = pd.Series(vs.values, index=idx, dtype=np.float64, name=vid)
            s = s[~s.index.duplicated(keep="last")].sort_index()
            if resample_freq:
                s = s.resample(resample_freq).mean()
            frames[vid] = s

        missing = [vid for vid in required_ids if vid not in frames]
        if missing:
            raise ValueError(f"Required hypothesis variables missing from observation registry: {missing}")

        core_df = pd.concat([frames[vid] for vid in required_ids], axis=1, join="inner").dropna()
        if len(core_df) < 20:
            raise ValueError(
                f"Insufficient overlapping observations for hypothesis core ({len(core_df)} rows; need >= 20)."
            )

        # Align peripheral series onto core index without lookahead
        peripheral_cols: Dict[str, pd.Series] = {}
        for vid, s in frames.items():
            if vid in required_ids:
                continue
            aligned = s.reindex(core_df.index, method="ffill", limit=1)
            if aligned.notna().sum() >= max(20, int(0.5 * len(core_df))):
                peripheral_cols[vid] = aligned

        if peripheral_cols:
            return pd.concat([core_df, pd.DataFrame(peripheral_cols, index=core_df.index)], axis=1)
        return core_df

    # ──────────────────────────────────────────────────────────────────────────
    # Stage 2: HYPOTHESIZE
    # ──────────────────────────────────────────────────────────────────────────
    def _fit_baseline(
        self,
        hypothesis: Hypothesis,
        aligned_df: pd.DataFrame,
    ) -> Tuple[Hypothesis, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Fit baseline P(Y | X) and return (updated_hyp, X, y_cont, y_bin, residuals)."""
        X = aligned_df[hypothesis.predictor_ids].values.astype(np.float64)
        y_cont = aligned_df[hypothesis.target_id].values.astype(np.float64)
        y_bin, resolved_thr = binarize_target(
            y_cont,
            direction=hypothesis.event_direction,
            threshold=hypothesis.event_threshold,
            quantile=hypothesis.event_quantile,
        )

        model = RegularizedLogisticModel(l2_reg=self.config.l2_reg).fit(X, y_bin)
        probs = model.predict_proba(X)
        residuals = y_bin - probs

        hyp = hypothesis.model_copy(deep=True)
        hyp.resolved_threshold = round(resolved_thr, 6)
        hyp.baseline_probability_mean = round(float(np.mean(probs)), 4)
        hyp.baseline_probability_latest = round(float(probs[-1]), 4)
        hyp.baseline_brier = round(brier_score(y_bin, probs), 5)
        hyp.baseline_logloss = round(log_loss(y_bin, probs), 5)
        hyp.baseline_entropy = round(predictive_entropy(probs), 5)
        hyp.baseline_predictor_weights = {
            pid: round(float(w), 4) for pid, w in zip(hypothesis.predictor_ids, model.coef)
        }
        return hyp, X, y_cont, y_bin, residuals

    # ──────────────────────────────────────────────────────────────────────────
    # Stage 4 helper: VALIDATE a batch of candidate proposals
    # ──────────────────────────────────────────────────────────────────────────
    def _validate_proposals(
        self,
        proposals: List[CandidateProposal],
        active_registry: Dict[str, VariableSeries],
        aligned_df: pd.DataFrame,
        X: np.ndarray,
        y_cont: np.ndarray,
        y_bin: np.ndarray,
        x_sources: Set[str],
        reference_time: datetime,
        expected_effect_sign: str,
    ) -> List[ValidationResult]:
        results: List[ValidationResult] = []

        for prop in proposals:
            vid = prop.variable_id
            if vid not in active_registry or vid not in aligned_df.columns:
                continue
            vs = active_registry[vid]
            z_raw = aligned_df[vid].values.astype(np.float64)
            mask = ~np.isnan(z_raw)
            n_valid = int(np.sum(mask))
            if n_valid < 20:
                continue

            X_m = X[mask]
            yc_m = y_cont[mask]
            yb_m = y_bin[mask]
            z_m = z_raw[mask]

            if yb_m.mean() < 0.03 or yb_m.mean() > 0.97 or float(np.std(z_m)) < 1e-9:
                continue

            shift = compute_outcome_shift(
                X=X_m,
                y_bin=yb_m,
                z=z_m,
                l2_reg=self.config.l2_reg,
                cv_splits=self.config.cv_splits,
                bootstrap_samples=self.config.bootstrap_samples,
                random_seed=self.config.random_seed,
            )

            source_indep = vs.source not in x_sources
            causal = run_causal_diagnostics(
                X=X_m,
                y_continuous=yc_m,
                z=z_m,
                source_independent=source_indep,
                max_granger_lag=self.config.max_granger_lag,
                series_lag_steps=vs.lag_steps,
            )

            score = compute_score(
                series=vs,
                outcome_shift=shift,
                causal=causal,
                x_sources=x_sources,
                reference_time=reference_time,
                sample_size=n_valid,
                config=self.config,
            )

            polarity = classify_polarity(
                outcome_shift=shift,
                causal=causal,
                expected_effect_sign=expected_effect_sign,
                min_abs_delta_p=self.config.min_abs_delta_p,
            )

            accepted, rejection_reasons = decide_acceptance(
                score=score,
                outcome_shift=shift,
                causal=causal,
                polarity=polarity,
                config=self.config,
            )

            results.append(
                ValidationResult(
                    candidate_id=prop.candidate_id,
                    variable_id=vid,
                    variable_name=vs.name,
                    scale=vs.scale,
                    source=vs.source,
                    probe_track=prop.probe_track,
                    polarity=polarity,
                    score=score,
                    outcome_shift=shift,
                    causal=causal,
                    accepted=accepted,
                    rejection_reasons=rejection_reasons,
                    triggered_by=prop.triggered_by,
                    trigger_depth=prop.trigger_depth,
                    sample_size=n_valid,
                )
            )
        return results

    # ──────────────────────────────────────────────────────────────────────────
    # Stage 5: UPDATE
    # ──────────────────────────────────────────────────────────────────────────
    def _update_hypothesis(
        self,
        hyp: Hypothesis,
        accepted: List[ValidationResult],
        aligned_df: pd.DataFrame,
    ) -> Hypothesis:
        """
        Form X* = X ∪ Z_accepted, refit P(Y | X*), update uncertainty metrics,
        and determine post-PVD HypothesisStatus.
        """
        accepted_ids = [r.variable_id for r in accepted if r.variable_id in aligned_df.columns]
        expanded_ids = list(hyp.predictor_ids) + [vid for vid in accepted_ids if vid not in hyp.predictor_ids]
        hyp.expanded_predictor_ids = expanded_ids

        if not accepted_ids:
            hyp.updated_probability_mean = hyp.baseline_probability_mean
            hyp.updated_probability_latest = hyp.baseline_probability_latest
            hyp.updated_brier = hyp.baseline_brier
            hyp.updated_logloss = hyp.baseline_logloss
            hyp.updated_entropy = hyp.baseline_entropy
            hyp.updated_predictor_weights = dict(hyp.baseline_predictor_weights)
            hyp.status = HypothesisStatus.UNCHANGED
            hyp.revision_summary = "No peripheral candidates met validation and causal criteria; baseline model retained."
            return hyp

        cols = [hyp.target_id] + expanded_ids
        sub_df = aligned_df[cols].dropna()
        X_star = sub_df[expanded_ids].values.astype(np.float64)
        y_cont = sub_df[hyp.target_id].values.astype(np.float64)
        y_bin, _ = binarize_target(
            y_cont,
            direction=hyp.event_direction,
            threshold=hyp.resolved_threshold,
            quantile=hyp.event_quantile,
        )

        m_star = RegularizedLogisticModel(l2_reg=self.config.l2_reg).fit(X_star, y_bin)
        p_star = m_star.predict_proba(X_star)

        hyp.updated_probability_mean = round(float(np.mean(p_star)), 4)
        hyp.updated_probability_latest = round(float(p_star[-1]), 4)
        hyp.updated_brier = round(brier_score(y_bin, p_star), 5)
        hyp.updated_logloss = round(log_loss(y_bin, p_star), 5)
        hyp.updated_entropy = round(predictive_entropy(p_star), 5)
        hyp.updated_predictor_weights = {
            pid: round(float(w), 4) for pid, w in zip(expanded_ids, m_star.coef)
        }

        # Determine hypothesis status based on accepted polarities and X-weight attenuation
        has_falsifier = any(r.polarity == Polarity.FALSIFYING for r in accepted)
        adv_items = [r for r in accepted if r.polarity in ADVERSARIAL_POLARITIES]
        supp_items = [r for r in accepted if r.polarity not in ADVERSARIAL_POLARITIES]
        adv_count = len(adv_items)
        supp_count = len(supp_items)
        adv_parents = {r.variable_id.split("__")[0] for r in adv_items}
        supp_parents = {r.variable_id.split("__")[0] for r in supp_items}
        adv_score_sum = sum(r.score.S_z for r in adv_items)
        supp_score_sum = sum(r.score.S_z for r in supp_items)

        # Measure aggregate shrinkage of original X weights under X*
        base_x_norm = float(np.linalg.norm([hyp.baseline_predictor_weights.get(p, 0.0) for p in hyp.predictor_ids]))
        new_x_norm = float(np.linalg.norm([hyp.updated_predictor_weights.get(p, 0.0) for p in hyp.predictor_ids]))
        x_shrinkage = 1.0 - (new_x_norm / max(base_x_norm, 1e-6))

        if has_falsifier or x_shrinkage >= 0.55:
            hyp.status = HypothesisStatus.FALSIFIED
        elif adv_count > 0 and (
            supp_count == 0
            or (len(adv_parents) > len(supp_parents) and adv_score_sum > 1.5 * max(supp_score_sum, 1e-6))
        ):
            hyp.status = HypothesisStatus.WEAKENED
        elif adv_count > 0 and supp_count > 0:
            hyp.status = HypothesisStatus.REVISED
        else:
            hyp.status = HypothesisStatus.STRENGTHENED

        brier_delta = (hyp.baseline_brier or 0.0) - (hyp.updated_brier or 0.0)
        hyp.revision_summary = (
            f"Expanded X ({len(hyp.predictor_ids)} vars) -> X* ({len(expanded_ids)} vars): "
            f"{supp_count} strengthening/amplifying and {adv_count} weakening/confounding/interrupting/falsifying "
            f"peripheral variable(s) accepted. Brier change: {brier_delta:+.4f}. "
            f"Latest P(Y): {hyp.baseline_probability_latest:.3f} -> {hyp.updated_probability_latest:.3f}. "
            f"Status: {hyp.status.value.upper()}."
        )
        return hyp

    # ──────────────────────────────────────────────────────────────────────────
    # Full 5-Stage Cycle Execution
    # ──────────────────────────────────────────────────────────────────────────
    def run_cycle(
        self,
        hypothesis: Hypothesis,
        resample_freq: Optional[str] = None,
    ) -> CycleReport:
        """
        Execute all 5 analytical operations:
        OBSERVE -> HYPOTHESIZE -> PERIPHERAL ANALYSIS -> VALIDATE -> UPDATE.
        """
        cycle_id = f"pvd_{uuid.uuid4().hex[:10]}"
        stages: List[WorkflowStage] = []
        timings: Dict[str, float] = {}

        # ── 1. OBSERVE ────────────────────────────────────────────────────────
        t0 = time.perf_counter()
        core_ids = [hypothesis.target_id] + list(hypothesis.predictor_ids)
        aligned_df = self._align_registry(core_ids, resample_freq=resample_freq)
        reference_time: datetime = aligned_df.index[-1].to_pydatetime()
        stages.append(WorkflowStage.OBSERVE)
        timings[WorkflowStage.OBSERVE.value] = round((time.perf_counter() - t0) * 1000.0, 2)

        # ── 2. HYPOTHESIZE ────────────────────────────────────────────────────
        t0 = time.perf_counter()
        hyp, X, y_cont, y_bin, y_resid = self._fit_baseline(hypothesis, aligned_df)
        x_sources = {self.registry[pid].source for pid in hyp.predictor_ids if pid in self.registry}
        stages.append(WorkflowStage.HYPOTHESIZE)
        timings[WorkflowStage.HYPOTHESIZE.value] = round((time.perf_counter() - t0) * 1000.0, 2)

        # ── 3 & 4. PERIPHERAL ANALYSIS + VALIDATE (with cross-scale cascades) ─
        t_periph_total = 0.0
        t_val_total = 0.0

        active_registry: Dict[str, VariableSeries] = dict(self.registry)
        excluded_ids: Set[str] = set(core_ids)

        # Optionally synthesize TEMPORAL delayed-effect candidates from peripheral series
        if self.config.enable_temporal_synthesis:
            seed_ids = [vid for vid in aligned_df.columns if vid not in excluded_ids]
            # Also allow lagged versions of core predictors to catch delayed self-effects
            temp_series, aligned_df = synthesize_temporal_series(
                base_series=active_registry,
                aligned_df=aligned_df,
                seed_variable_ids=seed_ids,
                lags=self.config.temporal_lags,
                existing_ids=set(active_registry.keys()),
            )
            active_registry.update(temp_series)

        # Group peripheral pool by scale
        def build_scale_pools() -> Dict[Scale, List[str]]:
            pools: Dict[Scale, List[str]] = defaultdict(list)
            for vid, vs in active_registry.items():
                if vid in excluded_ids or vid not in aligned_df.columns:
                    continue
                pools[vs.scale].append(vid)
            return pools

        series_by_scale = build_scale_pools()
        already_probed: Set[str] = set()
        all_results: List[ValidationResult] = []
        all_triggers: List[CrossScaleTrigger] = []
        emitted_edges: Set[Tuple[Scale, Scale, str]] = set()
        total_supp_searched = 0
        total_adv_searched = 0

        # Initial multiscale sweep (depth 0)
        tp0 = time.perf_counter()
        proposals, s_cnt, a_cnt = self.mesh.initial_discovery(
            series_by_scale=series_by_scale,
            X=X,
            y_continuous=y_cont,
            y_resid=y_resid,
            aligned_df=aligned_df,
            expected_effect_sign=hyp.expected_effect_sign,
            config=self.config,
            already_probed=already_probed,
        )
        for p in proposals:
            already_probed.add(p.variable_id)
        total_supp_searched += s_cnt
        total_adv_searched += a_cnt
        t_periph_total += time.perf_counter() - tp0

        tv0 = time.perf_counter()
        depth_results = self._validate_proposals(
            proposals=proposals,
            active_registry=active_registry,
            aligned_df=aligned_df,
            X=X,
            y_cont=y_cont,
            y_bin=y_bin,
            x_sources=x_sources,
            reference_time=reference_time,
            expected_effect_sign=hyp.expected_effect_sign,
        )
        all_results.extend(depth_results)
        t_val_total += time.perf_counter() - tv0

        # Cross-scale trigger cascades (depth 1..max_trigger_depth)
        current_depth = 0
        frontier_accepted = [r for r in depth_results if r.accepted]

        while frontier_accepted and current_depth < self.config.max_trigger_depth:
            tp0 = time.perf_counter()
            triggers = self.mesh.plan_cross_scale_triggers(
                new_acceptances=frontier_accepted,
                current_depth=current_depth,
                config=self.config,
                emitted_edges=emitted_edges,
            )
            if not triggers:
                t_periph_total += time.perf_counter() - tp0
                break

            cascade_proposals: List[CandidateProposal] = []
            for trig in triggers:
                # If triggering TEMPORAL, synthesize deeper lags of the triggering variable on demand
                if trig.target_scale == Scale.TEMPORAL and self.config.enable_temporal_synthesis:
                    deep_lags = [l for l in [1, 2, 3, 6, 9, 12] if f"{trig.source_variable_id}__lag{l}" not in active_registry]
                    if deep_lags:
                        extra_temp, aligned_df = synthesize_temporal_series(
                            base_series=active_registry,
                            aligned_df=aligned_df,
                            seed_variable_ids=[trig.source_variable_id],
                            lags=deep_lags,
                            existing_ids=set(active_registry.keys()),
                        )
                        active_registry.update(extra_temp)
                        series_by_scale = build_scale_pools()

                pool = series_by_scale.get(trig.target_scale, [])
                sub_props, s_c, a_c = self.mesh.agents[trig.target_scale].discover(
                    pool_variable_ids=pool,
                    X=X,
                    y_continuous=y_cont,
                    y_resid=y_resid,
                    aligned_df=aligned_df,
                    expected_effect_sign=hyp.expected_effect_sign,
                    config=self.config,
                    already_probed=already_probed,
                    triggered_by=trig.trigger_id,
                    trigger_depth=trig.depth,
                    budget_override=max(4, self.config.max_candidates_per_scale // 2),
                )
                for p in sub_props:
                    already_probed.add(p.variable_id)
                trig.dispatched_candidates = [p.variable_id for p in sub_props]
                if sub_props:
                    cascade_proposals.extend(sub_props)
                    total_supp_searched += s_c
                    total_adv_searched += a_c
                    all_triggers.append(trig)

            t_periph_total += time.perf_counter() - tp0

            if not cascade_proposals:
                break

            tv0 = time.perf_counter()
            cascade_results = self._validate_proposals(
                proposals=cascade_proposals,
                active_registry=active_registry,
                aligned_df=aligned_df,
                X=X,
                y_cont=y_cont,
                y_bin=y_bin,
                x_sources=x_sources,
                reference_time=reference_time,
                expected_effect_sign=hyp.expected_effect_sign,
            )
            all_results.extend(cascade_results)
            t_val_total += time.perf_counter() - tv0

            frontier_accepted = [r for r in cascade_results if r.accepted]
            current_depth += 1

        stages.append(WorkflowStage.PERIPHERAL)
        timings[WorkflowStage.PERIPHERAL.value] = round(t_periph_total * 1000.0, 2)
        stages.append(WorkflowStage.VALIDATE)
        timings[WorkflowStage.VALIDATE.value] = round(t_val_total * 1000.0, 2)

        # Deduplicate & retain balanced accepted set (preventing supporting variables from crowding out adversarial ones)
        # Reject synthesized temporal lags whose parent series was flagged reverse-causal/collider
        banned_parents = {
            r.variable_id.split("__")[0]
            for r in all_results
            if r.causal.causal_role in (CausalRole.REVERSE_CAUSAL, CausalRole.POTENTIAL_COLLIDER)
        }
        for r in all_results:
            parent_key = r.variable_id.split("__")[0]
            if r.accepted and parent_key in banned_parents and r.variable_id != parent_key:
                r.accepted = False
                r.rejection_reasons.append(
                    f"Parent variable '{parent_key}' failed causal precedence (reverse_causal/collider)."
                )

        raw_accepted = [r for r in all_results if r.accepted]
        accepted = retain_balanced_accepted(
            raw_accepted,
            max_accepted=self.config.max_accepted_variables,
            min_adversarial_ratio=self.config.min_adversarial_ratio,
        )
        accepted_ids_set = {r.variable_id for r in accepted}
        rejected = sorted(
            [r for r in all_results if r.variable_id not in accepted_ids_set],
            key=lambda r: r.score.S_z,
            reverse=True,
        )

        # ── 5. UPDATE ─────────────────────────────────────────────────────────
        t0 = time.perf_counter()
        hyp = self._update_hypothesis(hyp, accepted, aligned_df)
        bias_audit = build_bias_audit(
            supporting_searched=total_supp_searched,
            adversarial_searched=total_adv_searched,
            all_results=all_results,
            config=self.config,
            final_accepted=accepted,
        )

        scale_summary: Dict[str, Dict[str, int]] = {}
        for scale in Scale:
            s_res = [r for r in all_results if r.scale == scale]
            scale_summary[scale.value] = {
                "evaluated": len(s_res),
                "accepted": sum(1 for r in s_res if r.variable_id in accepted_ids_set),
                "adversarial_evaluated": sum(1 for r in s_res if r.probe_track == "adversarial"),
                "adversarial_accepted": sum(
                    1 for r in s_res if r.variable_id in accepted_ids_set and r.polarity in ADVERSARIAL_POLARITIES
                ),
            }

        stages.append(WorkflowStage.UPDATE)
        timings[WorkflowStage.UPDATE.value] = round((time.perf_counter() - t0) * 1000.0, 2)

        report = CycleReport(
            cycle_id=cycle_id,
            stages_executed=stages,
            stage_durations_ms=timings,
            aligned_observations=len(aligned_df),
            time_range=[
                aligned_df.index[0].isoformat(),
                aligned_df.index[-1].isoformat(),
            ],
            hypothesis=hyp,
            accepted=accepted,
            rejected=rejected,
            triggers=all_triggers,
            bias_audit=bias_audit,
            scale_summary=scale_summary,
        )
        self.history.append(report)
        return report
