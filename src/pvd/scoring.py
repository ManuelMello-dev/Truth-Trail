"""
Candidate Variable Evaluation S(z) = f(R_z, T_z, I_z, C_z, D_z) and Polarity Classification.

Components:
  R_z : relationship strength (partial correlation, nonlinear NCMI, interaction/interruption)
  T_z : temporal relevance (recency freshness + causal lag precedence; penalizes reverse causality)
  I_z : potential impact (|ΔP(Y)|, out-of-sample ΔBrier/ΔLogLoss, confounder/interrupter magnitude)
  C_z : evidence confidence (statistical significance, bootstrap stability, sample size, source reliability)
  D_z : independence from existing evidence (orthogonal 1 - R²(z ~ X) + provenance diversity)
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Set, Tuple

import numpy as np

from .schemas import (
    CausalDiagnostics,
    CausalRole,
    OutcomeShift,
    Polarity,
    PVDConfig,
    ScoreBreakdown,
    VariableSeries,
)


def _sigmoid_gate(value: float, threshold: float, sharpness: float = 14.0) -> float:
    """Smooth soft-floor gate in (0, 1]; near 1 above threshold, decays rapidly below."""
    x = sharpness * (value - threshold)
    return float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x)))))


def compute_score(
    series: VariableSeries,
    outcome_shift: OutcomeShift,
    causal: CausalDiagnostics,
    x_sources: Set[str],
    reference_time: datetime,
    sample_size: int,
    config: PVDConfig,
) -> ScoreBreakdown:
    """Evaluate S(z) = f(R_z, T_z, I_z, C_z, D_z) with full component transparency."""

    # 1. R_z: Relationship strength (linear partial + nonlinear NCMI + structural moderation/break)
    linear_nonlin = 0.65 * abs(causal.partial_corr) + 0.35 * causal.cond_mutual_info
    structural = max(
        min(abs(causal.interaction_strength), 1.0) * (1.0 if causal.interaction_p_value < 0.10 else 0.4),
        causal.interrupter_score,
    )
    R_z = float(np.clip(max(linear_nonlin, 0.85 * structural), 0.0, 1.0))

    # 2. T_z: Temporal relevance (recency + forward temporal precedence)
    latest_z_time = series.timestamps[-1]
    age_days = max(0.0, (reference_time - latest_z_time).total_seconds() / 86400.0)
    recency = float(math.exp(-math.log(2.0) * age_days / config.recency_half_life_days))

    # Boost precedence if forward Granger test is significant or series is explicitly lagged
    fwd_bonus = 0.15 if causal.granger_forward_p < 0.05 else (0.08 if causal.granger_forward_p < 0.15 else 0.0)
    precedence = float(np.clip(causal.temporal_precedence_ratio + fwd_bonus, 0.0, 1.0))
    T_z = float(np.clip(0.40 * recency + 0.60 * precedence, 0.0, 1.0))
    if causal.causal_role in (CausalRole.REVERSE_CAUSAL, CausalRole.POTENTIAL_COLLIDER):
        T_z = float(T_z * 0.15)

    # 3. I_z: Potential impact (probabilistic shift + OOS gain + structural attenuation/interruption)
    shift_mag = max(abs(outcome_shift.delta_p_high_z), abs(outcome_shift.delta_p_low_z))
    prob_impact = 0.50 * math.tanh(outcome_shift.mean_abs_delta_p / 0.10) + 0.50 * math.tanh(shift_mag / 0.18)
    oos_gain = 0.50 * float(np.clip(outcome_shift.oos_delta_brier / 0.035, 0.0, 1.0)) + 0.50 * float(
        np.clip(outcome_shift.oos_delta_logloss / 0.09, 0.0, 1.0)
    )
    # Confounders and interrupters have high real impact on the hypothesis even if additive OOS gain is modest
    structural_impact = max(
        float(np.clip(causal.x_effect_attenuation, 0.0, 1.0)),
        causal.interrupter_score,
    )
    I_z = float(np.clip(max(0.65 * prob_impact + 0.35 * oos_gain, 0.80 * structural_impact), 0.0, 1.0))

    # 4. C_z: Evidence confidence (significance, bootstrap stability, effective n, source reliability)
    best_p = min(causal.partial_p_value, causal.interaction_p_value, causal.granger_forward_p)
    stat_sig = float(np.clip(1.0 - math.sqrt(max(0.0, min(1.0, best_p))), 0.0, 1.0))
    boot_stab = float(np.clip(2.0 * outcome_shift.sign_stability - 1.0, 0.0, 1.0))
    n_adequacy = float(1.0 - math.exp(-sample_size / 40.0))
    C_z = float(
        np.clip(
            0.40 * stat_sig + 0.25 * boot_stab + 0.15 * n_adequacy + 0.20 * series.reliability,
            0.0,
            1.0,
        )
    )

    # 5. D_z: Independence from existing evidence (orthogonal residualization + provenance diversity)
    stat_indep = float(np.clip(1.0 - causal.collinearity_r2, 0.0, 1.0))
    source_indep = 1.0 if series.source not in x_sources else 0.45
    D_z = float(np.clip(0.65 * stat_indep + 0.35 * source_indep, 0.0, 1.0))

    # Normalize weights
    w_raw = {
        "R_z": config.weight_R,
        "T_z": config.weight_T,
        "I_z": config.weight_I,
        "C_z": config.weight_C,
        "D_z": config.weight_D,
    }
    w_sum = sum(w_raw.values()) or 1.0
    weights = {k: v / w_sum for k, v in w_raw.items()}

    # Weighted arithmetic + geometric blend prevents masking a weak factor
    comps = {"R_z": R_z, "T_z": T_z, "I_z": I_z, "C_z": C_z, "D_z": D_z}
    arith = sum(weights[k] * comps[k] for k in comps)
    geom = math.exp(sum(weights[k] * math.log(max(comps[k], 1e-4)) for k in comps))
    alpha = config.arithmetic_blend
    raw_score = alpha * arith + (1.0 - alpha) * geom

    # Soft-floor gates on confidence, independence, and temporal validity
    gate_c = _sigmoid_gate(C_z, config.min_confidence * 0.65, sharpness=10.0)
    gate_d = _sigmoid_gate(D_z, config.min_independence * 0.65, sharpness=10.0)
    gate_t = _sigmoid_gate(T_z, 0.22, sharpness=10.0)
    gate_r = _sigmoid_gate(R_z, 0.14, sharpness=14.0)
    gate_mult = float(np.clip(gate_c * gate_d * gate_t * gate_r, 0.02, 1.0))
    if causal.causal_role in (CausalRole.REVERSE_CAUSAL, CausalRole.POTENTIAL_COLLIDER):
        gate_mult *= 0.25

    S_z = float(np.clip(gate_mult * raw_score, 0.0, 1.0))

    return ScoreBreakdown(
        R_z=round(R_z, 4),
        T_z=round(T_z, 4),
        I_z=round(I_z, 4),
        C_z=round(C_z, 4),
        D_z=round(D_z, 4),
        gate_multiplier=round(gate_mult, 4),
        S_z=round(S_z, 4),
        weights={k: round(v, 4) for k, v in weights.items()},
    )


def classify_polarity(
    outcome_shift: OutcomeShift,
    causal: CausalDiagnostics,
    expected_effect_sign: str,
    min_abs_delta_p: float,
) -> Polarity:
    """
    Classify how candidate variable z acts on the hypothesis:
      - FALSIFYING: confounder collapsing X -> Y effect (>= 45% attenuation)
      - CONFOUNDING: confounder materially attenuating X -> Y (30%-45%)
      - INTERRUPTING: breaks the X -> Y link in extreme regimes
      - AMPLIFYING: positive moderation magnifying X -> Y
      - WEAKENING: reduces P(Y | X, z) or opposes hypothesized effect
      - STRENGTHENING: increases P(Y | X, z) in alignment with hypothesis
      - NEUTRAL: no meaningful directional or structural effect
    """
    if causal.causal_role == CausalRole.CONFOUNDER:
        if causal.x_effect_attenuation >= 0.45:
            return Polarity.FALSIFYING
        return Polarity.CONFOUNDING

    if causal.causal_role == CausalRole.INTERRUPTER:
        return Polarity.INTERRUPTING

    sign_expected = 1.0 if expected_effect_sign == "positive" else -1.0

    if causal.causal_role == CausalRole.AMPLIFIER:
        if causal.interaction_strength * sign_expected > 0:
            return Polarity.AMPLIFYING
        return Polarity.WEAKENING

    shift_dir = outcome_shift.delta_p_high_z
    max_shift = max(abs(outcome_shift.delta_p_high_z), abs(outcome_shift.delta_p_low_z), outcome_shift.mean_abs_delta_p)
    if max_shift < min_abs_delta_p * 0.6 and abs(causal.partial_corr) < 0.12:
        return Polarity.NEUTRAL

    if shift_dir * sign_expected > 0:
        return Polarity.STRENGTHENING
    return Polarity.WEAKENING


def decide_acceptance(
    score: ScoreBreakdown,
    outcome_shift: OutcomeShift,
    causal: CausalDiagnostics,
    polarity: Polarity,
    config: PVDConfig,
) -> Tuple[bool, list[str]]:
    """Apply principled acceptance/rejection rules with explicit rejection diagnostics."""
    reasons: list[str] = []

    if config.reject_reverse_causal and causal.causal_role in (
        CausalRole.REVERSE_CAUSAL,
        CausalRole.POTENTIAL_COLLIDER,
    ):
        reasons.append(f"Causal identification rejected: classified as {causal.causal_role.value}.")

    if causal.causal_role == CausalRole.NOISE:
        reasons.append("No statistically meaningful causal or structural relationship (classified as noise).")

    if causal.collinearity_r2 > config.max_collinearity_r2:
        reasons.append(
            f"Redundant with X: collinearity R²={causal.collinearity_r2:.3f} > {config.max_collinearity_r2:.2f}."
        )

    if score.C_z < config.min_confidence:
        reasons.append(f"Insufficient confidence: C_z={score.C_z:.3f} < {config.min_confidence:.2f}.")

    if score.D_z < config.min_independence:
        reasons.append(f"Insufficient independence: D_z={score.D_z:.3f} < {config.min_independence:.2f}.")

    effective_shift = max(
        outcome_shift.mean_abs_delta_p,
        abs(outcome_shift.delta_p_high_z),
        abs(outcome_shift.delta_p_low_z),
    )
    is_structural_adversarial = polarity in (
        Polarity.FALSIFYING,
        Polarity.CONFOUNDING,
        Polarity.INTERRUPTING,
        Polarity.AMPLIFYING,
    )
    if effective_shift < config.min_abs_delta_p and not is_structural_adversarial:
        reasons.append(
            f"Negligible outcome shift: |ΔP(Y)|={effective_shift:.3f} < {config.min_abs_delta_p:.3f}."
        )

    if config.require_oos_non_degradation and not is_structural_adversarial:
        if outcome_shift.oos_delta_brier < config.oos_brier_tolerance:
            reasons.append(
                f"Degrades out-of-sample calibration: ΔBrier={outcome_shift.oos_delta_brier:.4f} "
                f"< {config.oos_brier_tolerance:.4f}."
            )
    elif polarity == Polarity.AMPLIFYING:
        # Amplifiers act via X*z moderation; still reject if additive OOS degradation is severe
        # without strong interaction significance.
        if outcome_shift.oos_delta_brier < -0.02 and (
            causal.interaction_p_value > 0.01 or abs(causal.interaction_strength) < 0.25
        ):
            reasons.append(
                f"Weak amplifier degrades additive OOS calibration (ΔBrier={outcome_shift.oos_delta_brier:.4f}, "
                f"interaction_p={causal.interaction_p_value:.4f})."
            )

    if score.S_z < config.min_score:
        reasons.append(f"Composite score below threshold: S(z)={score.S_z:.3f} < {config.min_score:.2f}.")

    if polarity == Polarity.NEUTRAL and not reasons:
        reasons.append("Candidate classified as NEUTRAL with no actionable shift.")

    return len(reasons) == 0, reasons
