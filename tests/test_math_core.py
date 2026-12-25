"""Unit tests for probabilistic shift ΔP(Y) and causal identification math."""

from __future__ import annotations

import numpy as np

from pvd.math_core import (
    binarize_target,
    compute_outcome_shift,
    compute_x_effect_attenuation,
    fwl_partial_correlation,
    run_causal_diagnostics,
    assess_interaction_and_interruption,
)
from pvd.schemas import CausalRole


def test_fwl_recovers_omitted_driver_and_rejects_noise():
    rng = np.random.default_rng(101)
    n = 240
    x1 = rng.normal(size=n)
    z_true = rng.normal(size=n)
    z_noise = rng.normal(size=n)
    y = 0.8 * x1 + 0.9 * z_true + 0.4 * rng.normal(size=n)

    X = x1[:, None]
    r_true, p_true = fwl_partial_correlation(X, y, z_true)
    r_noise, p_noise = fwl_partial_correlation(X, y, z_noise)

    assert r_true > 0.75
    assert p_true < 1e-10
    assert abs(r_noise) < 0.20
    assert p_noise > 0.05


def test_granger_distinguishes_forward_driver_from_reverse_causal_collider():
    rng = np.random.default_rng(202)
    n = 260
    x = rng.normal(size=n)
    z_cause = rng.normal(size=n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.35 * y[t - 1] + 0.6 * x[t] + 0.85 * z_cause[t - 1] + 0.35 * rng.normal()

    # Construct a collider / reverse-causal variable: z_effect_t depends on Y_{t-1} and X_t
    z_collider = np.zeros(n)
    for t in range(1, n):
        z_collider[t] = 0.75 * y[t - 1] + 0.55 * x[t] + 0.3 * rng.normal()

    diag_cause = run_causal_diagnostics(x[:, None], y, z_cause, source_independent=True, max_granger_lag=3)
    diag_collider = run_causal_diagnostics(x[:, None], y, z_collider, source_independent=True, max_granger_lag=3)

    assert diag_cause.granger_forward_p < 0.001
    assert diag_cause.temporal_precedence_ratio > 0.70
    assert diag_collider.causal_role in (CausalRole.POTENTIAL_COLLIDER, CausalRole.REVERSE_CAUSAL)
    assert diag_collider.temporal_precedence_ratio < 0.35


def test_confounder_attenuates_x_effect():
    rng = np.random.default_rng(303)
    n = 250
    z_conf = rng.normal(size=n)
    # X has NO direct effect on Y; both are driven by z_conf
    x = 0.85 * z_conf + 0.5 * rng.normal(size=n)
    y = 0.90 * z_conf + 0.4 * rng.normal(size=n)

    att = compute_x_effect_attenuation(x[:, None], y, z_conf)
    diag = run_causal_diagnostics(x[:, None], y, z_conf, source_independent=True)

    assert att > 0.70
    assert diag.causal_role == CausalRole.CONFOUNDER


def test_amplifier_and_interrupter_detection():
    rng = np.random.default_rng(404)
    n = 280
    x = rng.normal(size=n)

    # Amplifier: positive interaction x * z_amp
    z_amp = rng.normal(size=n)
    y_amp = 0.7 * x + 0.9 * (x * z_amp) + 0.35 * rng.normal(size=n)
    inter_s, inter_p, _ = assess_interaction_and_interruption(x[:, None], y_amp, z_amp)
    assert inter_s > 0.45
    assert inter_p < 1e-6

    # Interrupter: X -> Y holds when z_int < threshold, breaks completely when z_int is high
    z_int = rng.normal(size=n)
    q75 = np.quantile(z_int, 0.72)
    y_int = np.where(z_int < q75, 1.1 * x, 0.0) + 0.3 * rng.normal(size=n)
    _, _, interrupt_score = assess_interaction_and_interruption(x[:, None], y_int, z_int)
    assert interrupt_score > 0.65


def test_outcome_shift_and_oos_calibration_gain():
    rng = np.random.default_rng(505)
    n = 240
    x = rng.normal(size=n)
    z_pos = rng.normal(size=n)
    z_neg = rng.normal(size=n)
    y_latent = 0.7 * x + 1.2 * z_pos - 1.1 * z_neg + 0.5 * rng.normal(size=n)
    y_bin, _ = binarize_target(y_latent, direction="above", quantile=0.65)

    shift_pos = compute_outcome_shift(x[:, None], y_bin, z_pos, bootstrap_samples=40)
    shift_neg = compute_outcome_shift(x[:, None], y_bin, z_neg, bootstrap_samples=40)

    assert shift_pos.delta_p_high_z > 0.15
    assert shift_pos.sign_stability > 0.90
    assert shift_pos.oos_delta_brier > 0.02

    assert shift_neg.delta_p_high_z < -0.15
    assert shift_neg.sign_stability > 0.90
    assert shift_neg.oos_delta_brier > 0.01
