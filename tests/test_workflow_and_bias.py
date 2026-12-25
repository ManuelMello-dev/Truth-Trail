"""End-to-end tests for 5-stage PVDEngine, anti-confirmation-bias parity, cross-scale triggers, and API."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
from fastapi.testclient import TestClient

from pvd import (
    Hypothesis,
    HypothesisStatus,
    Polarity,
    PVDConfig,
    PVDEngine,
    Scale,
    VariableSeries,
    WorkflowStage,
)
from pvd.api import create_app


def _make_series(
    vid: str,
    values: np.ndarray,
    scale: Scale,
    source: str,
    name: str | None = None,
) -> VariableSeries:
    start = datetime(2020, 1, 1)
    ts = [start + timedelta(days=30 * i) for i in range(len(values))]
    return VariableSeries(
        variable_id=vid,
        name=name or vid,
        scale=scale,
        source=source,
        domain="test_domain",
        timestamps=ts,
        values=[float(v) for v in values],
    )


def test_five_stage_workflow_discovers_strengthening_and_weakening_and_rejects_noise_and_collider():
    rng = np.random.default_rng(77)
    n = 220

    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    # Omitted industrial driver (strengthens Y)
    z_grid = rng.normal(size=n)
    # Omitted global counter-driver (weakens Y)
    z_cool = rng.normal(size=n)
    # Pure noise control
    z_noise = rng.normal(size=n)

    y = np.zeros(n)
    for t in range(1, n):
        y[t] = (
            0.2 * y[t - 1]
            + 0.65 * x1[t]
            + 0.45 * x2[t]
            + 0.95 * z_grid[t]
            - 0.90 * z_cool[t]
            + 0.35 * rng.normal()
        )

    # Reverse-causal collider (caused by Y_{t-1} and X1_t): MUST be rejected
    z_collider = np.zeros(n)
    for t in range(1, n):
        z_collider[t] = 0.85 * y[t - 1] + 0.55 * x1[t] + 0.25 * rng.normal()

    engine = PVDEngine(
        config=PVDConfig(
            enable_temporal_synthesis=True,
            temporal_lags=[1, 3],
            bootstrap_samples=40,
            max_trigger_depth=2,
            min_adversarial_ratio=0.50,
        )
    )
    engine.observe(
        [
            _make_series("Y", y, Scale.INDUSTRIAL, "src:target"),
            _make_series("X1", x1, Scale.INDUSTRIAL, "src:x1"),
            _make_series("X2", x2, Scale.ORGANIZATIONAL, "src:x2"),
            _make_series("Z_GRID", z_grid, Scale.INDUSTRIAL, "src:grid", "Electrical Grid Stress"),
            _make_series("Z_COOL", z_cool, Scale.GLOBAL, "src:macro", "Monetary Cooling"),
            _make_series("Z_NOISE", z_noise, Scale.LOCAL, "src:noise", "Unrelated Noise"),
            _make_series("Z_COLLIDER", z_collider, Scale.ORGANIZATIONAL, "src:collider", "Downstream Effect"),
        ]
    )

    hyp = Hypothesis(
        hypothesis_id="H_TEST_01",
        statement="X1 and X2 drive elevated Y.",
        target_id="Y",
        predictor_ids=["X1", "X2"],
        expected_effect_sign="positive",
    )

    report = engine.run_cycle(hyp)

    # All 5 stages executed in order
    assert report.stages_executed == [
        WorkflowStage.OBSERVE,
        WorkflowStage.HYPOTHESIZE,
        WorkflowStage.PERIPHERAL,
        WorkflowStage.VALIDATE,
        WorkflowStage.UPDATE,
    ]

    accepted_ids = {r.variable_id for r in report.accepted}
    assert "Z_GRID" in accepted_ids
    assert "Z_COOL" in accepted_ids
    assert "Z_NOISE" not in accepted_ids
    assert "Z_COLLIDER" not in accepted_ids

    # Polarity verification
    by_id = {r.variable_id: r for r in report.accepted}
    assert by_id["Z_GRID"].polarity == Polarity.STRENGTHENING
    assert by_id["Z_COOL"].polarity == Polarity.WEAKENING

    # Hypothesis revised (both strengthening and weakening found) and calibration improved
    assert report.hypothesis.status == HypothesisStatus.REVISED
    assert report.hypothesis.updated_brier < report.hypothesis.baseline_brier

    # Cross-scale triggers fired
    assert len(report.triggers) > 0
    assert all(t.depth <= 2 for t in report.triggers)

    # Anti-confirmation-bias audit satisfied
    assert report.bias_audit.invariant_satisfied is True
    assert report.bias_audit.adversarial_accepted >= 1


def test_hidden_confounder_falsifies_spurious_hypothesis():
    rng = np.random.default_rng(88)
    n = 220

    z_conf = rng.normal(size=n)
    # Spurious hypothesis X -> Y where both are caused by hidden global confounder Z_CONF
    x = 0.88 * z_conf + 0.40 * rng.normal(size=n)
    y = 0.95 * z_conf + 0.35 * rng.normal(size=n)
    z_decoy = rng.normal(size=n)

    engine = PVDEngine(
        config=PVDConfig(
            enable_temporal_synthesis=False,
            bootstrap_samples=40,
            min_adversarial_ratio=0.50,
        )
    )
    engine.observe(
        [
            _make_series("Y", y, Scale.LOCAL, "src:y"),
            _make_series("X", x, Scale.LOCAL, "src:x"),
            _make_series("Z_CONF", z_conf, Scale.GLOBAL, "src:global_conf", "Hidden Common Cause"),
            _make_series("Z_DECOY", z_decoy, Scale.INDUSTRIAL, "src:decoy", "Decoy"),
        ]
    )

    hyp = Hypothesis(
        hypothesis_id="H_SPURIOUS",
        statement="X causes Y.",
        target_id="Y",
        predictor_ids=["X"],
    )
    report = engine.run_cycle(hyp)

    accepted_map = {r.variable_id: r for r in report.accepted}
    assert "Z_CONF" in accepted_map
    assert accepted_map["Z_CONF"].polarity == Polarity.FALSIFYING
    assert report.hypothesis.status == HypothesisStatus.FALSIFIED


def test_fastapi_service_endpoints():
    rng = np.random.default_rng(99)
    n = 120
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    y = 0.6 * x + 0.9 * z + 0.3 * rng.normal(size=n)

    app = create_app()
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    payload = {
        "series": [
            _make_series("Y", y, Scale.INDUSTRIAL, "src:y").model_dump(mode="json"),
            _make_series("X", x, Scale.INDUSTRIAL, "src:x").model_dump(mode="json"),
            _make_series("Z", z, Scale.GLOBAL, "src:z").model_dump(mode="json"),
        ]
    }
    r_obs = client.post("/observe", json=payload)
    assert r_obs.status_code == 200
    assert r_obs.json()["total_registered"] == 3

    r_cycle = client.post(
        "/run-cycle",
        json={
            "hypothesis": {
                "hypothesis_id": "H_API_1",
                "statement": "X predicts Y",
                "target_id": "Y",
                "predictor_ids": ["X"],
            },
            "config": {"enable_temporal_synthesis": False, "bootstrap_samples": 30},
        },
    )
    assert r_cycle.status_code == 200
    body = r_cycle.json()
    assert len(body["accepted"]) == 1
    assert body["accepted"][0]["variable_id"] == "Z"
