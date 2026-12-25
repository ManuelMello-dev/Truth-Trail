"""Live end-to-end integration test for Truth Trail + PVD on real public APIs (Federal Register, SEC EDGAR, News RSS, FRED)."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from examples.live_investigation import run_live_investigation


@pytest.mark.live
def test_live_end_to_end_investigation_with_real_fred_and_nodes(tmp_path):
    out_json = tmp_path / "live_report.json"
    report = run_live_investigation(db_path=tmp_path / "mesh.db", output_json=out_json)

    assert out_json.exists()
    assert report.events_ingested >= 6
    assert report.hypothesis.source_independence.unique_nodes == 3
    assert len(report.hypothesis.missing_variables) >= 2
    assert len(report.hypothesis.alternative_explanations) >= 1
    assert report.hypothesis.scenario_tree is not None
    assert len(report.hypothesis.scenario_tree.branches) == 3
    assert report.pvd_summary.get("pvd_cycle_id") is not None
    assert report.pvd_summary["bias_audit"]["invariant_satisfied"] is True
    assert report.multiscale is not None
    for proj in report.multiscale.projections.values():
        assert 0.0 <= proj.density <= 1.0
