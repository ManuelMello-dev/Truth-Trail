"""
Peripheral Variable Discovery (PVD)
===================================
Independent multiscale autonomous peripheral analysis, causal identification,
and anti-confirmation-bias variable discovery engine.
"""

from .connectors import (
    DataConnector,
    FREDConnector,
    FREDSeriesSpec,
    TabularConnector,
    WorldBankConnector,
    WorldBankSeriesSpec,
)
from .scales import CROSS_SCALE_ROUTES, SCALE_DIAGNOSTIC_QUESTIONS, MultiscaleDiscoveryMesh
from .schemas import (
    BiasAuditReport,
    CandidateProposal,
    CausalDiagnostics,
    CausalRole,
    CrossScaleTrigger,
    CycleReport,
    Hypothesis,
    HypothesisStatus,
    OutcomeShift,
    Polarity,
    PVDConfig,
    Scale,
    ScoreBreakdown,
    ValidationResult,
    VariableSeries,
    WorkflowStage,
)
from .workflow import PVDEngine

__all__ = [
    "PVDEngine",
    "PVDConfig",
    "Hypothesis",
    "HypothesisStatus",
    "VariableSeries",
    "Scale",
    "Polarity",
    "CausalRole",
    "WorkflowStage",
    "CandidateProposal",
    "ScoreBreakdown",
    "OutcomeShift",
    "CausalDiagnostics",
    "ValidationResult",
    "CrossScaleTrigger",
    "BiasAuditReport",
    "CycleReport",
    "MultiscaleDiscoveryMesh",
    "SCALE_DIAGNOSTIC_QUESTIONS",
    "CROSS_SCALE_ROUTES",
    "DataConnector",
    "FREDConnector",
    "FREDSeriesSpec",
    "WorldBankConnector",
    "WorldBankSeriesSpec",
    "TabularConnector",
]
