"""
Base ObservationNode protocol (Section 2 & 8).

Every node is an independently deployable specialist:
  - Owns a defined domain, data sources, extraction rules, and cryptographic operator signer.
  - Retains a local history of published EvidenceEvents (supports decentralized offline operation).
  - Supports bidirectional mesh exchange: autonomous `observe()` AND `handle_request(InvestigationRequest)`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from ..protocol.events import EvidenceEvent, NodeSigner
from ..protocol.messages import InvestigationRequest, NodeResponse


class ObservationNode(ABC):
    node_id: str
    domain: str

    def __init__(self, node_id: str, domain: str, operator_id: str, secret_key: str) -> None:
        self.node_id = node_id
        self.domain = domain
        self.signer = NodeSigner(operator_id=operator_id, secret_key=secret_key)
        self.local_history: List[EvidenceEvent] = []

    def _emit(self, events: List[EvidenceEvent]) -> List[EvidenceEvent]:
        """Sign every event with operator key and append to local decentralized history."""
        signed = [self.signer.sign(ev) for ev in events]
        self.local_history.extend(signed)
        return signed

    @abstractmethod
    def observe(self, query: str = "", limit: int = 5) -> List[EvidenceEvent]:
        """Autonomously collect and publish fresh EvidenceEvents from this node's external sources."""
        raise NotImplementedError

    @abstractmethod
    def handle_request(self, request: InvestigationRequest) -> NodeResponse:
        """Accept, defer, or reject a structured InvestigationRequest from the reasoning mesh."""
        raise NotImplementedError
