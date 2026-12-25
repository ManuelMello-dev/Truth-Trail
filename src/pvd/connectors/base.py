"""Abstract connector interface for sourcing real-world VariableSeries."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from ..schemas import VariableSeries


class DataConnector(ABC):
    """Base interface for all live and local PVD data connectors."""

    @abstractmethod
    def fetch_all(self) -> List[VariableSeries]:
        """Fetch and return sourced VariableSeries ready for PVDEngine.observe()."""
        raise NotImplementedError
