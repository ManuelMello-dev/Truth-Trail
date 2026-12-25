"""
CSV and Pandas DataFrame connector for ingesting arbitrary tabular datasets
into PVDEngine with per-column scale, provenance source, and domain metadata.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd

from ..schemas import Scale, VariableSeries
from .base import DataConnector


class TabularConnector(DataConnector):
    """Ingests a CSV file or DataFrame into sourced VariableSeries objects."""

    def __init__(
        self,
        data: Union[Path, str, pd.DataFrame],
        timestamp_col: str,
        column_scales: Dict[str, Scale],
        column_sources: Optional[Dict[str, str]] = None,
        column_names: Optional[Dict[str, str]] = None,
        column_domains: Optional[Dict[str, str]] = None,
        column_reliability: Optional[Dict[str, float]] = None,
    ) -> None:
        self.data = data
        self.timestamp_col = timestamp_col
        self.column_scales = column_scales
        self.column_sources = column_sources or {}
        self.column_names = column_names or {}
        self.column_domains = column_domains or {}
        self.column_reliability = column_reliability or {}

    def fetch_all(self) -> List[VariableSeries]:
        df = self.data.copy() if isinstance(self.data, pd.DataFrame) else pd.read_csv(self.data)
        df[self.timestamp_col] = pd.to_datetime(df[self.timestamp_col])
        df = df.sort_values(self.timestamp_col)

        out: List[VariableSeries] = []
        for col, scale in self.column_scales.items():
            if col not in df.columns:
                continue
            sub = df[[self.timestamp_col, col]].dropna()
            if len(sub) == 0:
                continue
            out.append(
                VariableSeries(
                    variable_id=col,
                    name=self.column_names.get(col, col),
                    scale=scale,
                    source=self.column_sources.get(col, f"tabular:{col}"),
                    domain=self.column_domains.get(col, "tabular"),
                    reliability=self.column_reliability.get(col, 0.9),
                    timestamps=[ts.to_pydatetime() for ts in pd.DatetimeIndex(sub[self.timestamp_col])],
                    values=[float(v) for v in sub[col].astype(np.float64).values],
                )
            )
        return out
