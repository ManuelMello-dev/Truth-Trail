"""
Live FRED (Federal Reserve Economic Data) connector.

Fetches public CSV time series directly from fred.stlouisfed.org without
requiring an API key, with optional local disk caching and stationarity
transforms (YoY pct_change, MoM pct_change, first diff, level).
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import List, Literal, Optional

import httpx
import numpy as np
import pandas as pd

from ..schemas import Scale, VariableSeries
from .base import DataConnector


FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"


@dataclass(frozen=True)
class FREDSeriesSpec:
    series_id: str
    name: str
    scale: Scale
    source: str
    domain: str
    unit: str = ""
    reliability: float = 0.92
    resample: str = "MS"  # Monthly start alignment by default
    transform: Literal["level", "pct_change", "diff", "zscore"] = "pct_change"
    transform_periods: int = 12  # 12-month YoY change removes seasonality & unit roots


class FREDConnector(DataConnector):
    """Live FRED CSV connector with disk caching and concurrency-safe HTTP client."""

    def __init__(
        self,
        specs: List[FREDSeriesSpec],
        cache_dir: Optional[Path] = None,
        timeout_seconds: float = 20.0,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> None:
        self.specs = specs
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout_seconds = timeout_seconds
        self.start_date = start_date
        self.end_date = end_date

    def _download_csv(self, client: httpx.Client, series_id: str) -> str:
        cache_path = (self.cache_dir / f"{series_id}.csv") if self.cache_dir else None
        if cache_path is not None and cache_path.exists() and cache_path.stat().st_size > 40:
            return cache_path.read_text(encoding="utf-8")

        url = FRED_CSV_URL.format(series_id=series_id)
        resp = client.get(url, follow_redirects=True)
        resp.raise_for_status()
        text = resp.text
        if cache_path is not None:
            cache_path.write_text(text, encoding="utf-8")
        return text

    def _parse_series(self, csv_text: str, spec: FREDSeriesSpec) -> VariableSeries:
        df = pd.read_csv(io.StringIO(csv_text))
        date_col = df.columns[0]
        val_col = df.columns[1]
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
        df = df.dropna(subset=[date_col, val_col]).set_index(date_col).sort_index()

        s = df[val_col].astype(np.float64)
        if spec.resample:
            s = s.resample(spec.resample).mean().dropna()

        if spec.transform == "pct_change":
            s = s.pct_change(periods=spec.transform_periods).replace([np.inf, -np.inf], np.nan).dropna()
        elif spec.transform == "diff":
            s = s.diff(periods=spec.transform_periods).dropna()
        elif spec.transform == "zscore":
            std = float(s.std())
            s = ((s - float(s.mean())) / (std if std > 1e-9 else 1.0)).dropna()

        if self.start_date:
            s = s.loc[self.start_date :]
        if self.end_date:
            s = s.loc[: self.end_date]

        if len(s) == 0:
            raise ValueError(f"FRED series {spec.series_id} yielded 0 observations after transform/filtering.")

        return VariableSeries(
            variable_id=spec.series_id,
            name=spec.name,
            scale=spec.scale,
            source=spec.source,
            domain=spec.domain,
            unit=spec.unit,
            reliability=spec.reliability,
            timestamps=[ts.to_pydatetime() for ts in s.index],
            values=[float(v) for v in s.values],
            transform=spec.transform,
            metadata={
                "provider": "FRED",
                "series_id": spec.series_id,
                "resample": spec.resample,
                "transform_periods": spec.transform_periods,
            },
        )

    def fetch_all(self) -> List[VariableSeries]:
        results: List[VariableSeries] = []
        with httpx.Client(timeout=self.timeout_seconds) as client:
            for spec in self.specs:
                csv_text = self._download_csv(client, spec.series_id)
                results.append(self._parse_series(csv_text, spec))
        return results
