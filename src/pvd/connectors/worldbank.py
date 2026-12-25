"""
Live World Bank Open Data API v2 connector for global macroeconomic,
environmental, energy, trade, and water indicators (no API key required).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Literal, Optional

import httpx
import numpy as np
import pandas as pd

from ..schemas import Scale, VariableSeries
from .base import DataConnector


WB_URL = "https://api.worldbank.org/v2/country/{country}/indicator/{indicator}?format=json&per_page=1000"


@dataclass(frozen=True)
class WorldBankSeriesSpec:
    variable_id: str
    country: str
    indicator: str
    name: str
    scale: Scale = Scale.GLOBAL
    source: str = "worldbank:WDI"
    domain: str = "global_macro"
    unit: str = ""
    reliability: float = 0.90
    transform: Literal["level", "pct_change", "diff", "zscore"] = "level"


class WorldBankConnector(DataConnector):
    """Fetches annual World Bank indicators and optionally caches raw JSON."""

    def __init__(
        self,
        specs: List[WorldBankSeriesSpec],
        cache_dir: Optional[Path] = None,
        timeout_seconds: float = 20.0,
    ) -> None:
        self.specs = specs
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout_seconds = timeout_seconds

    def _download_json(self, client: httpx.Client, spec: WorldBankSeriesSpec) -> list:
        cache_path = (
            self.cache_dir / f"wb_{spec.country}_{spec.indicator}.json"
            if self.cache_dir is not None
            else None
        )
        if cache_path is not None and cache_path.exists():
            return json.loads(cache_path.read_text(encoding="utf-8"))

        url = WB_URL.format(country=spec.country, indicator=spec.indicator)
        resp = client.get(url, follow_redirects=True)
        resp.raise_for_status()
        payload = resp.json()
        if cache_path is not None:
            cache_path.write_text(json.dumps(payload), encoding="utf-8")
        return payload

    def fetch_all(self) -> List[VariableSeries]:
        series_list: List[VariableSeries] = []
        with httpx.Client(timeout=self.timeout_seconds) as client:
            for spec in self.specs:
                payload = self._download_json(client, spec)
                if not isinstance(payload, list) or len(payload) < 2 or not payload[1]:
                    raise ValueError(f"Empty World Bank payload for {spec.country}/{spec.indicator}")
                rows = [
                    (datetime(int(r["date"]), 1, 1), float(r["value"]))
                    for r in payload[1]
                    if r.get("value") is not None and r.get("date")
                ]
                rows.sort(key=lambda t: t[0])
                idx = pd.DatetimeIndex([r[0] for r in rows])
                s = pd.Series([r[1] for r in rows], index=idx, dtype=np.float64)

                if spec.transform == "pct_change":
                    s = s.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
                elif spec.transform == "diff":
                    s = s.diff().dropna()
                elif spec.transform == "zscore":
                    std = float(s.std())
                    s = ((s - float(s.mean())) / (std if std > 1e-9 else 1.0)).dropna()

                series_list.append(
                    VariableSeries(
                        variable_id=spec.variable_id,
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
                            "provider": "WorldBank",
                            "country": spec.country,
                            "indicator": spec.indicator,
                        },
                    )
                )
        return series_list
