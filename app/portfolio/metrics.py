from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PortfolioSummary:
    expected_return_annual: float
    volatility_annual: float
    sharpe_ratio: float


class PortfolioMetrics:
    @staticmethod
    def summarize(weights: np.ndarray, exp_returns_daily: pd.Series, cov_daily: pd.DataFrame, risk_free_annual: float, trading_days: int = 252) -> PortfolioSummary:
        port_return_daily = float(np.dot(weights, exp_returns_daily.values))
        port_vol_daily = float(np.sqrt(weights @ cov_daily.values @ weights))
        expected_return_annual = (1 + port_return_daily) ** trading_days - 1
        volatility_annual = port_vol_daily * np.sqrt(trading_days)
        sharpe = 0.0 if volatility_annual == 0 else (expected_return_annual - risk_free_annual) / volatility_annual
        return PortfolioSummary(expected_return_annual, volatility_annual, sharpe)
