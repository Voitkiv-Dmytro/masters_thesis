from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd



def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


@dataclass
class FeatureBundle:
    datasets: Dict[str, pd.DataFrame]
    feature_columns: Tuple[str, ...]
    returns: pd.DataFrame
    forecast_horizon: int


class FeatureEngineer:
    def __init__(self, forecast_horizon: int = 5) -> None:
        self.forecast_horizon = forecast_horizon

    def build(self, prices: pd.DataFrame, benchmark: pd.Series) -> FeatureBundle:
        returns = prices.pct_change().dropna()
        benchmark_ret = benchmark.pct_change().rename("benchmark_ret")

        datasets: Dict[str, pd.DataFrame] = {}
        feature_cols = (
            "ret_1",
            "ret_5",
            "ret_10",
            "ret_20",
            "vol_5",
            "vol_20",
            "ma_gap_5",
            "ma_gap_20",
            "momentum_10",
            "momentum_20",
            "rsi_14",
            "benchmark_ret",
            "benchmark_ret_5",
            "benchmark_momentum_20",
            "beta_20",
            "drawdown_20",
        )

        benchmark_momentum_full = benchmark.diff(20) / benchmark.shift(20)

        for symbol in prices.columns:
            close = prices[symbol]
            ret_1 = close.pct_change(1)
            ret_5 = close.pct_change(5)
            ret_10 = close.pct_change(10)
            ret_20 = close.pct_change(20)
            vol_5 = ret_1.rolling(5).std()
            vol_20 = ret_1.rolling(20).std()
            ma_gap_5 = (close / close.rolling(5).mean()) - 1.0
            ma_gap_20 = (close / close.rolling(20).mean()) - 1.0
            momentum_10 = close.diff(10) / close.shift(10)
            momentum_20 = close.diff(20) / close.shift(20)
            rsi_14 = _rsi(close, 14) / 100.0
            aligned_benchmark = benchmark_ret.reindex(close.index)
            benchmark_ret_5 = aligned_benchmark.rolling(5).mean()
            benchmark_momentum_20 = benchmark_momentum_full.reindex(close.index)
            beta_20 = ret_1.rolling(20).cov(aligned_benchmark) / aligned_benchmark.rolling(20).var()
            rolling_max_20 = close.rolling(20).max()
            drawdown_20 = close / rolling_max_20 - 1.0
            forward_return = close.shift(-self.forecast_horizon) / close - 1.0

            dataset = pd.DataFrame(
                {
                    "ret_1": ret_1,
                    "ret_5": ret_5,
                    "ret_10": ret_10,
                    "ret_20": ret_20,
                    "vol_5": vol_5,
                    "vol_20": vol_20,
                    "ma_gap_5": ma_gap_5,
                    "ma_gap_20": ma_gap_20,
                    "momentum_10": momentum_10,
                    "momentum_20": momentum_20,
                    "rsi_14": rsi_14,
                    "benchmark_ret": aligned_benchmark,
                    "benchmark_ret_5": benchmark_ret_5,
                    "benchmark_momentum_20": benchmark_momentum_20,
                    "beta_20": beta_20,
                    "drawdown_20": drawdown_20,
                    "target": forward_return,
                }
            ).dropna()
            datasets[symbol] = dataset

        return FeatureBundle(
            datasets=datasets,
            feature_columns=feature_cols,
            returns=returns,
            forecast_horizon=self.forecast_horizon,
        )
