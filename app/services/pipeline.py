from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd

from app.core.config import AppConfig
from app.data.fetcher import MarketDataFetcher
from app.features.engineering import FeatureEngineer
from app.models.base import ModelMetrics
from app.models.gbm_model import GradientBoostingForecast
from app.models.lstm_model import CustomLSTMForecast
from app.portfolio.optimizer import OptimizationResult, PortfolioOptimizer


@dataclass
class PipelineResult:
    prices: pd.DataFrame
    model_metrics: List[ModelMetrics]
    expected_returns_daily: pd.Series
    optimization: OptimizationResult


class AnalysisPipeline:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.fetcher = MarketDataFetcher()
        self.features = FeatureEngineer(forecast_horizon=config.forecast_horizon_days)
        self.optimizer = PortfolioOptimizer()
        self.gbm = GradientBoostingForecast(random_state=config.random_state)
        self.lstm = CustomLSTMForecast(
            lookback=config.lookback_window,
            epochs=config.torch_epochs,
            learning_rate=config.torch_learning_rate,
            hidden_size=config.torch_hidden_size,
            num_layers=config.torch_num_layers,
            dropout=config.torch_dropout,
            random_state=config.random_state,
        )

    def run(self, symbols: list[str], benchmark_symbol: str | None = None, period: str | None = None, interval: str | None = None) -> PipelineResult:
        bundle = self.fetcher.fetch(
            symbols=symbols,
            benchmark_symbol=benchmark_symbol or self.config.benchmark_symbol,
            period=period or self.config.period,
            interval=interval or self.config.interval,
        )
        features = self.features.build(bundle.prices, bundle.benchmark)
        metrics: List[ModelMetrics] = []
        forecasts: dict[str, float] = {}

        for symbol, dataset in features.datasets.items():
            gbm_metrics = self.gbm.fit_predict(dataset, features.feature_columns)
            gbm_metrics.symbol = symbol
            metrics.append(gbm_metrics)

            lstm_metrics = self.lstm.fit_predict(dataset, features.feature_columns)
            lstm_metrics.symbol = symbol
            metrics.append(lstm_metrics)

            hist_mean = float(features.returns[symbol].mean())
            gbm_pred = gbm_metrics.prediction
            lstm_pred = lstm_metrics.prediction
            ensemble_pred = 0.45 * gbm_pred + 0.35 * lstm_pred + 0.20 * hist_mean
            ensemble_pred = float(np.clip(ensemble_pred, -0.15, 0.15))
            forecasts[symbol] = ensemble_pred

        exp_returns_period = pd.Series(forecasts).sort_index()
        horizon = max(features.forecast_horizon, 1)
        exp_returns_daily = (1.0 + exp_returns_period) ** (1.0 / horizon) - 1.0
        exp_returns_daily = exp_returns_daily.clip(lower=-0.02, upper=0.02)

        optimization = self.optimizer.optimize(
            exp_returns_daily=exp_returns_daily,
            returns_history=features.returns,
            risk_free_rate_annual=self.config.risk_free_rate_annual,
            min_weight=self.config.min_weight,
            max_weight=self.config.max_weight,
            trading_days=self.config.trading_days_per_year,
        )
        return PipelineResult(
            prices=bundle.prices,
            model_metrics=metrics,
            expected_returns_daily=exp_returns_daily,
            optimization=optimization,
        )
