from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .metrics import PortfolioMetrics, PortfolioSummary


@dataclass
class OptimizationResult:
    weights: pd.Series
    summary: PortfolioSummary


class PortfolioOptimizer:
    def optimize(
        self,
        exp_returns_daily: pd.Series,
        returns_history: pd.DataFrame,
        risk_free_rate_annual: float,
        min_weight: float = 0.0,
        max_weight: float = 0.4,
        trading_days: int = 252,
        allow_cash: bool = True,
        max_cash_weight: float = 0.30,
    ) -> OptimizationResult:
        rf_daily = (1 + risk_free_rate_annual) ** (1 / trading_days) - 1

        exp_returns_daily = exp_returns_daily.copy().astype(float)

        # Захист від нереалістичних ML-прогнозів.
        # Наприклад, щоб модель не давала +14000% річних.
        exp_returns_daily = exp_returns_daily.clip(
            lower=-0.20 / trading_days,
            upper=0.40 / trading_days,
        )

        if allow_cash:
            exp_returns_daily.loc["CASH"] = rf_daily

        risky_assets = [asset for asset in exp_returns_daily.index if asset != "CASH"]
        returns_ext = returns_history[risky_assets].copy()

        if allow_cash:
            returns_ext["CASH"] = 0.0

        returns_ext = returns_ext[exp_returns_daily.index]
        cov_daily = returns_ext.cov()

        n_assets = len(exp_returns_daily)

        bounds = []
        for asset in exp_returns_daily.index:
            if asset == "CASH":
                bounds.append((0.0, max_cash_weight))
            else:
                bounds.append((min_weight, max_weight))

        constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)

        # Початковий портфель: рівномірно між ризиковими активами,
        # CASH спочатку не домінує.
        x0 = np.zeros(n_assets)
        risky_count = len(risky_assets)

        for i, asset in enumerate(exp_returns_daily.index):
            if asset == "CASH":
                x0[i] = min(max_cash_weight, 0.10) if allow_cash else 0.0
            else:
                x0[i] = (1.0 - (min(max_cash_weight, 0.10) if allow_cash else 0.0)) / risky_count

        # Нормалізація на випадок числових похибок.
        x0 = x0 / x0.sum()

        def objective(weights: np.ndarray) -> float:
            port_return = float(np.dot(weights, exp_returns_daily.values))
            port_vol = float(np.sqrt(np.maximum(weights @ cov_daily.values @ weights, 1e-12)))
            sharpe = (port_return - rf_daily) / port_vol

            # Штраф за надмірну концентрацію в окремих ризикових активах.
            concentration_penalty = 0.01 * np.sum(np.square(weights))

            # Додатковий штраф за CASH, щоб система не тікала в кеш без потреби.
            cash_penalty = 0.0
            if allow_cash and "CASH" in exp_returns_daily.index:
                cash_idx = list(exp_returns_daily.index).index("CASH")
                cash_penalty = 0.03 * weights[cash_idx]

            return -(sharpe - concentration_penalty - cash_penalty)

        result = minimize(
            objective,
            x0=x0,
            bounds=bounds,
            constraints=constraints,
            method="SLSQP",
            options={"maxiter": 1000, "ftol": 1e-10},
        )

        if not result.success:
            raise RuntimeError(f"Optimization failed: {result.message}")

        weights = pd.Series(result.x, index=exp_returns_daily.index, name="weight")
        weights = weights[weights > 1e-6]

        summary = PortfolioMetrics.summarize(
            result.x,
            exp_returns_daily,
            cov_daily,
            risk_free_rate_annual,
            trading_days,
        )

        return OptimizationResult(weights=weights.sort_values(ascending=False), summary=summary)