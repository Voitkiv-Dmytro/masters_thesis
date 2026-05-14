from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class AppConfig:
    default_symbols: List[str] = field(default_factory=lambda: ["AAPL", "MSFT", "GOOGL", "NVDA", "SPY"])
    benchmark_symbol: str = "^GSPC"
    period: str = "3y"
    interval: str = "1d"
    lookback_window: int = 20
    train_ratio: float = 0.8
    risk_free_rate_annual: float = 0.03
    max_weight: float = 0.40
    min_weight: float = 0.0
    forecast_horizon_days: int = 5
    trading_days_per_year: int = 252
    torch_epochs: int = 40
    torch_learning_rate: float = 0.0007
    torch_hidden_size: int = 24
    torch_num_layers: int = 2
    torch_dropout: float = 0.25
    random_state: int = 42
    available_tickers: List[str] = field(
        default_factory=lambda: [
            "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "AMD", "NFLX", "INTC",
            "SPY", "QQQ", "DIA", "IWM", "VTI", "VOO", "TLT", "GLD", "XLF", "XLE",
        ]
    )
    available_benchmarks: List[str] = field(
        default_factory=lambda: ["^GSPC", "^IXIC", "^DJI", "SPY", "QQQ", "VTI"]
    )
    available_periods: List[str] = field(default_factory=lambda: ["6mo", "1y", "2y", "3y", "5y", "10y"])
    available_intervals: List[str] = field(default_factory=lambda: ["1d", "1wk", "1mo"])


DEFAULT_CONFIG = AppConfig()
