from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd
import yfinance as yf


@dataclass
class MarketDataBundle:
    prices: pd.DataFrame
    benchmark: pd.Series


class MarketDataFetcher:
    """Loads real market data at runtime using Yahoo Finance."""

    def fetch(self, symbols: Iterable[str], benchmark_symbol: str, period: str = "3y", interval: str = "1d") -> MarketDataBundle:
        symbols = list(dict.fromkeys([s.strip().upper() for s in symbols if s.strip()]))
        if not symbols:
            raise ValueError("No asset symbols were provided.")

        data = yf.download(
            tickers=symbols + [benchmark_symbol],
            period=period,
            interval=interval,
            auto_adjust=True,
            progress=False,
            group_by="ticker",
            threads=True,
        )
        if data.empty:
            raise RuntimeError("No data returned from Yahoo Finance.")

        price_map: dict[str, pd.Series] = {}
        benchmark: pd.Series | None = None
        for symbol in symbols + [benchmark_symbol]:
            try:
                if len(symbols) == 1 and symbol != benchmark_symbol:
                    series = data["Close"].rename(symbol)
                else:
                    series = data[symbol]["Close"].rename(symbol)
            except Exception:
                continue
            series = pd.to_numeric(series, errors="coerce").dropna()
            if series.empty:
                continue
            if symbol == benchmark_symbol:
                benchmark = series
            else:
                price_map[symbol] = series

        if benchmark is None:
            raise RuntimeError("Benchmark series could not be loaded.")
        if len(price_map) < 2:
            raise RuntimeError("At least two asset time series are required for portfolio optimization.")

        prices = pd.concat(price_map.values(), axis=1).dropna(how="all").sort_index()
        benchmark = benchmark.reindex(prices.index).ffill().dropna()
        prices = prices.reindex(benchmark.index).dropna(axis=1, how="any")

        if prices.shape[1] < 2:
            raise RuntimeError("After alignment, fewer than two valid asset series remain.")

        return MarketDataBundle(prices=prices, benchmark=benchmark)
