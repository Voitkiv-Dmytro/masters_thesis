# Portfolio DSS

Desktop information system for decision support in investment portfolio optimization using machine learning.

## What the application does
- downloads live market data at runtime from the internet;
- engineers financial features from historical prices;
- trains and compares two models for each asset:
  - **Custom LSTM** implemented in PyTorch;
  - **Gradient Boosting Regressor** from scikit-learn;
- selects the lower-RMSE model per asset;
- forecasts next-period returns;
- builds an optimized long-only portfolio using constrained Sharpe maximization;
- shows allocation weights, model comparison, charts, and exports an Excel report.

## Architecture alignment with the thesis
This implementation follows the architecture already described in the thesis draft:
1. data acquisition and preprocessing;
2. financial analytics;
3. machine learning forecasting;
4. portfolio optimization;
5. decision support and visualization.

## Run locally
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m app.main
```

## Build desktop executable on Windows
```bat
build_windows.bat
```
The executable will be created in the `dist/PortfolioDSS` folder.

## Recommended default tickers
`AAPL, MSFT, GOOGL, NVDA, SPY`

## Notes
- Yahoo Finance data quality depends on market availability and ticker validity.
- The app is intended for research and educational use, not for production trading.
- For a stronger thesis evaluation, you can later add model explainability, transaction costs, rebalancing logic, and backtesting.
