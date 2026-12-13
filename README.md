# Daily_Market_Risk_Pack
An automated Python pipeline for daily market risk reporting, limit monitoring, and reconciliation. Built to track portfolio performance and risk exposure across a 10-asset equity portfolio (weights summing to 1.0) using 2 years of historical market data via `yfinance`
# Features
-Computes daily P&L, asset-class exposure, and 1-day 95% historical Value at Risk (VaR).
-Flags breaches for VaR limits, single-name concentration thresholds, and VaR backtest exceptions.
-Python (`pandas`, `NumPy`, `yfinance`, `Matplotlib`), Excel.
