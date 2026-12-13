# Daily_Market_Risk_Pack
An automated Python pipeline for daily market risk reporting, limit monitoring, and reconciliation. Built to track portfolio performance and risk exposure across a 10-asset equity portfolio (weights summing to 1.0) using 2 years of historical market data via `yfinance`
# Features
-Computes daily P&L, asset-class exposure, and 1-day 95% historical Value at Risk (VaR).
-Flags breaches for VaR limits, single-name concentration thresholds, and VaR backtest exceptions.
-Python (`pandas`, `NumPy`, `yfinance`, `Matplotlib`), Excel.

"""
Daily Market Risk Pack with Automated Controls
------------------------------------------------
Steps: load prices -> daily P&L -> exposure by asset class -> 1-day 95% historical VaR
       -> limit checks (breach log) -> Excel file with an independent VaR formula for reconciliation.

Run:   python risk_pack.py            (real data via yfinance)
       python risk_pack.py --synthetic (offline test data)
Install: pip install pandas numpy yfinance openpyxl matplotlib
"""
import sys
import numpy as np
import pandas as pd

# ---------------- 1. CONFIG (edit these, and be ready to justify each) ----------------
PORTFOLIO_VALUE = 5000000         # starting value in USD
HOLDINGS = {                         # ticker: (asset class, initial weight)
    "SPY":  ("Equity",       0.10),
    "QQQ":  ("Equity",       0.10),
    "AAPL": ("Equity",       0.05),
    "MSFT": ("Equity",       0.10),
    "JPM":  ("Equity",       0.20),
    "XOM":  ("Equity",       0.05),
    "TLT":  ("Govt Bonds",   0.15),
    "LQD":  ("Credit",       0.10),
    "GLD":  ("Commodity",    0.10),
    "EEM":  ("EM Equity",    0.05),
}
START, END = "2023-12-01", "2025-12-04"# now i'm changing period for 1 year only.
CONFIDENCE = 0.99                      # Because I heard that few banks use 99% confidece level.
VAR_WINDOW = 250                      # trading days used for rolling VaR
LIMIT_VAR_PCT = 0.015                 # VaR must stay under 1.5% of portfolio value
LIMIT_SINGLE_NAME = 0.20              # no position above 20% (SPY starts at 15%, so drift can breach)
OUT = "."                             # output folder

# ---------------- 2. DATA ----------------
def load_prices(synthetic=False):
    tickers = list(HOLDINGS)
    if synthetic:
        rng = np.random.default_rng(42)
        idx = pd.bdate_range(START, END)
        rets = rng.normal(0.0004, 0.012, (len(idx), len(tickers)))
        return pd.DataFrame(100 * np.exp(rets.cumsum(axis=0)), index=idx, columns=tickers)
    import yfinance as yf
    px = yf.download(tickers, start=START, end=END, auto_adjust=True, progress=False)["Close"]
    return px[tickers]

def validate(px):
    """Data-quality control: log issues instead of silently fixing them."""
    issues = []
    missing = px.isna().sum()
    for t, n in missing[missing > 0].items():
        issues.append(f"{t}: {n} missing prices (forward-filled)")
    if (px <= 0).any().any():
        issues.append("Non-positive prices found")
    jumps = px.pct_change().abs().stack()
    for (d, t), v in jumps[jumps > 0.15].items():
        issues.append(f"{t}: {v:.1%} one-day move on {d.date()} (check for data error)")
    return px.ffill().dropna(), issues

# ---------------- 3. CALCULATIONS ----------------
def build_positions(px):
    """Buy-and-hold: shares fixed on day 1, so weights drift (this can cause concentration breaches)."""
    w0 = pd.Series({t: v[1] for t, v in HOLDINGS.items()})
    shares = (PORTFOLIO_VALUE * w0) / px.iloc[0]
    values = px * shares                      # position value per day
    return shares, values

def var_hist(returns, conf=CONFIDENCE):
    """Historical VaR as a positive loss fraction. np.percentile default (linear) == Excel PERCENTILE.INC"""
    return -np.percentile(returns, (1 - conf) * 100)

def main(synthetic=False):
    px, issues = validate(load_prices(synthetic))
    shares, values = build_positions(px)
    total = values.sum(axis=1)
    port_ret = total.pct_change().dropna()
    pnl = total.diff().dropna()

    # Exposure by asset class (latest day)
    cls = pd.Series({t: v[0] for t, v in HOLDINGS.items()})
    exposure = values.iloc[-1].groupby(cls).sum().to_frame("Exposure_USD")
    exposure["Weight"] = exposure["Exposure_USD"] / total.iloc[-1]

    # Rolling VaR (uses PRIOR 250 days so today's loss is tested against yesterday's VaR)
    roll_var = port_ret.rolling(VAR_WINDOW).apply(var_hist, raw=True).shift(1)
    var_usd = roll_var * total.shift(1).reindex(roll_var.index)

    # ---------------- 4. CONTROLS: breach log ----------------
    breaches = []
    weights = values.div(total, axis=0)
    for d in port_ret.index[VAR_WINDOW:]:
        if roll_var[d] > LIMIT_VAR_PCT:
            breaches.append([d.date(), "VaR limit", LIMIT_VAR_PCT, round(roll_var[d], 4), "Volatility regime"])
        for t in weights.columns:
            if weights.loc[d, t] > LIMIT_SINGLE_NAME:
                breaches.append([d.date(), f"Concentration {t}", LIMIT_SINGLE_NAME,
                                 round(weights.loc[d, t], 4), "Price drift vs other holdings"])
        if -port_ret[d] > roll_var[d]:
            top = (values.diff().loc[d]).idxmin()
            breaches.append([d.date(), "VaR backtest exception", round(roll_var[d], 4),
                             round(-port_ret[d], 4), f"Largest loss driver: {top}"])
    breach_df = pd.DataFrame(breaches, columns=["Date", "Metric", "Limit", "Actual", "Likely_Driver"])

    # ---------------- 5. OUTPUTS ----------------
    breach_df.to_csv(f"{OUT}/breach_log.csv", index=False)
    pd.Series(issues, name="data_quality_issues").to_csv(f"{OUT}/data_quality_log.csv", index=False)
    latest_var = var_hist(port_ret.iloc[-VAR_WINDOW:])
    python_results = {"VaR_95_1d_pct": latest_var, "VaR_95_1d_USD": latest_var * total.iloc[-1]}

    write_excel(port_ret.iloc[-VAR_WINDOW:], python_results, exposure, total)
    make_chart(total, var_usd, breach_df)

    print(f"Portfolio value: ${total.iloc[-1]:,.0f}")
    print(f"1-day 95% historical VaR: {latest_var:.2%}  (${latest_var*total.iloc[-1]:,.0f})")
    print(f"Data-quality issues: {len(issues)} | Breaches logged: {len(breach_df)}")
    print(breach_df["Metric"].str.split().str[0].value_counts().to_string())
    print(exposure.round(3))

# ---------------- 6. EXCEL RECONCILIATION ----------------
def write_excel(ret_window, py_res, exposure, total):
    """Writes the same returns to Excel and computes VaR with an Excel formula,
    then compares to Python's number. Variance = Python - Excel."""
    from openpyxl import Workbook
    wb = Workbook(); ws = wb.active; ws.title = "Recon"
    ws.append(["Date", "Portfolio_Return"])
    for d, r in ret_window.items():
        ws.append([d.date(), float(r)])
    n = len(ret_window) + 1
    ws["D1"], ws["E1"] = "Metric", "Value"
    ws["D2"], ws["E2"] = "Python VaR (loss %)", py_res["VaR_95_1d_pct"]
    ws["D3"], ws["E3"] = "Excel VaR (loss %)", f"=-PERCENTILE.INC(B2:B{n},0.05)"
    ws["D4"], ws["E4"] = "Variance", "=E2-E3"
    ws["D5"], ws["E5"] = "Tolerance", 0.00001
    ws["D6"], ws["E6"] = "Status", '=IF(ABS(E4)<=E5,"RECONCILED","INVESTIGATE")'
    ws["D8"], ws["E8"] = "Explanation of variance:", "(write root cause here)"
    ws2 = wb.create_sheet("Exposure")
    ws2.append(["Asset class", "Exposure_USD", "Weight"])
    for k, row in exposure.iterrows():
        ws2.append([k, float(row["Exposure_USD"]), float(row["Weight"])])
    wb.save(f"{OUT}/risk_recon.xlsx")

def make_chart(total, var_usd, breach_df):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax[0].plot(total); ax[0].set_title("Portfolio value (USD)")
    ax[1].plot(var_usd, color="firebrick"); ax[1].set_title("Rolling 1-day 95% VaR (USD)")
    plt.tight_layout(); plt.savefig(f"{OUT}/risk_dashboard.png", dpi=130)

if __name__ == "__main__":
    main(synthetic="--synthetic" in sys.argv)
