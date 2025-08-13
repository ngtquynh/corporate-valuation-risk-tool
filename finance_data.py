
from __future__ import annotations
import yfinance as yf
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional

def safe_get(d: Dict[str, Any], key: str, default=None):
    try:
        return d.get(key, default)
    except Exception:
        return default

def get_ticker_data(ticker: str) -> Dict[str, Any]:
    t = yf.Ticker(ticker)
    info = t.get_info() if hasattr(t, "get_info") else getattr(t, "info", {}) or {}
    hist = t.history(period="10y", auto_adjust=False)  # price history
    financials = {}
    try:
        financials = {
            "income_stmt": t.income_stmt,  # annual
            "balance_sheet": t.balance_sheet,
            "cashflow": t.cashflow,
            "quarterly_income_stmt": t.quarterly_income_stmt,
            "quarterly_cashflow": t.quarterly_cashflow,
        }
    except Exception:
        financials = {"income_stmt": pd.DataFrame(), "balance_sheet": pd.DataFrame(), "cashflow": pd.DataFrame(),
                      "quarterly_income_stmt": pd.DataFrame(), "quarterly_cashflow": pd.DataFrame()}

    # Convenience pulls
    market_cap = safe_get(info, "marketCap")
    beta = safe_get(info, "beta")
    ev = safe_get(info, "enterpriseValue")
    pe = safe_get(info, "trailingPE") or safe_get(info, "forwardPE")
    ps = safe_get(info, "priceToSalesTrailing12Months")
    ebitda = safe_get(info, "ebitda")

    sector = safe_get(info, "sector")
    long_name = safe_get(info, "longName") or ticker

    return {
        "ticker": ticker,
        "long_name": long_name,
        "info": info,
        "history": hist,
        "financials": financials,
        "market_cap": market_cap,
        "beta": beta,
        "enterprise_value": ev,
        "pe": pe,
        "ps": ps,
        "ebitda": ebitda,
        "sector": sector,
    }

def compute_ttm_from_quarterlies(df: pd.DataFrame, line_item: str) -> Optional[float]:
    try:
        if df is None or df.empty:
            return None
        # yfinance quarterly frames use line items as index
        if line_item not in df.index:
            return None
        vals = df.loc[line_item].astype(float).dropna().sort_index(ascending=False)
        if len(vals) < 4:
            return float(vals.sum()) if len(vals) > 0 else None
        return float(vals.iloc[:4].sum())
    except Exception:
        return None

def estimate_fcf_ttm(financials: Dict[str, pd.DataFrame]) -> Optional[float]:
    # FCF ≈ Operating Cash Flow - CapEx (TTM from quarterly cash flow)
    ocf = compute_ttm_from_quarterlies(financials.get("quarterly_cashflow"), "Operating Cash Flow")
    capex = compute_ttm_from_quarterlies(financials.get("quarterly_cashflow"), "Capital Expenditure")
    if ocf is None or capex is None:
        return None
    return float(ocf - abs(capex))

def historical_volatility(hist: pd.DataFrame, window_days: int = 252) -> Optional[float]:
    try:
        returns = np.log(hist["Close"]).diff().dropna()
        vol = returns.tail(window_days).std() * np.sqrt(252)
        return float(vol)
    except Exception:
        return None
