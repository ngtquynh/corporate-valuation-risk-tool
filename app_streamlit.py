
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from finance_data import get_ticker_data, estimate_fcf_ttm, historical_volatility, safe_get
from valuation import DCFInputs, dcf_valuation, comps_valuation
from risk import MonteCarloSettings, run_monte_carlo
from report import build_pdf_report

st.set_page_config(page_title="Corporate Valuation & Risk Tool", layout="wide")

# Sidebar — Inputs
st.sidebar.header("Inputs")
ticker = st.sidebar.text_input("Target Ticker", value="AAPL").strip().upper()
peer_str = st.sidebar.text_input("Peer Tickers (comma-separated)", value="MSFT,GOOGL,AMZN").upper()
peers = [p.strip() for p in peer_str.split(",") if p.strip()]

st.sidebar.subheader("DCF Settings")
growth_years = st.sidebar.slider("Forecast Years", 3, 10, 5)
growth_rate = st.sidebar.number_input("Annual FCF Growth (Base Case)", value=0.05, step=0.005, format="%.3f")
wacc = st.sidebar.number_input("WACC / Discount Rate", value=0.09, step=0.005, format="%.3f")
terminal_method = st.sidebar.selectbox("Terminal Method", options=["gordon", "exit_multiple"], index=0)
terminal_g = st.sidebar.number_input("Gordon Growth (long-term)", value=0.02, step=0.002, format="%.3f")
exit_multiple = st.sidebar.number_input("Exit Multiple (if used)", value=12.0, step=0.5, format="%.1f")

st.sidebar.subheader("Monte Carlo")
sims = st.sidebar.number_input("Simulations", value=10000, min_value=1000, max_value=1000000, step=1000)
mc_growth_mu = st.sidebar.number_input("Growth μ", value=growth_rate, step=0.005, format="%.3f")
mc_growth_sigma = st.sidebar.number_input("Growth σ", value=0.03, step=0.005, format="%.3f")
mc_wacc_mu = st.sidebar.number_input("WACC μ", value=wacc, step=0.005, format="%.3f")
mc_wacc_sigma = st.sidebar.number_input("WACC σ", value=0.02, step=0.005, format="%.3f")
mc_exit_mu = st.sidebar.number_input("Exit Multiple μ", value=exit_multiple, step=0.5, format="%.1f")
mc_exit_sigma = st.sidebar.number_input("Exit Multiple σ", value=2.5, step=0.5, format="%.1f")

st.sidebar.subheader("Scenarios")
scenarios = {
    "Pessimistic": {"growth": growth_rate - 0.03, "wacc": wacc + 0.02},
    "Base Case": {"growth": growth_rate, "wacc": wacc},
    "Optimistic": {"growth": growth_rate + 0.03, "wacc": wacc - 0.02},
}

# Main
st.title("Corporate Valuation & Risk Tool")
st.caption("Pulls market data, runs DCF & Comps, and simulates risk via Monte Carlo.")

@st.cache_data(show_spinner=False, ttl=3600)
def load_target_and_peers(ticker: str, peers: list[str]):
    tgt = get_ticker_data(ticker)
    peer_data = {p: get_ticker_data(p) for p in peers}
    return tgt, peer_data

with st.spinner("Fetching market & financial data..."):
    target, peer_data = load_target_and_peers(ticker, peers)

col1, col2, col3 = st.columns(3)
with col1:
    st.subheader(f"{target['long_name']} ({target['ticker']})")
    st.write(f"Sector: {target.get('sector')}")
    st.write(f"Market Cap: {target.get('market_cap')}")
    st.write(f"Beta: {target.get('beta')}")

with col2:
    vol = historical_volatility(target["history"])
    st.metric("Annualized Volatility (1Y)", f"{vol:.2%}" if vol is not None else "N/A")
    st.metric("TTM EBITDA (info)", f"{target.get('ebitda'):,}" if target.get('ebitda') else "N/A")

with col3:
    st.metric("Enterprise Value", f"{target.get('enterprise_value'):,}" if target.get('enterprise_value') else "N/A")
    st.metric("Trailing P/E", f"{target.get('pe'):.2f}" if target.get('pe') else "N/A")
    st.metric("P/S (TTM)", f"{target.get('ps'):.2f}" if target.get('ps') else "N/A")

price_hist = target["history"].reset_index()[["Date", "Close"]]
fig_price = px.line(price_hist, x="Date", y="Close", title="Price History")
st.plotly_chart(fig_price, use_container_width=True)

# DCF Section
st.header("DCF Valuation")
fcf_ttm = estimate_fcf_ttm(target["financials"])
shares_out = safe_get(target["info"], "sharesOutstanding") or np.nan
net_debt = (safe_get(target["enterprise_value"], "value") if isinstance(target.get("enterprise_value"), dict) else target.get("enterprise_value")) - (target.get("market_cap") or 0)
if net_debt is None:
    net_debt = 0.0

if fcf_ttm is None:
    st.warning("Could not compute TTM FCF from quarterly cash flows. You can still run scenarios using a manual FCF.")
    fcf_ttm = st.number_input("Manual Current FCF (TTM)", value=1_000_000_000.0, step=10_000_000.0, format="%.0f")

inp = DCFInputs(
    fcf0=float(fcf_ttm),
    growth_years=int(growth_years),
    growth_rate=float(growth_rate),
    wacc=float(wacc),
    terminal_method=terminal_method,
    terminal_g=float(terminal_g),
    exit_multiple=float(exit_multiple),
    net_debt=float(net_debt or 0.0),
    shares_out=float(shares_out or np.nan)
)
dcf_res = dcf_valuation(inp)

st.write("**DCF Results (Base Case)**")
st.json(dcf_res)

# Scenario Table
rows = []
for name, sc in scenarios.items():
    s_inp = DCFInputs(**{**inp.__dict__, "growth_rate": sc["growth"], "wacc": sc["wacc"]})
    res = dcf_valuation(s_inp)
    rows.append({"Scenario": name, "Equity Value": res["equity_value"], "Implied Price": res["implied_price"]})
scen_df = pd.DataFrame(rows).set_index("Scenario")
st.subheader("Scenario Summary")
st.dataframe(scen_df.style.format({"Equity Value": "{:,.0f}", "Implied Price": "{:,.2f}"}))

# Comps Section
st.header("Comparable Company Analysis")
peer_mults = {}
for p, d in peer_data.items():
    mults = {
        "pe": d.get("pe"),
        "ps": d.get("ps"),
        "ev_ebitda": None
    }
    ev = d.get("enterprise_value")
    ebitda = d.get("ebitda")
    if ev and ebitda and ebitda != 0:
        mults["ev_ebitda"] = ev / ebitda
    peer_mults[p] = mults

target_metrics = {
    "revenue": safe_get(target["info"], "totalRevenue"),
    "net_income": safe_get(target["info"], "netIncomeToCommon"),
    "ebitda": target.get("ebitda"),
}
comp_vals = comps_valuation(target_metrics, peer_mults)
st.write("Peer Multiples (raw):", peer_mults)
st.write("Comps Implied Values:", comp_vals)

# Monte Carlo
st.header("Monte Carlo Risk Simulation")
settings = MonteCarloSettings(
    sims=int(sims),
    growth_mu=float(mc_growth_mu),
    growth_sigma=float(mc_growth_sigma),
    wacc_mu=float(mc_wacc_mu),
    wacc_sigma=float(mc_wacc_sigma),
    exit_mu=float(mc_exit_mu),
    exit_sigma=float(mc_exit_sigma),
    terminal_method=terminal_method,
    terminal_g=float(terminal_g)
)
with st.spinner("Running simulations..."):
    mc_vals = run_monte_carlo(base_fcf=float(fcf_ttm), years=int(growth_years), net_debt=float(net_debt or 0.0),
                              shares_out=float(shares_out or np.nan if shares_out else np.nan), settings=settings)
mc_series = pd.Series(mc_vals).dropna()
fig_mc = px.histogram(mc_series, nbins=60, title="Monte Carlo: Equity Value Distribution", marginal="box")
st.plotly_chart(fig_mc, use_container_width=True)

st.write(f"Mean: {mc_series.mean():,.0f}  |  Median: {mc_series.median():,.0f}  |  5th pct: {mc_series.quantile(0.05):,.0f}  |  95th pct: {mc_series.quantile(0.95):,.0f}")

# Export
st.header("Export")
assumptions = {
    "Ticker": ticker,
    "Peers": peers,
    "DCF Growth Years": growth_years,
    "DCF Growth Rate": growth_rate,
    "WACC": wacc,
    "Terminal Method": terminal_method,
    "Terminal g": terminal_g,
    "Exit Multiple": exit_multiple,
    "MC sims": sims,
    "MC Growth μ/σ": (mc_growth_mu, mc_growth_sigma),
    "MC WACC μ/σ": (mc_wacc_mu, mc_wacc_sigma),
    "MC Exit μ/σ": (mc_exit_mu, mc_exit_sigma),
}
results = {
    "DCF Equity Value (Base)": f"{dcf_res['equity_value']:,.0f}",
    "DCF Implied Price (Base)": f"{dcf_res['implied_price']:,.2f}",
    "MC Mean Equity Value": f"{mc_series.mean():,.0f}",
    "MC 5th–95th pct": f"{mc_series.quantile(0.05):,.0f} – {mc_series.quantile(0.95):,.0f}",
}

csv_df = scen_df.copy()
csv_path = "valuation_scenarios.csv"
csv_df.to_csv(csv_path)
st.download_button("Download Scenario Table (CSV)", data=open(csv_path, "rb"), file_name="valuation_scenarios.csv")

pdf_path = "valuation_report.pdf"
if st.button("Build PDF Report"):
    build_pdf_report(pdf_path, assumptions, results, notes="Auto-generated by the Corporate Valuation & Risk Tool.")
    st.success("PDF built. Use the button below to download.")
    st.download_button("Download PDF Report", data=open(pdf_path, "rb"), file_name="valuation_report.pdf")
