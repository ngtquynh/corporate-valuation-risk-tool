
from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Optional

@dataclass
class DCFInputs:
    fcf0: float                # current/starting FCF (TTM)
    growth_years: int          # forecast horizon
    growth_rate: float         # annual FCF growth over forecast
    wacc: float                # discount rate
    terminal_method: str       # 'gordon' or 'exit_multiple'
    terminal_g: float = 0.02   # long-term growth for Gordon
    exit_multiple: float = 12  # EV/EBITDA or FCF multiple for exit (simplified)
    net_debt: float = 0.0
    shares_out: Optional[float] = None

def dcf_valuation(inp: DCFInputs) -> Dict[str, float]:
    # Project cash flows
    years = np.arange(1, inp.growth_years + 1)
    fcfs = np.array([inp.fcf0 * ((1 + inp.growth_rate) ** y) for y in years], dtype=float)

    # Discount factors
    disc = np.array([(1 + inp.wacc) ** y for y in years], dtype=float)
    pv_fcfs = (fcfs / disc).sum()

    # Terminal value
    if inp.terminal_method == "gordon":
        tv = fcfs[-1] * (1 + inp.terminal_g) / (inp.wacc - inp.terminal_g)
    else:
        # Exit multiple applied to last projected FCF (simple proxy)
        tv = fcfs[-1] * inp.exit_multiple

    pv_tv = tv / ((1 + inp.wacc) ** inp.growth_years)

    ev = pv_fcfs + pv_tv
    equity_value = ev - inp.net_debt
    if inp.shares_out and inp.shares_out > 0:
        price = equity_value / inp.shares_out
    else:
        price = np.nan

    return {
        "pv_fcfs": float(pv_fcfs),
        "pv_terminal": float(pv_tv),
        "enterprise_value": float(ev),
        "equity_value": float(equity_value),
        "implied_price": float(price) if price == price else float("nan"),
    }

def comps_valuation(
    target_metrics: Dict[str, float],
    peer_multiples: Dict[str, Dict[str, float]]
) -> Dict[str, float]:
    # Compute median multiples across peers, then apply to target metrics
    import numpy as np
    mult_pe = [v.get("pe") for v in peer_multiples.values() if v.get("pe")]
    mult_ps = [v.get("ps") for v in peer_multiples.values() if v.get("ps")]
    mult_ev_ebitda = [v.get("ev_ebitda") for v in peer_multiples.values() if v.get("ev_ebitda")]

    out = {}
    if mult_pe and target_metrics.get("net_income"):
        median_pe = float(np.median(mult_pe))
        out["equity_pe"] = float(median_pe * target_metrics["net_income"])
    if mult_ps and target_metrics.get("revenue"):
        median_ps = float(np.median(mult_ps))
        out["equity_ps"] = float(median_ps * target_metrics["revenue"])
    if mult_ev_ebitda and target_metrics.get("ebitda"):
        median_ev_ebitda = float(np.median(mult_ev_ebitda))
        ev = float(median_ev_ebitda * target_metrics["ebitda"])
        out["enterprise_ev_ebitda"] = ev

    return out
