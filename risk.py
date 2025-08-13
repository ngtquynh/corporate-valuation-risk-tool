
from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Dict, Tuple, List
from valuation import DCFInputs, dcf_valuation

@dataclass
class MonteCarloSettings:
    sims: int = 10000
    growth_mu: float = 0.05
    growth_sigma: float = 0.03
    wacc_mu: float = 0.09
    wacc_sigma: float = 0.02
    exit_mu: float = 12.0
    exit_sigma: float = 2.5
    terminal_method: str = "gordon"  # or 'exit_multiple'
    terminal_g: float = 0.02

def run_monte_carlo(base_fcf: float, years: int, net_debt: float, shares_out: float, settings: MonteCarloSettings):
    rng = np.random.default_rng(42)
    growths = rng.normal(settings.growth_mu, settings.growth_sigma, settings.sims)
    waccs = np.clip(rng.normal(settings.wacc_mu, settings.wacc_sigma, settings.sims), 0.01, 0.5)
    exits = rng.normal(settings.exit_mu, settings.exit_sigma, settings.sims)

    vals = np.empty(settings.sims)
    for i in range(settings.sims):
        inp = DCFInputs(
            fcf0=base_fcf,
            growth_years=years,
            growth_rate=float(growths[i]),
            wacc=float(waccs[i]),
            terminal_method=settings.terminal_method,
            terminal_g=settings.terminal_g,
            exit_multiple=float(exits[i]),
            net_debt=net_debt,
            shares_out=shares_out
        )
        res = dcf_valuation(inp)
        vals[i] = res["equity_value"]
    return vals
