"""
Portfolio optimisation using PyPortfolioOpt.
"""

import pandas as pd
import numpy as np
from pypfopt import EfficientFrontier, expected_returns, risk_models
from pypfopt.discrete_allocation import DiscreteAllocation, get_latest_prices


def compute_optimal_portfolio(
    prices: pd.DataFrame,
    method: str = "max_sharpe",
    risk_free_rate: float = 0.04,
    total_portfolio_value: float = 10_000,
) -> dict:
    mu = expected_returns.mean_historical_return(prices)
    S  = risk_models.sample_cov(prices)
    ef = EfficientFrontier(mu, S)

    if method == "max_sharpe":
        ef.max_sharpe(risk_free_rate=risk_free_rate)
    elif method == "min_volatility":
        ef.min_volatility()
    elif method == "efficient_risk":
        target_vol = float(np.sqrt(np.diag(S)).mean())
        ef.efficient_risk(target_vol)
    else:
        raise ValueError(f"Unknown method: {method}")

    weights = ef.clean_weights()
    perf = ef.portfolio_performance(verbose=False, risk_free_rate=risk_free_rate)

    latest_prices = get_latest_prices(prices)
    da = DiscreteAllocation(weights, latest_prices, total_portfolio_value=total_portfolio_value)
    allocation, leftover = da.greedy_portfolio()

    return {
        "weights": {k: round(v, 4) for k, v in weights.items() if v > 0.001},
        "allocation_shares": allocation,
        "leftover_cash": round(leftover, 2),
        "expected_annual_return": round(perf[0], 4),
        "annual_volatility": round(perf[1], 4),
        "sharpe_ratio": round(perf[2], 4),
    }


def efficient_frontier_points(prices: pd.DataFrame, n_points: int = 50) -> list:
    mu = expected_returns.mean_historical_return(prices)
    S  = risk_models.sample_cov(prices)
    target_returns = np.linspace(float(mu.min()), float(mu.max()), n_points)
    frontier = []
    for r in target_returns:
        try:
            ef = EfficientFrontier(mu, S)
            ef.efficient_return(target_return=r)
            _, vol, _ = ef.portfolio_performance(verbose=False)
            frontier.append({"volatility": round(vol, 4), "expected_return": round(r, 4)})
        except Exception:
            continue
    return frontier
