"""
Walk-forward backtesting engine.
"""

import numpy as np
import pandas as pd
from typing import Callable


def walk_forward_backtest(
    df: pd.DataFrame,
    predict_fn: Callable,
    initial_window: int = 252,
    step: int = 21,
    transaction_cost: float = 0.001,
) -> pd.DataFrame:
    results = []

    for start in range(initial_window, len(df) - step, step):
        train_df = df.iloc[:start]
        test_df  = df.iloc[start: start + step]

        try:
            signals = predict_fn(train_df, test_df)
        except Exception:
            signals = np.ones(len(test_df))

        market_returns   = test_df["close"].pct_change().fillna(0).values
        strategy_returns = signals * market_returns - transaction_cost * np.abs(
            np.diff(signals, prepend=signals[0])
        )

        for i, (mr, sr) in enumerate(zip(market_returns, strategy_returns)):
            results.append({"date": test_df.index[i],
                            "market_return": mr, "strategy_return": sr})

    res_df = pd.DataFrame(results).set_index("date")
    res_df["cumulative_market"]   = (1 + res_df["market_return"]).cumprod()
    res_df["cumulative_strategy"] = (1 + res_df["strategy_return"]).cumprod()
    return res_df


def compute_metrics(backtest_df: pd.DataFrame) -> dict:
    strat  = backtest_df["strategy_return"]
    market = backtest_df["market_return"]

    sharpe = float(np.sqrt(252) * strat.mean() / (strat.std() + 1e-9))
    cumulative  = (1 + strat).cumprod()
    rolling_max = cumulative.cummax()
    max_dd      = float(((cumulative - rolling_max) / rolling_max).min())
    total_return  = float(cumulative.iloc[-1] - 1)
    market_return = float((1 + market).cumprod().iloc[-1] - 1)

    return {
        "sharpe_ratio": round(sharpe, 3),
        "max_drawdown": round(max_dd, 4),
        "total_return": round(total_return, 4),
        "market_return": round(market_return, 4),
        "alpha": round(total_return - market_return, 4),
    }
