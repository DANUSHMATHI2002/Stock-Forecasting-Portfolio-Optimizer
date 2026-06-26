"""Unit tests for feature engineering and portfolio optimisation."""

import pytest
import pandas as pd
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../src"))

from features import add_technical_indicators, create_sequences
from portfolio import compute_optimal_portfolio, efficient_frontier_points


def _make_price_df(n=300, tickers=("AAPL", "MSFT", "GOOGL")):
    dates = pd.date_range("2022-01-01", periods=n, freq="B")
    data = {t: 100 + np.cumsum(np.random.randn(n) * 1.5) for t in tickers}
    return pd.DataFrame(data, index=dates)


def _make_ohlcv(n=300):
    dates = pd.date_range("2022-01-01", periods=n, freq="B")
    close = 100 + np.cumsum(np.random.randn(n) * 1.5)
    return pd.DataFrame({
        "open":   close * 0.99,
        "high":   close * 1.02,
        "low":    close * 0.98,
        "close":  close,
        "volume": np.random.randint(1_000_000, 5_000_000, n),
    }, index=dates)


def test_technical_indicators_columns():
    df = _make_ohlcv()
    result = add_technical_indicators(df)
    assert "rsi_14" in result.columns
    assert "macd" in result.columns
    assert "bb_upper" in result.columns
    assert "target_return" in result.columns


def test_no_nan_after_features():
    df = _make_ohlcv()
    result = add_technical_indicators(df)
    assert result.isnull().sum().sum() == 0


def test_create_sequences_shape():
    df = _make_ohlcv()
    df = add_technical_indicators(df)
    X, y, cols = create_sequences(df, seq_len=30)
    assert X.ndim == 3
    assert X.shape[1] == 30
    assert len(y) == len(X)


def test_portfolio_optimisation():
    prices = _make_price_df()
    result = compute_optimal_portfolio(prices, method="max_sharpe")
    assert "weights" in result
    assert abs(sum(result["weights"].values()) - 1.0) < 0.05
    assert "sharpe_ratio" in result


def test_efficient_frontier_points():
    prices = _make_price_df()
    pts = efficient_frontier_points(prices, n_points=10)
    assert len(pts) > 0
    assert "volatility" in pts[0]
    assert "expected_return" in pts[0]
