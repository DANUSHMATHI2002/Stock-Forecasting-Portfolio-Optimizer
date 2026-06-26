"""
FastAPI for the stock forecasting platform.
Endpoints: forecast, portfolio, backtest summary, health.
API-key auth for production-readiness.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../src"))

from fastapi import FastAPI, HTTPException, Security, Depends
from fastapi.security.api_key import APIKeyHeader
from pydantic import BaseModel
from typing import Optional
import pandas as pd
from datetime import datetime, timedelta

from src.ingestion import download_ticker
from src.features import add_technical_indicators
from src.sentiment import get_mock_sentiment
from src.models import train_prophet, forecast_prophet
from src.portfolio import compute_optimal_portfolio, efficient_frontier_points
from src.backtest import walk_forward_backtest, compute_metrics

app = FastAPI(
    title="Stock Forecasting & Portfolio Optimizer API",
    version="1.0.0",
)

API_KEY_NAME = "X-API-Key"
API_KEY      = os.getenv("API_KEY", "dev-secret-key")
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=False)


async def verify_api_key(key: str = Security(api_key_header)):
    if key != API_KEY:
        raise HTTPException(status_code=403, detail="Invalid API key")
    return key


class ForecastRequest(BaseModel):
    ticker: str
    forecast_days: int = 30
    use_sentiment: bool = True


class PortfolioRequest(BaseModel):
    tickers: list[str]
    method: str = "max_sharpe"
    portfolio_value: float = 10_000.0


@app.get("/health")
def health():
    return {"status": "ok", "timestamp": datetime.utcnow().isoformat()}


@app.post("/forecast")
async def forecast(
    req: ForecastRequest,
    _: str = Depends(verify_api_key),
):
    try:
        raw = download_ticker(req.ticker, period="2y")
        raw = validate_ohlcv(raw)
        raw.set_index("date", inplace=True)
        df  = add_technical_indicators(raw)

        end   = df.index.max().strftime("%Y-%m-%d")
        start = (df.index.max() - timedelta(days=90)).strftime("%Y-%m-%d")

        sentiment = (
            get_mock_sentiment(req.ticker, start, end)
            if req.use_sentiment else None
        )

        prophet_model = train_prophet(df, sentiment)
        forecast_df   = forecast_prophet(
            prophet_model, periods=req.forecast_days, sentiment=sentiment
        )

        future_rows = forecast_df.tail(req.forecast_days)[
            ["ds", "yhat", "yhat_lower", "yhat_upper"]
        ]

        return {
            "ticker": req.ticker,
            "forecast_days": req.forecast_days,
            "predictions": future_rows.to_dict(orient="records"),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/portfolio/optimize")
async def optimize_portfolio(
    req: PortfolioRequest,
    _: str = Depends(verify_api_key),
):
    try:
        prices = {}
        for t in req.tickers:
            df = validate_ohlcv(download_ticker(t, period="1y"))
            df.set_index("date", inplace=True)
            prices[t] = df["close"]

        price_df = pd.DataFrame(prices).dropna()
        result = compute_optimal_portfolio(
            price_df,
            method=req.method,
            total_portfolio_value=req.portfolio_value,
        )
        result["frontier"] = efficient_frontier_points(price_df)[:10]
        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))