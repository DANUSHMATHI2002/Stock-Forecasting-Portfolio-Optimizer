"""
Live market data ingestion using yfinance.
Stores OHLCV to SQLite. Includes data validation.
"""

import yfinance as yf
import pandas as pd
import sqlalchemy as sa
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DB_PATH = "data/stocks.db"
Path("data").mkdir(exist_ok=True)

engine = sa.create_engine(f"sqlite:///{DB_PATH}")

DEFAULT_TICKERS = ["AAPL", "GOOGL", "MSFT", "AMZN", "META", "NVDA"]
DEFAULT_PERIOD = "2y"


def download_ticker(ticker: str, period: str = DEFAULT_PERIOD) -> pd.DataFrame:
    logger.info("Downloading %s (%s)", ticker, period)

    df = yf.download(
        ticker,
        period=period,
        auto_adjust=True,
        progress=False
    )

    if df is None or df.empty:
        raise ValueError(f"No data returned for {ticker}")

    # Fix MultiIndex columns (new yfinance versions)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Normalize column names
    df.columns = [str(c).lower() for c in df.columns]

    # Ensure required structure
    df = df.reset_index()

    # Standardize date column name
    if "date" not in df.columns:
        if "datetime" in df.columns:
            df.rename(columns={"datetime": "date"}, inplace=True)
        elif "index" in df.columns:
            df.rename(columns={"index": "date"}, inplace=True)

    df["ticker"] = ticker

    logger.info("Columns after processing: %s", list(df.columns))

    return df


def validate_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    required = ["open", "high", "low", "close", "volume"]

    logger.info("Validating columns: %s", list(df.columns))

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    before = len(df)

    df = df.dropna(subset=required)
    df = df[df["volume"] > 0]
    df = df[df["high"] >= df["low"]]

    logger.info("Validation: kept %d / %d rows", len(df), before)

    return df


def store_to_db(df: pd.DataFrame, table: str = "ohlcv"):
    df.to_sql(table, engine, if_exists="append", index=False)
    logger.info("Stored %d rows to table '%s'", len(df), table)


def load_ticker(ticker: str) -> pd.DataFrame:
    query = f"SELECT * FROM ohlcv WHERE ticker='{ticker}' ORDER BY date"
    df = pd.read_sql(query, engine, parse_dates=["date"])
    df.set_index("date", inplace=True)
    return df


def refresh_all(tickers: list = DEFAULT_TICKERS):
    for t in tickers:
        try:
            df = download_ticker(t)
            df = validate_ohlcv(df)
            store_to_db(df)
        except Exception as e:
            logger.error("Failed %s: %s", t, e)


if __name__ == "__main__":
    refresh_all()
    print("Data refresh complete.")