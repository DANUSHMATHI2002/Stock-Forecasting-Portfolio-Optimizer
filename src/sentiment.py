"""
NLP sentiment scoring using FinBERT.
"""

import pandas as pd
import numpy as np
from transformers import pipeline
import logging

logger = logging.getLogger(__name__)

_finbert = None


def get_finbert():
    global _finbert
    if _finbert is None:
        logger.info("Loading FinBERT model (first load may take ~30s)...")
        _finbert = pipeline(
            "text-classification",
            model="ProsusAI/finbert",
            return_all_scores=True,
            device=-1,
        )
    return _finbert


def score_headlines(headlines: list) -> list:
    pipe = get_finbert()
    results = []
    for text in headlines:
        scores = {d["label"]: d["score"] for d in pipe(text[:512])[0]}
        compound = scores.get("positive", 0) - scores.get("negative", 0)
        results.append({
            "text": text,
            "positive": round(scores.get("positive", 0), 4),
            "negative": round(scores.get("negative", 0), 4),
            "neutral":  round(scores.get("neutral", 0), 4),
            "compound_score": round(compound, 4),
        })
    return results


def build_daily_sentiment_index(scored_headlines: list, dates: list) -> pd.Series:
    if len(scored_headlines) != len(dates):
        raise ValueError("headlines and dates must have the same length")
    df = pd.DataFrame(scored_headlines)
    df["date"] = pd.to_datetime(dates)
    daily = df.groupby("date")["compound_score"].mean()
    return daily


def get_mock_sentiment(ticker: str, start: str, end: str) -> pd.Series:
    """Placeholder: returns synthetic sentiment for demonstration."""
    idx = pd.date_range(start=start, end=end, freq="B")
    np.random.seed(abs(hash(ticker)) % 2**32)
    sentiment = pd.Series(
        np.random.normal(0.05, 0.2, len(idx)),
        index=idx,
        name="sentiment",
    ).clip(-1, 1)
    return sentiment
