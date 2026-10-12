import pandas as pd


def get_latest_price(data: pd.DataFrame) -> float:
    """Return the latest candle's closing price."""
    return float(data.iloc[-1]["close"])


def analyze_market_trend(data: pd.DataFrame) -> str:
    """Classify the recent price movement as upward, downward, or sideways."""

    # We need at least two candles to compare prices.
    if len(data) < 2:
        return "Insufficient data"

    first_price = data.iloc[0]["close"]
    latest_price = data.iloc[-1]["close"]

    if latest_price > first_price:
        return "Upward"
    elif latest_price < first_price:
        return "Downward"
    else:
        return "Sideways"


def get_price_change(data: pd.DataFrame) -> float:
    """Calculate the price change between the first and latest candles."""
    if len(data) < 2:
        return 0.0

    first_price = data.iloc[0]["close"]
    latest_price = data.iloc[-1]["close"]

    return float(latest_price - first_price)