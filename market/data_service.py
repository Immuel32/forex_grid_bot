from pathlib import Path

import pandas as pd


def load_market_data(file_path: str) -> pd.DataFrame:
    """Load historical price data from a CSV file."""

    path = Path(file_path)

    # Check that the file exists before attempting to read it.
    if not path.is_file():
        raise FileNotFoundError(f"Market data file not found: {path}")

    data = pd.read_csv(path)

    # Normalise column names so that Open and open are treated alike.
    data.columns = [column.strip().lower() for column in data.columns]

    required_columns = [
        "time",
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]

    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Convert prices and volume to numeric values.
    for column in ["open", "high", "low", "close", "volume"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    # Reject rows containing missing or invalid numeric values.
    if data[required_columns].isna().any().any():
        raise ValueError("Market data contains missing or invalid values.")

    # Prices must be positive, and volume cannot be negative.
    if (data[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("Prices must be greater than zero.")

    if (data["volume"] < 0).any():
        raise ValueError("Volume cannot be negative.")

    # Check that each candle's high and low are consistent with its prices.
    if (
        (data["high"] < data[["open", "close"]].max(axis=1))
        | (data["low"] > data[["open", "close"]].min(axis=1))
        | (data["high"] < data["low"])
    ).any():
        raise ValueError("Market data contains inconsistent candles.")

    # Convert timestamps to datetime values.
    data["time"] = pd.to_datetime(data["time"], errors="coerce", utc=True)

    if data["time"].isna().any():
        raise ValueError("Market data contains invalid timestamps.")

    # Sort candles chronologically.
    data = data.sort_values("time").reset_index(drop=True)

    # Duplicate timestamps can make historical analysis unreliable.
    if data["time"].duplicated().any():
        raise ValueError("Market data contains duplicate timestamps.")

    return data