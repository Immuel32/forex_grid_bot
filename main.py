from config.settings import SYMBOL, INITIAL_BALANCE, TRADING_MODE
from market.data_service import load_market_data
from market.market_analyzer import (
    get_latest_price,
    analyze_market_trend,
    get_price_change,
)


def main():
    """Load market data and display a basic market analysis."""

    print("Forex Grid Trading Bot")
    print("-" * 30)
    print(f"Trading symbol: {SYMBOL}")
    print(f"Initial balance: ${INITIAL_BALANCE:.2f}")
    print(f"Trading mode: {TRADING_MODE}")

    # Load and validate historical market data.
    data = load_market_data("data/eurusd_sample.csv")

    # Ask the market analyzer to examine the data.
    latest_price = get_latest_price(data)
    market_trend = analyze_market_trend(data)
    price_change = get_price_change(data)

    print("\nMarket Analysis")
    print("-" * 30)
    print(f"Candles analyzed: {len(data)}")
    print(f"Latest closing price: {latest_price:.5f}")
    print(f"Overall price movement: {market_trend}")
    print(f"Price change: {price_change:+.5f}")


if __name__ == "__main__":
    main()