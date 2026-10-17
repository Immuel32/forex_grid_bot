# Basic settings for the Forex Grid Trading Bot.

SYMBOL = "EURUSD"

INITIAL_BALANCE = 10.00

# These are initial testing limits, not proof that a trade is safe.
MAX_DAILY_LOSS_PERCENT = 1.0
MAX_RISK_PER_TRADE_PERCENT = 0.5
# Maximum combined planned risk across all open positions.
MAX_TOTAL_OPEN_RISK_PERCENT = 1.0

# Live order execution must remain disabled during development.
LIVE_TRADING_ENABLED = False

# Begin by analysing market data without submitting orders.
TRADING_MODE = "simulation"