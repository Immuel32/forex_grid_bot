from config.settings import (
    INITIAL_BALANCE,
    MAX_DAILY_LOSS_PERCENT,
    MAX_RISK_PER_TRADE_PERCENT,
)


def calculate_max_daily_loss(
    starting_balance: float = INITIAL_BALANCE,
) -> float:
    """Calculate the maximum permitted daily loss in account currency."""

    if starting_balance <= 0:
        raise ValueError("Starting balance must be greater than zero.")

    if MAX_DAILY_LOSS_PERCENT < 0:
        raise ValueError("Maximum daily loss percentage cannot be negative.")

    return starting_balance * MAX_DAILY_LOSS_PERCENT / 100

def calculate_max_trade_risk(
    account_balance: float = INITIAL_BALANCE,
) -> float:
    """Calculate the maximum planned monetary risk for one trade."""

    if account_balance <= 0:
        raise ValueError("Account balance must be greater than zero.")

    if MAX_RISK_PER_TRADE_PERCENT < 0:
        raise ValueError("Maximum trade risk percentage cannot be negative.")

    return account_balance * MAX_RISK_PER_TRADE_PERCENT / 100

def calculate_trade_risk(
    entry_price: float,
    stop_loss_price: float,
    quantity: float,
) -> float:
    """Calculate the planned monetary loss if the stop-loss is reached."""

    if entry_price <= 0:
        raise ValueError("Entry price must be greater than zero.")

    if stop_loss_price <= 0:
        raise ValueError("Stop-loss price must be greater than zero.")

    if quantity <= 0:
        raise ValueError("Quantity must be greater than zero.")

    # EUR/USD price movement multiplied by EUR position size.
    return abs(entry_price - stop_loss_price) * quantity

def can_open_trade(
    daily_loss: float,
    entry_price: float,
    stop_loss_price: float,
    quantity: float,
    starting_balance: float = INITIAL_BALANCE,
    account_balance: float = INITIAL_BALANCE,
) -> bool:
    """Check whether a proposed trade satisfies the configured risk limits."""

    if daily_loss < 0:
        raise ValueError("Daily loss cannot be negative.")

    # Calculate the actual planned risk using the trade details.
    trade_risk = calculate_trade_risk(
        entry_price,
        stop_loss_price,
        quantity,
    )

    daily_loss_limit = calculate_max_daily_loss(starting_balance)
    trade_risk_limit = calculate_max_trade_risk(account_balance)

    # Reject new trades when the daily loss limit is reached.
    if daily_loss >= daily_loss_limit:
        return False

    # Reject trades whose planned loss exceeds the per-trade limit.
    if trade_risk > trade_risk_limit + 1e-9:
        return False

    return True