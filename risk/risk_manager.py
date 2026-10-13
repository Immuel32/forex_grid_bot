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


def can_open_trade(
    daily_loss: float,
    estimated_trade_risk: float,
    starting_balance: float = INITIAL_BALANCE,
    account_balance: float = INITIAL_BALANCE,
) -> bool:
    """Check whether a proposed trade satisfies the configured risk limits."""

    if daily_loss < 0:
        raise ValueError("Daily loss cannot be negative.")

    if estimated_trade_risk < 0:
        raise ValueError("Estimated trade risk cannot be negative.")

    daily_loss_limit = calculate_max_daily_loss(starting_balance)
    trade_risk_limit = calculate_max_trade_risk(account_balance)

    # Reject a trade if either configured risk limit has been reached.
    if daily_loss >= daily_loss_limit:
        return False

    if estimated_trade_risk > trade_risk_limit:
        return False

    return True