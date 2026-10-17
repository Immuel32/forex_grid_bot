from config.settings import (
    INITIAL_BALANCE,
    MAX_DAILY_LOSS_PERCENT,
    MAX_RISK_PER_TRADE_PERCENT,
    MAX_TOTAL_OPEN_RISK_PERCENT,
)
from portfolio.account_manager import Position


def calculate_max_daily_loss(
    starting_balance: float = INITIAL_BALANCE,
) -> float:
    """Calculate the maximum permitted daily loss."""

    if starting_balance <= 0:
        raise ValueError("Starting balance must be greater than zero.")

    if MAX_DAILY_LOSS_PERCENT < 0:
        raise ValueError("Maximum daily loss percentage cannot be negative.")

    return starting_balance * MAX_DAILY_LOSS_PERCENT / 100


def calculate_max_trade_risk(
    account_balance: float = INITIAL_BALANCE,
) -> float:
    """Calculate the maximum planned risk for one trade."""

    if account_balance <= 0:
        raise ValueError("Account balance must be greater than zero.")

    if MAX_RISK_PER_TRADE_PERCENT < 0:
        raise ValueError("Maximum trade risk percentage cannot be negative.")

    return account_balance * MAX_RISK_PER_TRADE_PERCENT / 100


def calculate_max_total_open_risk(
    account_balance: float = INITIAL_BALANCE,
) -> float:
    """Calculate the maximum planned risk across open positions."""

    if account_balance <= 0:
        raise ValueError("Account balance must be greater than zero.")

    if MAX_TOTAL_OPEN_RISK_PERCENT < 0:
        raise ValueError("Maximum total open risk percentage cannot be negative.")

    return account_balance * MAX_TOTAL_OPEN_RISK_PERCENT / 100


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

    return abs(entry_price - stop_loss_price) * quantity


def calculate_open_risk(positions: list[Position]) -> float:
    """Calculate the combined planned risk of existing open positions."""

    total_risk = 0.0

    for position in positions:
        # Never assume an unknown stop-loss means zero risk.
        if position.stop_loss_price is None:
            raise ValueError(
                f"Position {position.position_id} has no recorded stop-loss."
            )

        total_risk += calculate_trade_risk(
            entry_price=position.entry_price,
            stop_loss_price=position.stop_loss_price,
            quantity=position.quantity,
        )

    return total_risk


def can_open_trade(
    daily_loss: float,
    entry_price: float,
    stop_loss_price: float,
    quantity: float,
    starting_balance: float = INITIAL_BALANCE,
    account_balance: float = INITIAL_BALANCE,
    open_positions: list[Position] | None = None,
) -> bool:
    """Check daily, individual-trade, and combined open-risk limits."""

    if daily_loss < 0:
        raise ValueError("Daily loss cannot be negative.")

    # Calculate the risk of the proposed trade.
    trade_risk = calculate_trade_risk(
        entry_price,
        stop_loss_price,
        quantity,
    )

    # Enforce the daily loss and individual trade limits.
    if daily_loss >= calculate_max_daily_loss(starting_balance):
        return False

    if trade_risk > calculate_max_trade_risk(account_balance) + 1e-9:
        return False

    # Check the combined risk of existing and proposed positions.
    current_open_risk = calculate_open_risk(open_positions or [])
    projected_open_risk = current_open_risk + trade_risk
    total_risk_limit = calculate_max_total_open_risk(account_balance)

    if projected_open_risk > total_risk_limit + 1e-9:
        return False

    return True