import math

from config.settings import INITIAL_BALANCE
from portfolio.account_manager import Position
from risk.risk_manager import (
    calculate_max_trade_risk,
    calculate_max_total_open_risk,
    calculate_open_risk,
    calculate_remaining_daily_budget,
)


def calculate_position_size(
    entry_price: float,
    stop_loss_price: float,
    account_balance: float,
    open_positions: list[Position] | None = None,
    daily_loss: float = 0.0,
    starting_balance: float = INITIAL_BALANCE,
) -> float:
    """
    Calculate the maximum quantity allowed by individual, combined open-risk,
    and remaining daily-risk limits.

    Daily-risk budget is based on starting_balance; per-trade and total
    open-risk limits are based on account_balance.

    This is a simplified simulation calculation, not a broker-ready
    forex lot-size calculation.
    """

    # Reject NaN and infinity before performing any calculations.
    inputs = {
        "Entry price": entry_price,
        "Stop-loss price": stop_loss_price,
        "Account balance": account_balance,
        "Daily loss": daily_loss,
        "Starting balance": starting_balance,
    }

    for name, value in inputs.items():
        if not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number.")

    # All core inputs must also be positive (daily loss can be zero).
    if entry_price <= 0:
        raise ValueError("Entry price must be greater than zero.")

    if stop_loss_price <= 0:
        raise ValueError("Stop-loss price must be greater than zero.")

    if account_balance <= 0:
        raise ValueError("Account balance must be greater than zero.")

    if daily_loss < 0:
        raise ValueError("Daily loss cannot be negative.")

    if starting_balance <= 0:
        raise ValueError("Starting balance must be greater than zero.")

    # The entry and stop-loss prices must be different.
    stop_distance = abs(entry_price - stop_loss_price)

    if stop_distance == 0:
        raise ValueError("Entry and stop-loss prices must be different.")

    positions = open_positions or []

    individual_risk_limit = calculate_max_trade_risk(account_balance)
    total_risk_limit = calculate_max_total_open_risk(account_balance)
    current_open_risk = calculate_open_risk(positions)

    remaining_open_risk = total_risk_limit - current_open_risk
    remaining_daily_risk = calculate_remaining_daily_budget(
        realized_daily_loss=daily_loss,
        open_positions=positions,
        starting_balance=starting_balance,
    )

    permitted_risk = min(
        individual_risk_limit,
        remaining_open_risk,
        remaining_daily_risk,
    )

    # Do not recommend a positive quantity if no risk budget remains.
    if permitted_risk <= 0.0:
        return 0.0

    # Candidate quantity from permitted risk and stop distance.
    quantity = permitted_risk / stop_distance

    # Post-calculation check using the same floating-point risk calculation
    # used by calculate_trade_risk (abs(entry-stop)*quantity).
    for _ in range(10000):
        if quantity <= 0.0:
            return 0.0
        calculated_risk = abs(entry_price - stop_loss_price) * quantity
        if calculated_risk <= permitted_risk:
            return quantity
        quantity = math.nextafter(quantity, 0.0)

    return 0.0
