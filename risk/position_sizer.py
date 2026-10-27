import math
from portfolio.account_manager import Position
from risk.risk_manager import (
    calculate_max_trade_risk,
    calculate_max_total_open_risk,
    calculate_open_risk,
)


def calculate_position_size(
    entry_price: float,
    stop_loss_price: float,
    account_balance: float,
    open_positions: list[Position] | None = None,
) -> float:
    """
    Calculate the maximum quantity allowed by individual and combined
    open-risk limits.

    This is a simplified simulation calculation, not a broker-ready
    forex lot-size calculation.
    """

    # Reject NaN and infinity before performing any calculations.
    inputs = {
        "Entry price": entry_price,
        "Stop-loss price": stop_loss_price,
        "Account balance": account_balance,
    }

    for name, value in inputs.items():
        if not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number.")

    # All three inputs must also be positive.
    if entry_price <= 0:
        raise ValueError("Entry price must be greater than zero.")

    if stop_loss_price <= 0:
        raise ValueError("Stop-loss price must be greater than zero.")

    if account_balance <= 0:
        raise ValueError("Account balance must be greater than zero.")

    # The entry and stop-loss prices must be different.
    stop_distance = abs(entry_price - stop_loss_price)

    if stop_distance == 0:
        raise ValueError("Entry and stop-loss prices must be different.")

    # Calculate the maximum permitted risk for one new trade.
    individual_risk_limit = calculate_max_trade_risk(account_balance)

    # Calculate how much of the total open-risk allowance is already used.
    total_risk_limit = calculate_max_total_open_risk(account_balance)

    current_open_risk = calculate_open_risk(open_positions or [])

    remaining_open_risk = total_risk_limit - current_open_risk

    # Do not recommend a positive quantity if no risk budget remains.
    if remaining_open_risk <= 0:
        return 0.0

    # The trade must fit within BOTH risk limits.
    permitted_risk = min(
        individual_risk_limit,
        remaining_open_risk,
    )

    # Convert the permitted monetary risk into a quantity.
    quantity = permitted_risk / stop_distance

    return quantity