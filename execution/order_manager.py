from datetime import datetime, timezone
from itertools import count

from risk.risk_manager import can_open_trade


# Generate a unique ID for each simulated order.
_order_id_counter = count(1)

# Store simulated orders in memory while the program is running.
simulated_orders = []


def place_simulated_order(
    action: str,
    price: float,
    daily_loss: float,
    estimated_trade_risk: float,
) -> dict:
    """Validate, risk-check, and record a simulated trading order."""

    # Validate the order action.
    action = action.upper()

    if action not in ("BUY", "SELL"):
        raise ValueError("Action must be BUY or SELL.")

    # A valid order must have a positive price.
    if price <= 0:
        raise ValueError("Order price must be greater than zero.")

    # Ask the risk manager whether this order is acceptable.
    approved = can_open_trade(
        daily_loss=daily_loss,
        estimated_trade_risk=estimated_trade_risk,
    )

    # Create a record for the simulated order.
    order = {
        "order_id": next(_order_id_counter),
        "action": action,
        "price": price,
        "status": "SIMULATED" if approved else "REJECTED",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    # Store the order so other components can inspect it.
    simulated_orders.append(order)

    return order