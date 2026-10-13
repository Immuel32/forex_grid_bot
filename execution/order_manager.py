from datetime import datetime, timezone
from itertools import count

from portfolio.account_manager import Account, open_position
from risk.risk_manager import can_open_trade


# Generate a unique ID for each simulated order.
_order_id_counter = count(1)

# Store simulated orders while the program is running.
simulated_orders = []


def place_simulated_order(
    action: str,
    price: float,
    quantity: float,
    daily_loss: float,
    estimated_trade_risk: float,
    account: Account,
) -> dict:
    """Validate an order, check risk, and simulate its execution."""

    action = action.upper()

    # Validate the proposed order before processing it.
    if action not in ("BUY", "SELL"):
        raise ValueError("Action must be BUY or SELL.")

    if price <= 0:
        raise ValueError("Order price must be greater than zero.")

    if quantity <= 0:
        raise ValueError("Quantity must be greater than zero.")

    # Ask the risk manager to evaluate the proposed trade.
    approved = can_open_trade(
        daily_loss=daily_loss,
        estimated_trade_risk=estimated_trade_risk,
        account_balance=account.balance,
    )

    position_id = None

    if approved:
        # Create an open position in the simulated account.
        position = open_position(
            account=account,
            action=action,
            entry_price=price,
            quantity=quantity,
        )

        position_id = position.position_id

    # Record whether the order was accepted or rejected.
    order = {
        "order_id": next(_order_id_counter),
        "action": action,
        "price": price,
        "quantity": quantity,
        "status": "SIMULATED" if approved else "REJECTED",
        "position_id": position_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    simulated_orders.append(order)

    return order