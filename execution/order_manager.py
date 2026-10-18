from datetime import datetime, timezone
from itertools import count

from portfolio.account_manager import Account, open_position
from risk.risk_manager import can_open_trade
from config.settings import INITIAL_BALANCE

# Generate a unique ID for each simulated order.
_order_id_counter = count(1)

# Store simulated orders while the program is running.
simulated_orders = []

# EUR/USD pip size. Ten pips equals 0.0010.
PIP_SIZE = 0.0001
GRID_SPACING_PIPS = 10


def place_simulated_order(
    action: str,
    price: float,
    quantity: float,
    daily_loss: float,
    account: Account,
    starting_balance: float = INITIAL_BALANCE,
) -> dict:
    """Validate an order, check its risk, and simulate its execution."""

    action = action.upper()

    # Validate the proposed order before processing it.
    if action not in ("BUY", "SELL"):
        raise ValueError("Action must be BUY or SELL.")

    if price <= 0:
        raise ValueError("Order price must be greater than zero.")

    if quantity <= 0:
        raise ValueError("Quantity must be greater than zero.")

    # Calculate the stop-loss from the entry price and grid spacing.
    stop_distance = GRID_SPACING_PIPS * PIP_SIZE

    if action == "BUY":
        stop_loss_price = price - stop_distance
    else:
        stop_loss_price = price + stop_distance

    # Ask the risk manager to calculate the actual planned risk.
    approved = can_open_trade(
        daily_loss=daily_loss,
        entry_price=price,
        stop_loss_price=stop_loss_price,
        quantity=quantity,
        starting_balance=starting_balance,
        account_balance=account.balance,
        open_positions=account.open_positions,
    )

    position_id = None

    if approved:
        # Create an open position in the simulated account.
        position = open_position(
            account=account,
            action=action,
            entry_price=price,
            quantity=quantity,
            stop_loss_price=stop_loss_price,
        )

        position_id = position.position_id

    # Record whether the order was accepted or rejected.
    order = {
        "order_id": next(_order_id_counter),
        "action": action,
        "price": price,
        "quantity": quantity,
        "stop_loss": round(stop_loss_price, 5),
        "status": "SIMULATED" if approved else "REJECTED",
        "position_id": position_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    simulated_orders.append(order)

    return order