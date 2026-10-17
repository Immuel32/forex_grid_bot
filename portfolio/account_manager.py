from dataclasses import dataclass, field

from config.settings import INITIAL_BALANCE


@dataclass
class Position:
    """Represent one simulated EUR/USD trading position."""

    position_id: int
    action: str
    entry_price: float
    quantity: float
    stop_loss_price: float | None = None


@dataclass
class Account:
    """Track the balance and positions of a simulated trading account."""

    balance: float = INITIAL_BALANCE
    open_positions: list[Position] = field(default_factory=list)
    closed_positions: list[dict] = field(default_factory=list)
    next_position_id: int = 1


def create_account(initial_balance: float = INITIAL_BALANCE) -> Account:
    """Create an account with a validated starting balance."""

    if initial_balance <= 0:
        raise ValueError("Initial balance must be greater than zero.")

    return Account(balance=initial_balance)


def open_position(
    account: Account,
    action: str,
    entry_price: float,
    quantity: float,
    stop_loss_price: float | None = None,
) -> Position:
    """Record a validated simulated position in the account."""

    action = action.upper()

    if action not in ("BUY", "SELL"):
        raise ValueError("Action must be BUY or SELL.")

    if entry_price <= 0:
        raise ValueError("Entry price must be greater than zero.")

    if quantity <= 0:
        raise ValueError("Quantity must be greater than zero.")

    if stop_loss_price is not None:
        if stop_loss_price <= 0:
            raise ValueError("Stop-loss price must be greater than zero.")

        if action == "BUY" and stop_loss_price >= entry_price:
            raise ValueError("BUY stop-loss must be below the entry price.")

        if action == "SELL" and stop_loss_price <= entry_price:
            raise ValueError("SELL stop-loss must be above the entry price.")

    position = Position(
        position_id=account.next_position_id,
        action=action,
        entry_price=entry_price,
        quantity=quantity,
        stop_loss_price=stop_loss_price,
    )

    account.open_positions.append(position)
    account.next_position_id += 1

    return position

def calculate_position_pnl(
    position: Position,
    current_price: float,
) -> float:
    """Calculate simplified unrealized P&L for a EUR/USD position."""

    if current_price <= 0:
        raise ValueError("Current price must be greater than zero.")

    # This simplified model treats quantity as EUR units.
    price_change = current_price - position.entry_price

    if position.action == "SELL":
        price_change = -price_change

    return price_change * position.quantity


def calculate_unrealized_pnl(
    account: Account,
    current_price: float,
) -> float:
    """Calculate the combined unrealized P&L of open positions."""

    return sum(
        calculate_position_pnl(position, current_price)
        for position in account.open_positions
    )

def calculate_equity(
    account: Account,
    current_price: float,
) -> float:
    """Calculate account equity, including open-position P&L."""

    return account.balance + calculate_unrealized_pnl(
        account,
        current_price,
    )

def close_position(
    account: Account,
    position_id: int,
    current_price: float,
) -> float:
    """Close a simulated position and update the account balance."""

    if current_price <= 0:
        raise ValueError("Current price must be greater than zero.")

    position = next(
        (
            item
            for item in account.open_positions
            if item.position_id == position_id
        ),
        None,
    )

    if position is None:
        raise ValueError("Position not found.")

    # Calculate the final P&L before removing the open position.
    pnl = calculate_position_pnl(position, current_price)

    account.balance += pnl
    account.open_positions.remove(position)

    account.closed_positions.append({
        "position_id": position.position_id,
        "action": position.action,
        "entry_price": position.entry_price,
        "exit_price": current_price,
        "quantity": position.quantity,
        "pnl": pnl,
    })

    return pnl
    