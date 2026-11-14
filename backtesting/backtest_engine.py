import math
from decimal import Decimal, localcontext

from config.instrument import EURUSD_SPEC, InstrumentSpec, normalize_price
from portfolio.account_manager import Account, close_position

def calculate_exit_prices(
    action: str,
    entry_price: float,
    grid_spacing_pips: float,
    instrument: InstrumentSpec = EURUSD_SPEC,
) -> dict:
    """Calculate take-profit and stop-loss prices for a grid trade."""

    if action not in ("BUY", "SELL"):
        raise ValueError("Action must be BUY or SELL.")

    if not math.isfinite(entry_price) or entry_price <= 0:
        raise ValueError("Entry price must be a finite number greater than zero.")

    if not math.isfinite(grid_spacing_pips) or grid_spacing_pips <= 0:
        raise ValueError("Grid spacing must be a finite number greater than zero.")

    entry_dec = Decimal(str(entry_price))
    pips_dec = Decimal(str(grid_spacing_pips))

    with localcontext() as ctx:
        ctx.prec = 28
        spacing = pips_dec * instrument.pip_size

        if action == "BUY":
            take_profit = entry_dec + spacing
            stop_loss = entry_dec - spacing
        else:
            take_profit = entry_dec - spacing
            stop_loss = entry_dec + spacing

    take_profit = normalize_price(take_profit, instrument)
    stop_loss = normalize_price(stop_loss, instrument)

    if take_profit <= 0 or stop_loss <= 0:
        raise ValueError("Exit prices must be greater than zero.")

    return {
        "take_profit": take_profit,
        "stop_loss": stop_loss,
    }

def check_exit_trigger(
    action: str,
    take_profit: float,
    stop_loss: float,
    candle_high: float,
    candle_low: float,
) -> dict | None:
    """Check whether a candle triggers a position's exit."""

    if action not in ("BUY", "SELL"):
        raise ValueError("Action must be BUY or SELL.")

    if min(take_profit, stop_loss, candle_high, candle_low) <= 0:
        raise ValueError("Prices must be greater than zero.")

    if candle_low > candle_high:
        raise ValueError("Candle low cannot exceed candle high.")

    # Determine whether the candle reached either exit price.
    hit_take_profit = candle_high >= take_profit if action == "BUY" else candle_low <= take_profit
    hit_stop_loss = candle_low <= stop_loss if action == "BUY" else candle_high >= stop_loss

    # If both are touched, use the conservative stop-loss assumption.
    if hit_stop_loss:
        return {"exit_price": stop_loss, "reason": "STOP_LOSS"}

    if hit_take_profit:
        return {"exit_price": take_profit, "reason": "TAKE_PROFIT"}

    return None

def manage_position_exit(
    account: Account,
    position_id: int,
    take_profit: float,
    stop_loss: float,
    candle_high: float,
    candle_low: float,
) -> dict | None:
    """Close a position if its take-profit or stop-loss is reached."""

    # Find the position we need to manage.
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

    # Check whether the candle reached an exit level.
    trigger = check_exit_trigger(
        action=position.action,
        take_profit=take_profit,
        stop_loss=stop_loss,
        candle_high=candle_high,
        candle_low=candle_low,
    )

    if trigger is None:
        return None

    # Close the position and update the account balance.
    pnl = close_position(
        account=account,
        position_id=position_id,
        current_price=trigger["exit_price"],
    )

    return {
        "position_id": position_id,
        "exit_price": trigger["exit_price"],
        "reason": trigger["reason"],
        "pnl": pnl,
    }