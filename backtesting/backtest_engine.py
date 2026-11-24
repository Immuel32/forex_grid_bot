import math
from decimal import Decimal, localcontext

from config.instrument import EURUSD_SPEC, InstrumentSpec, normalize_price, normalize_price_decimal
from config.quantity import QuantityMode
from portfolio.account_manager import (
    Account,
    close_broker_position,
    close_position,
    validate_account_quantity_mode,
)
from risk.monetary import MonetaryContext, validate_monetary_context

def _coerce_exit_reference_price(entry_price) -> Decimal:
    if isinstance(entry_price, bool):
        raise ValueError("Entry price must be a finite number greater than zero.")
    if isinstance(entry_price, Decimal):
        dec = entry_price
    elif isinstance(entry_price, (int, float)):
        if isinstance(entry_price, float) and not math.isfinite(entry_price):
            raise ValueError("Entry price must be a finite number greater than zero.")
        dec = Decimal(str(entry_price))
    else:
        raise ValueError("Entry price must be a finite number greater than zero.")
    if not dec.is_finite() or dec <= 0:
        raise ValueError("Entry price must be a finite number greater than zero.")
    return dec


def calculate_exit_prices(
    action: str,
    entry_price: float | Decimal,
    grid_spacing_pips: float,
    instrument: InstrumentSpec = EURUSD_SPEC,
) -> dict:
    """Calculate take-profit and stop-loss prices for a grid trade.

    `entry_price` is the BID grid reference for the level. For spread-aware
    broker positions, callers must pass `reference_entry_bid` (not rounded
    execution fill). This preserves BID-based grid semantics and avoids spread
    double-counting. Computed prices are intentionally normalized to the tick
    grid using ROUND_HALF_UP.
    """

    if action not in ("BUY", "SELL"):
        raise ValueError("Action must be BUY or SELL.")

    entry_dec = _coerce_exit_reference_price(entry_price)

    if not math.isfinite(grid_spacing_pips) or grid_spacing_pips <= 0:
        raise ValueError("Grid spacing must be a finite number greater than zero.")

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

    take_profit_dec = normalize_price_decimal(take_profit, instrument)
    stop_loss_dec = normalize_price_decimal(stop_loss, instrument)

    if take_profit_dec <= 0 or stop_loss_dec <= 0:
        raise ValueError("Exit prices must be greater than zero.")

    return {
        "take_profit": float(take_profit_dec),
        "stop_loss": float(stop_loss_dec),
    }

def _validate_trigger_price(
    value,
    field_name: str,
    *,
    legacy_message: str | None = None,
) -> float:
    error_message = legacy_message or f"{field_name} must be a finite number greater than zero."
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError(error_message)
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(error_message)
        numeric = float(value)
    else:
        if not math.isfinite(value):
            raise ValueError(error_message)
        numeric = float(value)
    if numeric <= 0:
        raise ValueError(error_message)
    return numeric


def _validate_candle_open_price(value) -> tuple[Decimal, float]:
    """Validate optional candle open as finite positive.

    Returns (Decimal representation for deterministic comparisons, float for
    backward-compatible trigger/record fields). The Decimal preserves the exact
    observed opening price when the caller provides a Decimal; for float/int it
    uses Decimal(str(value)) to avoid binary float artifacts in comparisons.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError("Candle open must be a finite number greater than zero.")
    if isinstance(value, Decimal):
        dec = value
    else:
        if not math.isfinite(value):
            raise ValueError("Candle open must be a finite number greater than zero.")
        dec = Decimal(str(value))
    if not dec.is_finite() or dec <= 0:
        raise ValueError("Candle open must be a finite number greater than zero.")
    return dec, float(dec)


def _select_gap_aware_fill_price(
    *,
    action: str,
    reason: str,
    trigger_price: float,
    candle_open,
) -> float | Decimal:
    """Select broker-aware gap fill using BID candle open.

    candle_open is a BID price. For SELL exits, the returned value is the BID
    reference fill price; spread-aware monetary logic converts it to effective
    ASK exactly once. When candle_open is not provided, preserves configured
    trigger-price fill.
    """
    if candle_open is None:
        return trigger_price

    open_dec, open_float = _validate_candle_open_price(candle_open)
    trigger_dec = Decimal(str(trigger_price))

    # Equality at boundary is deterministic and returns the same trigger/open
    # price. No silent tick normalization/rounding.
    if reason == "STOP_LOSS":
        if action == "BUY" and open_dec <= trigger_dec:
            return candle_open if isinstance(candle_open, Decimal) else open_float
        if action == "SELL" and open_dec >= trigger_dec:
            return candle_open if isinstance(candle_open, Decimal) else open_float
    elif reason == "TAKE_PROFIT":
        if action == "BUY" and open_dec >= trigger_dec:
            return candle_open if isinstance(candle_open, Decimal) else open_float
        if action == "SELL" and open_dec <= trigger_dec:
            return candle_open if isinstance(candle_open, Decimal) else open_float

    return trigger_price


def _evaluate_exit_trigger(
    action: str,
    take_profit,
    stop_loss,
    candle_high,
    candle_low,
    *,
    candle_open=None,
    legacy_price_message: str | None = None,
) -> dict | None:
    if action not in ("BUY", "SELL"):
        raise ValueError("Action must be BUY or SELL.")

    candle_high_f = _validate_trigger_price(
        candle_high, "Candle high", legacy_message=legacy_price_message
    )
    candle_low_f = _validate_trigger_price(
        candle_low, "Candle low", legacy_message=legacy_price_message
    )
    if candle_low_f > candle_high_f:
        raise ValueError("Candle low cannot exceed candle high.")

    tp_f = (
        _validate_trigger_price(take_profit, "Take-profit", legacy_message=legacy_price_message)
        if take_profit is not None
        else None
    )
    sl_f = (
        _validate_trigger_price(stop_loss, "Stop-loss", legacy_message=legacy_price_message)
        if stop_loss is not None
        else None
    )

    if tp_f is None and sl_f is None:
        raise ValueError("At least one of take_profit or stop_loss must be provided.")

    if action == "BUY":
        hit_take_profit = tp_f is not None and candle_high_f >= tp_f
        hit_stop_loss = sl_f is not None and candle_low_f <= sl_f
    else:
        hit_take_profit = tp_f is not None and candle_low_f <= tp_f
        hit_stop_loss = sl_f is not None and candle_high_f >= sl_f

    # Conservative OHLC assumption: if both levels are touched in the same candle,
    # assume stop-loss triggers first. Gap-aware fills use BID candle open when
    # provided; otherwise configured trigger-level fill is preserved.
    if hit_stop_loss:
        exit_price = _select_gap_aware_fill_price(
            action=action,
            reason="STOP_LOSS",
            trigger_price=sl_f,
            candle_open=candle_open,
        )
        return {"exit_price": exit_price, "reason": "STOP_LOSS"}

    if hit_take_profit:
        exit_price = _select_gap_aware_fill_price(
            action=action,
            reason="TAKE_PROFIT",
            trigger_price=tp_f,
            candle_open=candle_open,
        )
        return {"exit_price": exit_price, "reason": "TAKE_PROFIT"}

    return None


def check_exit_trigger(
    action: str,
    take_profit: float,
    stop_loss: float,
    candle_high: float,
    candle_low: float,
    candle_open=None,
) -> dict | None:
    """Check whether a candle triggers a position's exit."""
    # Preserve legacy public validation messages for invalid price inputs.
    # candle_open is optional and additive; when omitted, trigger-price fill is preserved.
    return _evaluate_exit_trigger(
        action,
        take_profit,
        stop_loss,
        candle_high,
        candle_low,
        candle_open=candle_open,
        legacy_price_message="Prices must be greater than zero.",
    )

def manage_position_exit(
    account: Account,
    position_id: int,
    take_profit: float,
    stop_loss: float,
    candle_high: float,
    candle_low: float,
    candle_open=None,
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
        candle_open=candle_open,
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


def manage_broker_position_exit(
    account: Account,
    position_id: int,
    take_profit,
    candle_high,
    candle_low,
    ctx: MonetaryContext,
    candle_open=None,
) -> dict | None:
    """Close a broker-lot position if its TP/SL is reached on the candle.

    Uses canonical broker volume_lots via close_broker_position(). Stop-loss is
    read from position.stop_loss_price; no separate SL argument is accepted.
    TP is optional. SL-only and TP-only exits are supported; if both are
    missing, the call is rejected. Optional candle_open (BID) enables
    broker-aware gap-fill selection; when omitted, configured trigger-level
    fills are preserved for backward compatibility.
    """
    if not isinstance(account, Account):
        raise ValueError("Account must be an Account.")

    ctx = validate_monetary_context(ctx)
    if ctx.mode is not QuantityMode.BROKER_LOTS_MT5:
        raise ValueError("BROKER_LOTS_MT5 MonetaryContext is required.")

    # Explicit pre-check: do not allow validate_account_quantity_mode() to establish
    # an unset mode as a side effect in this broker exit manager.
    account_mode_before = getattr(account, "quantity_mode", None)
    if account_mode_before is not QuantityMode.BROKER_LOTS_MT5:
        raise ValueError("Account must be an established BROKER_LOTS_MT5 account.")

    # Validate complete account broker mode/position state before trigger evaluation.
    account_mode = validate_account_quantity_mode(account)
    if account_mode is not QuantityMode.BROKER_LOTS_MT5:
        raise ValueError("Account must be an established BROKER_LOTS_MT5 account.")

    position = next(
        (
            item
            for item in account.open_positions
            if getattr(item, "position_id", None) == position_id
        ),
        None,
    )

    if position is None:
        raise ValueError("Position not found.")

    position_mode = getattr(position, "quantity_mode", None)
    if position_mode is not QuantityMode.BROKER_LOTS_MT5:
        raise ValueError("Position must be a BROKER_LOTS_MT5 broker position.")

    stop_loss = getattr(position, "stop_loss_price", None)
    if take_profit is None and stop_loss is None:
        raise ValueError("At least one of take_profit or stop_loss must be provided.")

    trigger = _evaluate_exit_trigger(
        action=position.action,
        take_profit=take_profit,
        stop_loss=stop_loss,
        candle_high=candle_high,
        candle_low=candle_low,
        candle_open=candle_open,
    )

    if trigger is None:
        return None

    pnl_money = close_broker_position(
        account=account,
        position_id=position_id,
        exit_price=trigger["exit_price"],
        ctx=ctx,
    )

    return {
        "position_id": position_id,
        "exit_price": trigger["exit_price"],
        "reason": trigger["reason"],
        "pnl_money": pnl_money,
    }