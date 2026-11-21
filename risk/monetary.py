from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal, localcontext
from typing import Any

from config.broker_spec import BrokerSymbolSpec
from config.quantity import QuantityMode


@dataclass(frozen=True)
class MonetaryContext:
    mode: QuantityMode
    broker_spec: BrokerSymbolSpec | None = None


def _to_decimal(value: Any, field_name: str) -> Decimal:
    """Convert numeric input to Decimal; reject bool, non-finite, and invalid types."""
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a finite number.")
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{field_name} must be a finite number.")
        dec = Decimal(str(value))
    else:
        try:
            dec = Decimal(str(value))
        except Exception as exc:
            raise ValueError(f"{field_name} must be a finite number.") from exc

    if not dec.is_finite():
        raise ValueError(f"{field_name} must be a finite number.")
    return dec


def _validate_price(value: Any, field_name: str) -> Decimal:
    dec = _to_decimal(value, field_name)
    if dec <= 0:
        raise ValueError(f"{field_name} must be greater than zero.")
    return dec


def _validate_quantity(value: Any, field_name: str = "quantity") -> Decimal:
    dec = _to_decimal(value, field_name)
    if dec <= 0:
        raise ValueError(f"{field_name} must be greater than zero.")
    return dec


def validate_monetary_context(ctx: MonetaryContext) -> MonetaryContext:
    """Validate monetary context for the selected quantity mode.

    Legacy mode preserves existing semantics and does not require a broker spec.
    Broker-lots mode requires a valid BrokerSymbolSpec.
    """
    if not isinstance(ctx, MonetaryContext):
        raise ValueError("Monetary context must be a MonetaryContext.")

    if not isinstance(ctx.mode, QuantityMode):
        raise ValueError("Quantity mode must be a valid QuantityMode.")

    if ctx.mode is QuantityMode.LEGACY_BASE_UNITS:
        return ctx

    if ctx.mode is QuantityMode.BROKER_LOTS_MT5:
        if ctx.broker_spec is None:
            raise ValueError("broker_spec is required for BROKER_LOTS_MT5 mode.")
        if not isinstance(ctx.broker_spec, BrokerSymbolSpec):
            raise ValueError("broker_spec must be a BrokerSymbolSpec.")
        # BrokerSymbolSpec validates its own fields on construction; ensure
        # contract size is present/positive as a defensive guard.
        if ctx.broker_spec.contract_size <= 0:
            raise ValueError("contract_size must be greater than zero.")
        return ctx

    raise ValueError("Unsupported quantity mode.")


def _directional_price_delta(action: str, entry_price: Decimal, exit_price: Decimal) -> Decimal:
    action_norm = action.upper()
    if action_norm == "BUY":
        return exit_price - entry_price
    if action_norm == "SELL":
        return entry_price - exit_price
    raise ValueError("Action must be BUY or SELL.")


def calculate_pnl_money(
    action: str,
    entry_price: Any,
    exit_price: Any,
    quantity: Any,
    ctx: MonetaryContext,
) -> Decimal:
    """Calculate monetary P&L using an explicit quantity/money mode.

    LEGACY_BASE_UNITS:
        P&L = directional price movement * base-unit quantity

    BROKER_LOTS_MT5:
        P&L = directional price movement * lots * contract_size

    For verified EURUSDm (profit USD, account USD), the result is USD.
    """
    ctx = validate_monetary_context(ctx)
    entry_dec = _validate_price(entry_price, "entry_price")
    exit_dec = _validate_price(exit_price, "exit_price")
    qty_dec = _validate_quantity(quantity, "quantity")

    with localcontext() as decimal_ctx:
        decimal_ctx.prec = 28
        price_delta = _directional_price_delta(action, entry_dec, exit_dec)

        if ctx.mode is QuantityMode.LEGACY_BASE_UNITS:
            return price_delta * qty_dec

        # BROKER_LOTS_MT5
        assert ctx.broker_spec is not None
        contract_size = _to_decimal(ctx.broker_spec.contract_size, "contract_size")
        if contract_size <= 0:
            raise ValueError("contract_size must be greater than zero.")
        return price_delta * qty_dec * contract_size


def calculate_trade_risk_money(
    entry_price: Any,
    stop_loss_price: Any,
    quantity: Any,
    ctx: MonetaryContext,
) -> Decimal:
    """Calculate monetary trade risk using an explicit quantity/money mode.

    LEGACY_BASE_UNITS:
        Trade risk = abs(entry-stop distance) * base-unit quantity

    BROKER_LOTS_MT5:
        Trade risk = abs(entry-stop distance) * lots * contract_size

    For verified EURUSDm (profit USD, account USD), the result is USD.
    """
    ctx = validate_monetary_context(ctx)
    entry_dec = _validate_price(entry_price, "entry_price")
    stop_dec = _validate_price(stop_loss_price, "stop_loss_price")
    qty_dec = _validate_quantity(quantity, "quantity")

    with localcontext() as decimal_ctx:
        decimal_ctx.prec = 28
        stop_distance = abs(entry_dec - stop_dec)

        if ctx.mode is QuantityMode.LEGACY_BASE_UNITS:
            return stop_distance * qty_dec

        assert ctx.broker_spec is not None
        contract_size = _to_decimal(ctx.broker_spec.contract_size, "contract_size")
        if contract_size <= 0:
            raise ValueError("contract_size must be greater than zero.")
        return stop_distance * qty_dec * contract_size
