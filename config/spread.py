from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any


def _to_spread_decimal(value: Any) -> Decimal:
    """Convert spread input to Decimal deterministically.

    - Rejects bool (bool is a subclass of int).
    - Rejects non-numeric/invalid types.
    - Rejects NaN and infinities.
    - For float inputs, uses Decimal(str(value)) to avoid binary float artifacts.
    """
    if isinstance(value, bool):
        raise ValueError("spread must be a finite number.")
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, int):
        dec = Decimal(value)
    elif isinstance(value, float):
        # Deterministic conversion; do not use Decimal(value).
        dec = Decimal(str(value))
    else:
        raise ValueError("spread must be a finite number.")

    if not dec.is_finite():
        raise ValueError("spread must be a finite number.")
    return dec


def _to_price_decimal(value: Any, field_name: str = "price") -> Decimal:
    """Convert a price/quote input to Decimal deterministically."""
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a finite number.")
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, int):
        dec = Decimal(value)
    elif isinstance(value, float):
        dec = Decimal(str(value))
    else:
        raise ValueError(f"{field_name} must be a finite number.")

    if not dec.is_finite():
        raise ValueError(f"{field_name} must be a finite number.")
    return dec


@dataclass(frozen=True)
class SpreadModel:
    """Immutable fixed spread model in price units.

    The spread value is explicitly configured and represented internally as
    Decimal. Zero spread is allowed for compatibility and deterministic testing.

    This primitive does not infer tick size from decimal digits and does not
    perform tick alignment or price normalization. Downstream execution code
    remains responsible for instrument/broker price normalization when
    appropriate.
    """

    spread: Decimal

    def __post_init__(self) -> None:
        spread_dec = _to_spread_decimal(self.spread)
        if spread_dec < 0:
            raise ValueError("spread must be greater than or equal to zero.")
        object.__setattr__(self, "spread", spread_dec)

    def bid_to_ask(self, bid: Any) -> Decimal:
        """Convert BID to ASK by adding configured spread (price units)."""
        bid_dec = _to_price_decimal(bid, "bid")
        if bid_dec <= 0:
            raise ValueError("bid must be greater than zero.")
        ask_dec = bid_dec + self.spread
        if not ask_dec.is_finite():
            raise ValueError("ask must be a finite number.")
        if ask_dec <= 0:
            raise ValueError("ask must be greater than zero.")
        return ask_dec

    def ask_to_bid(self, ask: Any) -> Decimal:
        """Convert ASK to BID by subtracting configured spread (price units)."""
        ask_dec = _to_price_decimal(ask, "ask")
        if ask_dec <= 0:
            raise ValueError("ask must be greater than zero.")
        bid_dec = ask_dec - self.spread
        if not bid_dec.is_finite():
            raise ValueError("bid must be a finite number.")
        if bid_dec <= 0:
            raise ValueError("bid must be greater than zero.")
        return bid_dec
