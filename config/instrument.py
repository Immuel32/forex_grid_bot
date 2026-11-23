from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP, localcontext


def _to_decimal(value) -> Decimal:
    """Convert a numeric value to Decimal without binary float artifacts."""
    if isinstance(value, Decimal):
        return value
    # Use string form to avoid inheriting binary float representation issues.
    return Decimal(str(value))


@dataclass(frozen=True)
class InstrumentSpec:
    symbol: str
    pip_size: Decimal
    tick_size: Decimal
    price_digits: int

    def __post_init__(self):
        # Normalize numeric fields to Decimal internally.
        pip_size = _to_decimal(self.pip_size)
        tick_size = _to_decimal(self.tick_size)

        if not isinstance(self.symbol, str) or not self.symbol:
            raise ValueError("symbol must not be empty.")

        if isinstance(self.price_digits, bool) or not isinstance(self.price_digits, int):
            raise ValueError("price_digits must be a non-negative integer.")
        if self.price_digits < 0:
            raise ValueError("price_digits must be a non-negative integer.")

        if not pip_size.is_finite():
            raise ValueError("pip_size must be a finite number.")
        if not tick_size.is_finite():
            raise ValueError("tick_size must be a finite number.")

        if pip_size <= 0:
            raise ValueError("pip_size must be greater than zero.")
        if tick_size <= 0:
            raise ValueError("tick_size must be greater than zero.")

        price_digits = self.price_digits
        unit = Decimal("1").scaleb(-price_digits)  # 10^-price_digits
        # Exact divisibility check independent of caller Decimal context.
        with localcontext() as ctx:
            ctx.prec = 28
            not_representable = tick_size % unit != 0
        if not_representable:
            raise ValueError(
                "tick_size must be representable at price_digits precision."
            )

        object.__setattr__(self, "pip_size", pip_size)
        object.__setattr__(self, "tick_size", tick_size)
        object.__setattr__(self, "price_digits", price_digits)


EURUSD_SPEC = InstrumentSpec(
    symbol="EURUSD",
    pip_size=Decimal("0.0001"),
    tick_size=Decimal("0.00001"),
    price_digits=5,
)

# Backward-compatible alias expected by current tests/architecture.
DEFAULT_EURUSD_SPEC = EURUSD_SPEC


def pips_to_price(pips, instrument: InstrumentSpec) -> float:
    """Convert a pip distance to a price delta for the given instrument."""
    pips_dec = _to_decimal(pips)
    with localcontext() as ctx:
        ctx.prec = 28
        delta = pips_dec * instrument.pip_size
    # Normalize to instrument precision/tick where appropriate and return float.
    return float(delta)


def normalize_price_decimal(price, instrument: InstrumentSpec) -> Decimal:
    """Normalize a price to the instrument tick grid as Decimal.

    This is an intentional normalization operation (e.g. computed stop-loss
    prices). Rounding is explicit: ROUND_HALF_UP. It must NOT be used to repair
    an invalid/off-tick execution fill or derived execution ASK price; those
    must be rejected.

    Note: InstrumentSpec.tick_size is an explicitly configured simulation value.
    Actual broker tick-size verification remains required before live trading.
    """
    price_dec = _to_decimal(price)
    tick = instrument.tick_size
    if tick == 0:
        raise ValueError("tick_size must be non-zero")

    quant = Decimal("1").scaleb(-instrument.price_digits)  # 10^-price_digits
    with localcontext() as ctx:
        ctx.prec = 28
        ctx.rounding = ROUND_HALF_UP
        ticks = (price_dec / tick).to_integral_value(rounding=ROUND_HALF_UP)
        normalized = (ticks * tick).quantize(quant, rounding=ROUND_HALF_UP)
    return normalized


def normalize_price(price, instrument: InstrumentSpec) -> float:
    """Normalize a price to the instrument tick grid using Decimal arithmetic.

    Intentional normalization only (e.g. computed stop-loss prices). Rounding is
    explicit: ROUND_HALF_UP. Never use this to silently repair invalid/off-tick
    execution prices.
    """
    return float(normalize_price_decimal(price, instrument))


def is_price_on_tick(price, instrument: InstrumentSpec) -> bool:
    """Return True if price aligns to the instrument tick size/grid.

    This is validation only: it does not round or normalize. Off-tick execution
    prices must be rejected by callers, not repaired.
    """
    price_dec = _to_decimal(price)
    tick = instrument.tick_size
    if tick == 0:
        return False
    with localcontext() as ctx:
        ctx.prec = 28
        remainder = price_dec % tick
    return remainder == 0
