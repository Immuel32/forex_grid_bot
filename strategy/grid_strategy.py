import math
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP, localcontext

from config.instrument import EURUSD_SPEC, InstrumentSpec


def _to_decimal(value) -> Decimal:
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


@dataclass
class GridSettings:
    """Store the configuration for our grid."""
    grid_spacing_pips: float = 10.0
    number_of_levels: int = 3


def calculate_grid_levels(
    center_price: float,
    settings: GridSettings,
    instrument: InstrumentSpec = EURUSD_SPEC,
) -> list[float]:
    """Calculate grid prices above and below a reference price."""

    # The center price must be finite and greater than zero.
    if not math.isfinite(center_price) or center_price <= 0:
        raise ValueError(
            "Center price must be a finite number greater than zero."
        )

    # Grid spacing must be finite and greater than zero.
    if (
        not math.isfinite(settings.grid_spacing_pips)
        or settings.grid_spacing_pips <= 0
    ):
        raise ValueError(
            "Grid spacing must be a finite number greater than zero."
        )

    # The number of levels must be a positive integer.
    # Reject booleans too, because bool is a subclass of int in Python.
    if (
        isinstance(settings.number_of_levels, bool)
        or not isinstance(settings.number_of_levels, int)
        or settings.number_of_levels < 1
    ):
        raise ValueError(
            "Number of levels must be a positive integer."
        )

    center_dec = _to_decimal(center_price)
    pip_spacing = _to_decimal(settings.grid_spacing_pips) * instrument.pip_size
    tick = instrument.tick_size
    quant = Decimal("1").scaleb(-instrument.price_digits)

    # Generate levels below and above the reference price using Decimal arithmetic.
    levels = []
    with localcontext() as ctx:
        ctx.prec = 28
        ctx.rounding = ROUND_HALF_UP
        for i in range(-settings.number_of_levels, settings.number_of_levels + 1):
            raw = center_dec + (Decimal(i) * pip_spacing)
            ticks = (raw / tick).to_integral_value(rounding=ROUND_HALF_UP)
            normalized = (ticks * tick).quantize(quant, rounding=ROUND_HALF_UP)
            levels.append(float(normalized))

    # Reject any generated level that is zero or negative.
    if any(level <= 0 for level in levels):
        raise ValueError("Grid levels must be greater than zero.")

    # Ensure rounding/normalization has not created duplicate grid prices.
    if len(levels) != len(set(levels)):
        raise ValueError(
            "Grid spacing is too small to produce unique price levels."
        )

    return levels

def find_nearest_grid_level(
    current_price: float,
    grid_levels: list[float],
) -> float:
    """Return the grid level closest to the current price."""

    # Reject NaN and infinity in the current price.
    if not math.isfinite(current_price):
        raise ValueError("Current price must be a finite number.")

    # The current price must also be positive.
    if current_price <= 0:
        raise ValueError("Current price must be greater than zero.")

    # A grid must contain at least one level.
    if not grid_levels:
        raise ValueError("Grid levels cannot be empty.")

    # Reject invalid or non-positive grid levels.
    for level in grid_levels:
        if not math.isfinite(level) or level <= 0:
            raise ValueError(
                "Grid levels must be finite, positive numbers."
            )

    # Return the level closest to the current price.
    return min(
        grid_levels,
        key=lambda level: abs(level - current_price),
    )

def detect_grid_crossing(
    previous_price: float,
    current_price: float,
    grid_levels: list[float],
) -> list[float]:
    """Return grid levels reached or crossed between consecutive prices."""

    # Reject NaN and infinity before comparing prices.
    if not math.isfinite(previous_price) or not math.isfinite(current_price):
        raise ValueError("Prices must be finite numbers.")

    # Both prices must be positive.
    if previous_price <= 0 or current_price <= 0:
        raise ValueError("Prices must be greater than zero.")

    if not grid_levels:
        raise ValueError("Grid levels cannot be empty.")

    # Reject invalid or non-positive grid levels.
    for level in grid_levels:
        if not math.isfinite(level) or level <= 0:
            raise ValueError(
              "Grid levels must be finite, positive numbers."
        )

    if current_price < previous_price:
        # Downward movement: include the destination, exclude the start.
        crossed_levels = [
            level
            for level in grid_levels
            if current_price <= level < previous_price
        ]

        # Process the highest crossed level first.
        crossed_levels.sort(reverse=True)

    elif current_price > previous_price:
        # Upward movement: exclude the start, include the destination.
        crossed_levels = [
            level
            for level in grid_levels
            if previous_price < level <= current_price
        ]

        # Process the lowest crossed level first.
        crossed_levels.sort()

    else:
        # No price movement means no crossing.
        crossed_levels = []

    return crossed_levels

def generate_grid_signals(
    previous_price: float,
    current_price: float,
    grid_levels: list[float],
) -> list[dict]:
    """Generate simulated trading signals for crossed grid levels."""

    crossed_levels = detect_grid_crossing(
        previous_price,
        current_price,
        grid_levels,
    )

    signals = []

    # No crossed levels means there is no trading signal.
    if not crossed_levels:
        return signals

    # Select a signal based on the direction of price movement.
    if current_price < previous_price:
        action = "BUY"
    else:
        action = "SELL"

    for level in crossed_levels:
        signals.append({
            "action": action,
            "price": level,
        })

    return signals