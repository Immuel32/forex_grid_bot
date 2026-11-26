import math
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP, localcontext

from config.instrument import EURUSD_SPEC, InstrumentSpec


def _to_decimal(value) -> Decimal:
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


def _validate_finite_positive_numeric(value, field_name: str) -> None:
    """Validate a supported finite positive numeric input.

    Accept int/float/Decimal, reject bool and unsupported types, and convert
    invalid inputs into predictable ValueError exceptions.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError(
            f"{field_name} must be a finite number greater than zero."
        )

    if isinstance(value, Decimal):
        numeric = value
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(
                f"{field_name} must be a finite number greater than zero."
            )
        numeric = Decimal(str(value))
    else:
        numeric = Decimal(value)

    if not numeric.is_finite() or numeric <= 0:
        raise ValueError(
            f"{field_name} must be a finite number greater than zero."
        )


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

    _validate_finite_positive_numeric(center_price, "Center price")
    _validate_finite_positive_numeric(
        settings.grid_spacing_pips,
        "Grid spacing",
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

    instrument = _validate_instrument_spec(instrument)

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

def _validate_grid_levels(grid_levels: list[float]) -> None:
    """Validate grid levels for legacy float-based helper functions."""
    if not grid_levels:
        raise ValueError("Grid levels cannot be empty.")

    seen_levels = set()
    for level in grid_levels:
        if not math.isfinite(level) or level <= 0:
            raise ValueError(
                "Grid levels must be finite, positive numbers."
            )
        if level in seen_levels:
            raise ValueError("Grid levels must not contain duplicate prices.")
        seen_levels.add(level)


def find_nearest_grid_level(
    current_price: float,
    grid_levels: list[float],
) -> float:
    """Return the grid level closest to the current price.

    This is a simple lookup helper using absolute float distance. It expects a
    finite positive `current_price` and a non-empty list of finite positive
    `grid_levels`. When multiple levels are equally close, the existing
    `min()` behavior returns the first such level in input order.

    It is not a broker-aware execution or risk function and does not perform
    instrument tick normalization.
    """

    # Reject NaN and infinity in the current price.
    if not math.isfinite(current_price):
        raise ValueError("Current price must be a finite number.")

    # The current price must also be positive.
    if current_price <= 0:
        raise ValueError("Current price must be greater than zero.")

    _validate_grid_levels(grid_levels)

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
    """Return grid levels reached or crossed between consecutive prices.

    This simple price-crossing indicator uses float comparisons between two
    consecutive prices. It expects finite positive prices and a non-empty list
    of finite positive `grid_levels`.

    Downward crossings match `current_price <= level < previous_price` and are
    returned in descending order. Upward crossings match
    `previous_price < level <= current_price` and are returned in ascending
    order. Equal previous/current prices produce no crossings.

    It does not analyze OHLC candles, gaps, ambiguous touches, tick
    normalization, spread-aware fills, execution, TP/SL, position sizing, or
    risk checks.
    """

    # Reject NaN and infinity before comparing prices.
    if not math.isfinite(previous_price) or not math.isfinite(current_price):
        raise ValueError("Prices must be finite numbers.")

    # Both prices must be positive.
    if previous_price <= 0 or current_price <= 0:
        raise ValueError("Prices must be greater than zero.")

    _validate_grid_levels(grid_levels)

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
    """Generate simple indicator signals for crossed grid levels.

    This helper converts crossings from `detect_grid_crossing()` into signal
    dictionaries with the existing `action` and `price` keys. Downward
    crossings map to BUY; upward crossings map to SELL.

    These are indicator signals, not broker instructions or submitted orders.
    It does not perform spread-aware execution, TP/SL execution, position
    sizing, occupancy checks, or risk checks.
    """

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


# OHLC conservative touch-detection strategy API.
#
# Execution assumptions (Stage 1/2, pure strategy helpers):
# - Reference price R is the previous candle close provided by the caller.
# - All comparisons are performed on instrument-normalized, tick-consistent
#   representations (Decimal values quantized to the instrument tick grid and
#   price digits using ROUND_HALF_UP). No arbitrary float tolerances are used.
# - Direction is classified from normalized R, low, high:
#     DOWNWARD when low < R and high <= R
#     UPWARD   when high > R and low >= R
#     AMBIGUOUS otherwise (including straddles and boundary-indeterminate cases)
# - A range touch is candle_low_n <= level_n <= candle_high_n.
# - Gap-beyond-level suppression applies when open moves beyond R and any grid
#   level lies in the gap interval (R, open] for up-gaps or [open, R) for
#   down-gaps, including open == level (gap-to-level).
# - A level is actionable only when: current range touches it, previous range
#   did not physically touch it, level != R, and the candle is entry-eligible
#   (not gapped, not ambiguous). Physical previous-range touch blocks repeats
#   even if the previous candle was entry-suppressed.
# - Duplicate normalized grid levels represent the same physical level and are
#   treated deterministically; actionable results are canonicalized.
# - If actionable touched count == 1, a single candidate is returned with
#   BUY for downward and SELL for upward movement. If count is 0 or > 1, no
#   candidate is returned (multiple actionable touches suppress all entries).
# - These helpers are pure and stateless; callers supply previous/current candle
#   data and must handle exits, TP/SL uncertainty, same-candle re-entry guards,
#   occupancy, and risk checks in higher layers.
# - Simulation runtime (simulation/simulation_service.py and
#   simulation/broker_simulation_service.py) uses get_ohlc_touch_candidate()
#   for conservative candle-touch candidate selection and is_level_touched()
#   for candle-range touch checks. Additional execution and risk protections
#   are applied by simulation/order layers, not by these helpers alone.
#   get_fresh_actionable_levels() is a related OHLC helper but is not
#   currently used by the simulation runtime.


def _validate_instrument_spec(instrument: InstrumentSpec) -> InstrumentSpec:
    """Validate an instrument specification for deterministic price normalization."""
    if not isinstance(instrument, InstrumentSpec):
        raise ValueError("Instrument specification must be an InstrumentSpec.")
    try:
        tick = instrument.tick_size
        price_digits = instrument.price_digits
        pip_size = instrument.pip_size
    except Exception as exc:
        raise ValueError("Invalid instrument specification.") from exc

    if isinstance(price_digits, bool) or not isinstance(price_digits, int):
        raise ValueError("Invalid instrument specification.")
    if price_digits < 0:
        raise ValueError("Invalid instrument specification.")

    for name, value in (
        ("tick_size", tick),
        ("pip_size", pip_size),
    ):
        dec = _to_decimal(value)
        if not dec.is_finite():
            raise ValueError("Invalid instrument specification.")
        if dec <= 0:
            raise ValueError("Invalid instrument specification.")

    return instrument


def _normalize_to_tick_decimal(value, instrument: InstrumentSpec) -> Decimal:
    """Return a tick-consistent Decimal price for deterministic comparisons.

    Rejects non-finite and non-positive prices and invalid instrument specs.
    """
    instrument = _validate_instrument_spec(instrument)
    try:
        price_dec = _to_decimal(value)
    except Exception as exc:
        raise ValueError("Price must be a finite number.") from exc

    if not price_dec.is_finite():
        raise ValueError("Price must be a finite number.")
    if price_dec <= 0:
        raise ValueError("Price must be greater than zero.")

    tick = _to_decimal(instrument.tick_size)
    quant = Decimal("1").scaleb(-instrument.price_digits)
    with localcontext() as ctx:
        ctx.prec = 28
        ctx.rounding = ROUND_HALF_UP
        ticks = (price_dec / tick).to_integral_value(rounding=ROUND_HALF_UP)
        normalized = (ticks * tick).quantize(quant, rounding=ROUND_HALF_UP)
    return normalized


def classify_candle_direction(
    reference_close,
    candle_low,
    candle_high,
    instrument: InstrumentSpec = EURUSD_SPEC,
) -> str:
    """Classify candle movement relative to the previous close (reference)."""
    instrument = _validate_instrument_spec(instrument)
    r_n = _normalize_to_tick_decimal(reference_close, instrument)
    low_n = _normalize_to_tick_decimal(candle_low, instrument)
    high_n = _normalize_to_tick_decimal(candle_high, instrument)

    if high_n < low_n:
        raise ValueError("Candle high must be greater than or equal to low.")

    if low_n < r_n and high_n <= r_n:
        return "DOWNWARD"
    if high_n > r_n and low_n >= r_n:
        return "UPWARD"
    return "AMBIGUOUS"


def is_level_touched(
    candle_low,
    candle_high,
    level,
    instrument: InstrumentSpec = EURUSD_SPEC,
) -> bool:
    """Return True when the candle range touches the grid level."""
    instrument = _validate_instrument_spec(instrument)
    low_n = _normalize_to_tick_decimal(candle_low, instrument)
    high_n = _normalize_to_tick_decimal(candle_high, instrument)
    level_n = _normalize_to_tick_decimal(level, instrument)
    if high_n < low_n:
        raise ValueError("Candle high must be greater than or equal to low.")
    return low_n <= level_n <= high_n


def _normalize_grid_levels(
    grid_levels: list[float],
    instrument: InstrumentSpec,
) -> list[Decimal]:
    """Normalize grid levels and return unique physical levels deterministically."""
    if grid_levels is None:
        raise ValueError("Grid levels must be provided.")
    normalized_levels = []
    seen = set()
    for level in grid_levels:
        level_n = _normalize_to_tick_decimal(level, instrument)
        if level_n in seen:
            continue
        seen.add(level_n)
        normalized_levels.append(level_n)
    # Deterministic canonical order for physical levels.
    return sorted(normalized_levels)


def has_gap_beyond_levels(
    reference_close,
    candle_open,
    grid_levels: list[float],
    instrument: InstrumentSpec = EURUSD_SPEC,
) -> bool:
    """Return True if the open gaps beyond any grid level relative to reference.

    Gap intervals are (R, open] for up-gaps and [open, R) for down-gaps.
    Opening exactly on a level in the gap interval is treated as gap-to-level
    and suppresses new entries.
    """
    instrument = _validate_instrument_spec(instrument)
    r_n = _normalize_to_tick_decimal(reference_close, instrument)
    open_n = _normalize_to_tick_decimal(candle_open, instrument)

    if open_n == r_n:
        return False

    levels_n = _normalize_grid_levels(grid_levels or [], instrument)
    for level_n in levels_n:
        if open_n > r_n and r_n < level_n <= open_n:
            return True
        if open_n < r_n and open_n <= level_n < r_n:
            return True
    return False


def _get_candle_price(candle: dict, key: str):
    """Read a candle price by key, supporting common OHLC field names."""
    if candle is None or not isinstance(candle, dict):
        raise ValueError("Candle must be a mapping of OHLC values.")
    if key in candle:
        return candle[key]
    aliases = {
        "open": ("Open", "o"),
        "high": ("High", "h"),
        "low": ("Low", "l"),
        "close": ("Close", "c"),
    }
    for alias in aliases.get(key, ()):
        if alias in candle:
            return candle[alias]
    raise KeyError(f"Candle is missing required field '{key}'.")


def _normalize_candle(
    candle: dict,
    instrument: InstrumentSpec,
    required: tuple[str, ...] = ("open", "high", "low", "close"),
) -> dict[str, Decimal]:
    """Normalize and validate required candle fields."""
    normalized = {}
    for field in required:
        normalized[field] = _normalize_to_tick_decimal(
            _get_candle_price(candle, field), instrument
        )
    if "high" in normalized and "low" in normalized and normalized["high"] < normalized["low"]:
        raise ValueError("Candle high must be greater than or equal to low.")
    return normalized


def _is_candle_entry_eligible(
    previous_candle: dict,
    current_candle: dict,
    grid_levels: list[float],
    instrument: InstrumentSpec,
) -> tuple[bool, str, Decimal]:
    """Return eligibility, direction, and normalized reference for entry checks."""
    instrument = _validate_instrument_spec(instrument)
    prev_n = _normalize_candle(previous_candle, instrument)
    curr_n = _normalize_candle(current_candle, instrument)
    levels_n = _normalize_grid_levels(grid_levels or [], instrument)

    r_n = prev_n["close"]
    direction = classify_candle_direction(
        r_n, curr_n["low"], curr_n["high"], instrument=instrument
    )
    if direction == "AMBIGUOUS":
        return False, direction, r_n
    if has_gap_beyond_levels(r_n, curr_n["open"], levels_n, instrument=instrument):
        return False, direction, r_n
    return True, direction, r_n


def get_fresh_actionable_levels(
    previous_candle: dict,
    current_candle: dict,
    grid_levels: list[float],
    instrument: InstrumentSpec = EURUSD_SPEC,
) -> list[float]:
    """Return normalized grid levels that are freshly actionable on this candle.

    A level is actionable only when the candle is entry-eligible (non-gapped,
    unambiguous direction), the current range touches it, the previous range did
    not physically touch it, and it is not equal to the reference (previous close).
    Duplicate normalized levels count as one physical level.
    """
    instrument = _validate_instrument_spec(instrument)
    prev_n = _normalize_candle(previous_candle, instrument)
    curr_n = _normalize_candle(current_candle, instrument)
    levels_n = _normalize_grid_levels(grid_levels or [], instrument)

    r_n = prev_n["close"]
    direction = classify_candle_direction(
        r_n, curr_n["low"], curr_n["high"], instrument=instrument
    )
    if direction == "AMBIGUOUS":
        return []
    if has_gap_beyond_levels(r_n, curr_n["open"], levels_n, instrument=instrument):
        return []

    actionable_levels = []
    for level_n in levels_n:
        if level_n == r_n:
            continue
        prev_touched = prev_n["low"] <= level_n <= prev_n["high"]
        curr_touched = curr_n["low"] <= level_n <= curr_n["high"]
        if curr_touched and not prev_touched:
            actionable_levels.append(float(level_n))

    return actionable_levels


def get_ohlc_touch_candidate(
    previous_candle: dict,
    current_candle: dict,
    grid_levels: list[float],
    instrument: InstrumentSpec = EURUSD_SPEC,
) -> dict | None:
    """Return a single BUY/SELL candidate for exactly one actionable touch.

    Returns None when the candle is ineligible, or when the actionable touched
    count is 0 or greater than 1 (multiple actionable touches suppress entries).
    """
    instrument = _validate_instrument_spec(instrument)
    prev_n = _normalize_candle(previous_candle, instrument)
    curr_n = _normalize_candle(current_candle, instrument)
    levels_n = _normalize_grid_levels(grid_levels or [], instrument)

    r_n = prev_n["close"]
    direction = classify_candle_direction(
        r_n, curr_n["low"], curr_n["high"], instrument=instrument
    )
    if direction == "AMBIGUOUS":
        return None
    if has_gap_beyond_levels(r_n, curr_n["open"], levels_n, instrument=instrument):
        return None

    actionable_levels = []
    for level_n in levels_n:
        if level_n == r_n:
            continue
        prev_touched = prev_n["low"] <= level_n <= prev_n["high"]
        curr_touched = curr_n["low"] <= level_n <= curr_n["high"]
        if curr_touched and not prev_touched:
            actionable_levels.append(float(level_n))

    if len(actionable_levels) != 1:
        return None

    action = "BUY" if direction == "DOWNWARD" else "SELL"
    return {"action": action, "price": actionable_levels[0]}