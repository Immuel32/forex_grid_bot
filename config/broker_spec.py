from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN, localcontext


def _to_decimal(value) -> Decimal:
    """Convert a numeric value to Decimal without binary float artifacts."""
    if isinstance(value, Decimal):
        return value
    # Use string form to avoid inheriting binary float representation issues.
    return Decimal(str(value))


@dataclass(frozen=True)
class BrokerSymbolSpec:
    """Broker-aware volume and contract specification for a tradable symbol.

    This model is separate from :class:`config.instrument.InstrumentSpec`, which
    remains responsible for price/quote properties (pip/tick size and digits).

    Important:
    - Values must be supplied explicitly from official broker/MT5 symbol
      specifications.
    - This class does not invent, assume, or verify broker-specific values.
    - Decimal is used for volume/contract arithmetic to keep normalization
      deterministic and independent of binary float representation.
    """

    symbol: str
    contract_size: Decimal
    volume_min: Decimal
    volume_max: Decimal
    volume_step: Decimal
    base_currency: str
    quote_currency: str
    profit_currency: str | None = None

    def __post_init__(self) -> None:
        # Normalize numeric inputs to Decimal for deterministic validation/math.
        contract_size = _to_decimal(self.contract_size)
        volume_min = _to_decimal(self.volume_min)
        volume_max = _to_decimal(self.volume_max)
        volume_step = _to_decimal(self.volume_step)

        if not isinstance(self.symbol, str) or not self.symbol:
            raise ValueError("symbol must not be empty.")

        for field_name, currency in (
            ("base_currency", self.base_currency),
            ("quote_currency", self.quote_currency),
        ):
            if not isinstance(currency, str) or not currency:
                raise ValueError(f"{field_name} must not be empty.")

        if self.profit_currency is not None:
            if not isinstance(self.profit_currency, str) or not self.profit_currency:
                raise ValueError("profit_currency must not be empty when provided.")

        numeric_fields = {
            "contract_size": contract_size,
            "volume_min": volume_min,
            "volume_max": volume_max,
            "volume_step": volume_step,
        }
        for field_name, value in numeric_fields.items():
            if not value.is_finite():
                raise ValueError(f"{field_name} must be a finite number.")

        if contract_size <= 0:
            raise ValueError("contract_size must be greater than zero.")
        if volume_min <= 0:
            raise ValueError("volume_min must be greater than zero.")
        if volume_max <= 0:
            raise ValueError("volume_max must be greater than zero.")
        if volume_step <= 0:
            raise ValueError("volume_step must be greater than zero.")

        if volume_min > volume_max:
            raise ValueError("volume_min must be less than or equal to volume_max.")

        # Volume bounds must align to the configured step grid so that
        # step/bounds checks are deterministic for explicitly supplied specs.
        with localcontext() as ctx:
            ctx.prec = 28
            if (volume_min / volume_step) % 1 != 0:
                raise ValueError("volume_min must align with volume_step.")
            if (volume_max / volume_step) % 1 != 0:
                raise ValueError("volume_max must align with volume_step.")

        object.__setattr__(self, "contract_size", contract_size)
        object.__setattr__(self, "volume_min", volume_min)
        object.__setattr__(self, "volume_max", volume_max)
        object.__setattr__(self, "volume_step", volume_step)


def is_volume_finite_and_positive(volume) -> bool:
    """Return True when volume is a finite number greater than zero."""
    try:
        volume_dec = _to_decimal(volume)
    except Exception:
        return False
    return volume_dec.is_finite() and volume_dec > 0


def validate_volume_finite_and_positive(volume) -> Decimal:
    """Validate that volume is finite and positive, returning a Decimal.

    Raises:
        ValueError: If the volume is non-finite, zero, negative, or not numeric.
    """
    try:
        volume_dec = _to_decimal(volume)
    except Exception as exc:
        raise ValueError("volume must be a finite number.") from exc

    if not volume_dec.is_finite():
        raise ValueError("volume must be a finite number.")
    if volume_dec <= 0:
        raise ValueError("volume must be greater than zero.")
    return volume_dec


def is_volume_within_bounds(volume, spec: BrokerSymbolSpec) -> bool:
    """Return True when volume is within [volume_min, volume_max].

    The volume must be finite and positive; invalid volumes return False.
    """
    try:
        volume_dec = validate_volume_finite_and_positive(volume)
    except ValueError:
        return False
    return spec.volume_min <= volume_dec <= spec.volume_max


def is_volume_below_minimum(volume, spec: BrokerSymbolSpec) -> bool:
    """Return True when a valid positive finite volume is below volume_min.

    This is distinct from invalid input (non-finite/<=0), which returns False.
    """
    try:
        volume_dec = validate_volume_finite_and_positive(volume)
    except ValueError:
        return False
    return volume_dec < spec.volume_min


def is_volume_above_maximum(volume, spec: BrokerSymbolSpec) -> bool:
    """Return True when a valid positive finite volume is above volume_max."""
    try:
        volume_dec = validate_volume_finite_and_positive(volume)
    except ValueError:
        return False
    return volume_dec > spec.volume_max


def is_volume_on_step(volume, spec: BrokerSymbolSpec) -> bool:
    """Return True when volume aligns to the spec's volume_step grid.

    Alignment is checked as an exact multiple of volume_step using Decimal
    arithmetic in a local context. Invalid (non-finite/<=0) volumes return False.
    """
    try:
        volume_dec = validate_volume_finite_and_positive(volume)
    except ValueError:
        return False

    with localcontext() as ctx:
        ctx.prec = 28
        remainder = (volume_dec / spec.volume_step) % 1
    return remainder == 0


def floor_volume_to_step(volume, spec: BrokerSymbolSpec) -> Decimal:
    """Floor a raw volume down to the nearest valid volume_step multiple.

    Behavior:
    - Uses deterministic Decimal arithmetic in a local context.
    - Never rounds upward (ROUND_DOWN on step units).
    - Raises ValueError for invalid input (non-finite or not > 0).
    - May return a value below volume_min; this is distinguishable from
      invalid input because valid inputs never raise for that reason.

    The caller is responsible for interpreting whether the floored volume is
    below minimum, above maximum, or otherwise executable for a given use.
    """
    volume_dec = validate_volume_finite_and_positive(volume)

    with localcontext() as ctx:
        ctx.prec = 28
        # Floor to step units: do not round upward.
        steps = (volume_dec / spec.volume_step).to_integral_value(rounding=ROUND_DOWN)
        floored = steps * spec.volume_step

    return floored


# Verified Exness MT5 Standard / EURUSDm broker specification.
# Only verified fields are included. Tick size and tick value are intentionally
# omitted because they have not been verified.
EURUSDm_EXNESS_STANDARD_SPEC = BrokerSymbolSpec(
    symbol="EURUSDm",
    contract_size=Decimal("100000"),
    volume_min=Decimal("0.01"),
    volume_max=Decimal("200"),
    volume_step=Decimal("0.01"),
    base_currency="EUR",
    quote_currency="USD",
    profit_currency="USD",
)
