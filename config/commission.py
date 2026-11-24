from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, localcontext
from enum import Enum
from typing import Any


class CommissionBasis(str, Enum):
    """Supported commission calculation bases.

    PER_LOT_PER_SIDE:
        Rate is charged per lot on each side (entry and exit).
    PER_LOT_ROUND_TRIP:
        Rate is charged per lot for the complete round trip. Entry and exit
        helpers split the round-trip amount consistently so they sum exactly to
        the configured round-trip amount.
    """

    PER_LOT_PER_SIDE = "PER_LOT_PER_SIDE"
    PER_LOT_ROUND_TRIP = "PER_LOT_ROUND_TRIP"


def _to_commission_decimal(value: Any, field_name: str = "commission rate") -> Decimal:
    """Convert commission numeric input to Decimal deterministically.

    - Rejects bool (bool is a subclass of int).
    - Rejects non-numeric/invalid types.
    - Rejects NaN and infinities.
    - For float inputs, uses Decimal(str(value)) to avoid binary float artifacts.
    """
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


def _validate_currency(currency: Any) -> str:
    """Validate and normalize a three-letter currency code.

    This establishes the currency-code format (three ASCII alphabetic letters),
    not whether a currency is officially assigned. The normalized uppercase
    value is returned.
    """
    if not isinstance(currency, str):
        raise ValueError("currency must be a 3-letter alphabetic currency code.")
    normalized = currency.strip().upper()
    if len(normalized) != 3:
        raise ValueError("currency must be a 3-letter alphabetic currency code.")
    if not normalized.isascii() or not normalized.isalpha():
        raise ValueError("currency must be a 3-letter alphabetic currency code.")
    return normalized


def _validate_basis(basis: Any) -> CommissionBasis:
    if isinstance(basis, CommissionBasis):
        return basis
    if isinstance(basis, str):
        try:
            return CommissionBasis[basis]
        except KeyError:
            try:
                return CommissionBasis(basis)
            except ValueError as exc:
                raise ValueError("commission basis must be a valid CommissionBasis.") from exc
    raise ValueError("commission basis must be a valid CommissionBasis.")


def _validate_lots(lots: Any) -> Decimal:
    dec = _to_commission_decimal(lots, "lots")
    if dec <= 0:
        raise ValueError("lots must be greater than zero.")
    return dec


@dataclass(frozen=True)
class CommissionModel:
    """Immutable, generic commission configuration.

    This model is pure configuration/calculation metadata. It does not mutate
    account balances, positions, equity, or daily-loss values.

    The configured rate is money per lot in the configured currency. No broker-
    specific rates are assumed or hardcoded.
    """

    rate: Decimal
    currency: str
    basis: CommissionBasis

    def __post_init__(self) -> None:
        rate_dec = _to_commission_decimal(self.rate, "commission rate")
        if rate_dec < 0:
            raise ValueError("commission rate must be greater than or equal to zero.")
        currency_norm = _validate_currency(self.currency)
        basis_norm = _validate_basis(self.basis)

        object.__setattr__(self, "rate", rate_dec)
        object.__setattr__(self, "currency", currency_norm)
        object.__setattr__(self, "basis", basis_norm)


def _validate_commission_model(model: Any) -> CommissionModel:
    if not isinstance(model, CommissionModel):
        raise ValueError("commission_model must be a CommissionModel.")
    # Defensive validation for manually constructed/possibly corrupted instances.
    rate_dec = _to_commission_decimal(model.rate, "commission rate")
    if rate_dec < 0:
        raise ValueError("commission rate must be greater than or equal to zero.")
    _validate_currency(model.currency)
    _validate_basis(model.basis)
    return model


def calculate_round_trip_commission(lots: Any, commission_model: Any) -> Decimal:
    """Calculate full round-trip commission for a lot quantity.

    PER_LOT_PER_SIDE: round trip = rate * lots * 2
    PER_LOT_ROUND_TRIP: round trip = rate * lots
    """
    model = _validate_commission_model(commission_model)
    lots_dec = _validate_lots(lots)

    with localcontext() as decimal_ctx:
        decimal_ctx.prec = 28
        if model.basis is CommissionBasis.PER_LOT_PER_SIDE:
            commission = model.rate * lots_dec * Decimal("2")
        elif model.basis is CommissionBasis.PER_LOT_ROUND_TRIP:
            commission = model.rate * lots_dec
        else:
            raise ValueError("commission basis must be a valid CommissionBasis.")

    if not commission.is_finite() or commission < 0:
        raise ValueError("commission must be a finite non-negative number.")
    return commission


def calculate_entry_commission(lots: Any, commission_model: Any) -> Decimal:
    """Calculate entry-side commission for a lot quantity.

    PER_LOT_PER_SIDE: entry = rate * lots
    PER_LOT_ROUND_TRIP: entry = (rate * lots) / 2
    """
    model = _validate_commission_model(commission_model)
    lots_dec = _validate_lots(lots)

    with localcontext() as decimal_ctx:
        decimal_ctx.prec = 28
        if model.basis is CommissionBasis.PER_LOT_PER_SIDE:
            commission = model.rate * lots_dec
        elif model.basis is CommissionBasis.PER_LOT_ROUND_TRIP:
            commission = (model.rate * lots_dec) / Decimal("2")
        else:
            raise ValueError("commission basis must be a valid CommissionBasis.")

    if not commission.is_finite() or commission < 0:
        raise ValueError("commission must be a finite non-negative number.")
    return commission


def calculate_exit_commission(lots: Any, commission_model: Any) -> Decimal:
    """Calculate exit-side commission for a lot quantity.

    The exit side is the round-trip amount minus the entry side so that
    entry + exit sums exactly to the configured round-trip commission.
    """
    model = _validate_commission_model(commission_model)
    _validate_lots(lots)

    with localcontext() as decimal_ctx:
        decimal_ctx.prec = 28
        round_trip = calculate_round_trip_commission(lots, model)
        entry = calculate_entry_commission(lots, model)
        commission = round_trip - entry

    if not commission.is_finite() or commission < 0:
        raise ValueError("commission must be a finite non-negative number.")
    return commission
