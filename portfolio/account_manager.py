import math
from dataclasses import dataclass, field
from decimal import Decimal, localcontext

from config.broker_spec import (
    BrokerSymbolSpec,
    is_volume_above_maximum,
    is_volume_below_minimum,
    is_volume_on_step,
    validate_volume_finite_and_positive,
)
from config.commission import (
    CommissionBasis,
    CommissionModel,
    calculate_entry_commission,
    calculate_exit_commission,
)
from config.quantity import QuantityMode
from config.settings import INITIAL_BALANCE
from config.spread import SpreadModel
from risk.monetary import (
    MonetaryContext,
    calculate_pnl_money,
    calculate_spread_aware_pnl_money,
    validate_monetary_context,
)


def _validate_legacy_quantity(quantity) -> float:
    if isinstance(quantity, bool) or not isinstance(quantity, (int, float)):
        raise ValueError("Quantity must be a finite number.")
    if not math.isfinite(quantity):
        raise ValueError("Quantity must be a finite number.")
    if quantity <= 0:
        raise ValueError("Quantity must be greater than zero.")
    return float(quantity)


def _validate_broker_position_volume(volume_lots, broker_spec: BrokerSymbolSpec) -> Decimal:
    """Validate explicit broker volume for account opening.

    Explicit requested volumes must never be silently rounded or floored.
    The returned Decimal is the canonical broker volume to store in Position.
    """
    if not isinstance(broker_spec, BrokerSymbolSpec):
        raise ValueError("broker_spec must be a BrokerSymbolSpec.")

    # Reject bool and non-numeric types explicitly. Strings like "0.01" are
    # intentionally rejected here for strict account-mutation safety.
    if isinstance(volume_lots, bool) or not isinstance(volume_lots, (int, float, Decimal)):
        raise ValueError("volume_lots must be a finite number.")

    volume_dec = validate_volume_finite_and_positive(volume_lots)

    if is_volume_below_minimum(volume_dec, broker_spec):
        raise ValueError(
            f"volume_lots {volume_dec} is below broker minimum {broker_spec.volume_min}."
        )
    if is_volume_above_maximum(volume_dec, broker_spec):
        raise ValueError(
            f"volume_lots {volume_dec} is above broker maximum {broker_spec.volume_max}."
        )
    if not is_volume_on_step(volume_dec, broker_spec):
        raise ValueError(
            f"volume_lots {volume_dec} is not aligned to broker step {broker_spec.volume_step}."
        )
    return volume_dec


def _validate_broker_volume_lots(volume_lots) -> Decimal:
    if isinstance(volume_lots, bool):
        raise ValueError("volume_lots must be a finite number.")
    if isinstance(volume_lots, Decimal):
        dec = volume_lots
    elif isinstance(volume_lots, (int, float)):
        if isinstance(volume_lots, float) and not math.isfinite(volume_lots):
            raise ValueError("volume_lots must be a finite number.")
        dec = Decimal(str(volume_lots))
    else:
        try:
            dec = Decimal(str(volume_lots))
        except Exception as exc:
            raise ValueError("volume_lots must be a finite number.") from exc
    if not dec.is_finite():
        raise ValueError("volume_lots must be a finite number.")
    if dec <= 0:
        raise ValueError("volume_lots must be greater than zero.")
    return dec


def _validate_quantity_mode(quantity_mode) -> QuantityMode:
    if not isinstance(quantity_mode, QuantityMode):
        raise ValueError("quantity_mode must be a valid QuantityMode.")
    return quantity_mode


def _validate_optional_positive_decimal(
    value, field_name: str
) -> Decimal | None:
    """Validate optional finite strictly positive Decimal metadata."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a finite positive number.")
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{field_name} must be a finite positive number.")
        dec = Decimal(str(value))
    else:
        raise ValueError(f"{field_name} must be a finite positive number.")
    if not dec.is_finite():
        raise ValueError(f"{field_name} must be a finite positive number.")
    if dec <= 0:
        raise ValueError(f"{field_name} must be greater than zero.")
    return dec


def _validate_optional_non_negative_decimal(
    value, field_name: str
) -> Decimal | None:
    """Validate optional finite non-negative Decimal metadata."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a finite non-negative number.")
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{field_name} must be a finite non-negative number.")
        dec = Decimal(str(value))
    else:
        raise ValueError(f"{field_name} must be a finite non-negative number.")
    if not dec.is_finite():
        raise ValueError(f"{field_name} must be a finite non-negative number.")
    if dec < 0:
        raise ValueError(f"{field_name} must be greater than or equal to zero.")
    return dec


def _validate_spread_metadata(reference_entry_bid, spread_at_entry) -> tuple[Decimal | None, Decimal | None]:
    """Validate spread metadata pairing and value constraints.

    The two fields must be both present or both absent. Validation is
    deterministic and does not change global Decimal context.
    """
    has_ref = reference_entry_bid is not None
    has_spread = spread_at_entry is not None
    if has_ref != has_spread:
        raise ValueError(
            "reference_entry_bid and spread_at_entry must both be present or both be absent."
        )
    ref_dec = _validate_optional_positive_decimal(reference_entry_bid, "reference_entry_bid")
    spread_dec = _validate_optional_non_negative_decimal(spread_at_entry, "spread_at_entry")
    return ref_dec, spread_dec


def _validate_commission_currency(value) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("commission_currency must be a 3-letter alphabetic currency code.")
    normalized = value.strip().upper()
    if len(normalized) != 3 or not normalized.isascii() or not normalized.isalpha():
        raise ValueError("commission_currency must be a 3-letter alphabetic currency code.")
    return normalized


def _validate_commission_basis_value(value) -> CommissionBasis | None:
    if value is None:
        return None
    if isinstance(value, CommissionBasis):
        return value
    if isinstance(value, str):
        try:
            return CommissionBasis[value]
        except KeyError:
            try:
                return CommissionBasis(value)
            except ValueError as exc:
                raise ValueError("commission_basis must be a valid CommissionBasis.") from exc
    raise ValueError("commission_basis must be a valid CommissionBasis.")


def _validate_position_commission_metadata(
    entry_commission_money,
    exit_commission_money,
    total_commission_money,
    commission_currency,
    commission_basis,
    commission_rate,
) -> dict:
    """Validate optional broker commission metadata.

    Stage 3.4.3b.1 scope: entry-side commission accounting metadata only.
    Exit commission may be present only as a non-negative precomputed/reserved
    amount consistent with stored commission model metadata; exit deduction is
    not performed in this stage.
    """
    values = {
        "entry_commission_money": entry_commission_money,
        "exit_commission_money": exit_commission_money,
        "total_commission_money": total_commission_money,
        "commission_currency": commission_currency,
        "commission_basis": commission_basis,
        "commission_rate": commission_rate,
    }
    present = [key for key, value in values.items() if value is not None]
    if not present:
        return {key: None for key in values}

    required = {
        "entry_commission_money",
        "commission_currency",
        "commission_basis",
        "commission_rate",
    }
    missing = sorted(required.difference(present))
    if missing:
        raise ValueError(
            "Commission metadata is incomplete; missing: " + ", ".join(missing)
        )

    currency = _validate_commission_currency(commission_currency)
    basis = _validate_commission_basis_value(commission_basis)
    rate = _validate_optional_non_negative_decimal(commission_rate, "commission_rate")
    entry = _validate_optional_non_negative_decimal(entry_commission_money, "entry_commission_money")
    exit_money = _validate_optional_non_negative_decimal(exit_commission_money, "exit_commission_money")
    total = _validate_optional_non_negative_decimal(total_commission_money, "total_commission_money")

    if rate is None or entry is None or currency is None or basis is None:
        raise ValueError("Commission metadata is incomplete.")

    # Validate that basis/rate are a coherent commission model.
    CommissionModel(rate=rate, currency=currency, basis=basis)

    if total is not None:
        expected_total = entry if exit_money is None else (entry + exit_money)
        if total != expected_total:
            raise ValueError("total_commission_money must equal entry_commission_money plus exit_commission_money.")

    return {
        "entry_commission_money": entry,
        "exit_commission_money": exit_money,
        "total_commission_money": total,
        "commission_currency": currency,
        "commission_basis": basis,
        "commission_rate": rate,
    }


@dataclass
class Position:
    """Represent one simulated EUR/USD trading position.

    Quantity/unit invariants:
    - LEGACY_BASE_UNITS: `quantity` is the canonical legacy base-unit amount;
      it must be finite and > 0, and `volume_lots` must be None.
    - BROKER_LOTS_MT5: `volume_lots` is the canonical broker lot amount; it
      must be a finite Decimal > 0. `quantity` is compatibility-only and is kept
      synchronized to `float(volume_lots)`.
    - Never convert legacy base units to broker lots automatically.
    - Broker calculations must not use `quantity` as lot source.
    """

    position_id: int
    action: str
    entry_price: float
    quantity: float
    stop_loss_price: float | None = None
    quantity_mode: QuantityMode = QuantityMode.LEGACY_BASE_UNITS
    volume_lots: Decimal | None = None
    reference_entry_bid: Decimal | None = None
    spread_at_entry: Decimal | None = None
    entry_commission_money: Decimal | None = None
    exit_commission_money: Decimal | None = None
    total_commission_money: Decimal | None = None
    commission_currency: str | None = None
    commission_basis: CommissionBasis | None = None
    commission_rate: Decimal | None = None

    def __post_init__(self) -> None:
        self._validate_and_normalize_state()
        object.__setattr__(self, "_init_done", True)

    def _validate_and_normalize_state(self) -> None:
        mode = _validate_quantity_mode(self.quantity_mode)
        object.__setattr__(self, "quantity_mode", mode)

        ref_bid, spread = _validate_spread_metadata(
            getattr(self, "reference_entry_bid", None),
            getattr(self, "spread_at_entry", None),
        )
        object.__setattr__(self, "reference_entry_bid", ref_bid)
        object.__setattr__(self, "spread_at_entry", spread)
        has_spread_metadata = ref_bid is not None

        commission_fields = _validate_position_commission_metadata(
            getattr(self, "entry_commission_money", None),
            getattr(self, "exit_commission_money", None),
            getattr(self, "total_commission_money", None),
            getattr(self, "commission_currency", None),
            getattr(self, "commission_basis", None),
            getattr(self, "commission_rate", None),
        )
        for key, value in commission_fields.items():
            object.__setattr__(self, key, value)
        has_commission_metadata = any(value is not None for value in commission_fields.values())

        if mode is QuantityMode.LEGACY_BASE_UNITS:
            object.__setattr__(self, "quantity", _validate_legacy_quantity(self.quantity))
            if self.volume_lots is not None:
                raise ValueError("Legacy positions must not include volume_lots.")
            if has_spread_metadata:
                raise ValueError("Legacy positions must not include spread metadata.")
            if has_commission_metadata:
                raise ValueError("Legacy positions must not include commission metadata.")
            object.__setattr__(self, "volume_lots", None)
            object.__setattr__(self, "reference_entry_bid", None)
            object.__setattr__(self, "spread_at_entry", None)
            return

        if mode is QuantityMode.BROKER_LOTS_MT5:
            if self.volume_lots is None:
                raise ValueError("Broker-lot positions require volume_lots.")
            lots = _validate_broker_volume_lots(self.volume_lots)
            object.__setattr__(self, "volume_lots", lots)
            # Canonical source is volume_lots. quantity is compatibility-only and
            # must never diverge; normalize it from canonical lots. This also keeps
            # dataclasses.replace(..., volume_lots=...) from creating inconsistent
            # state when the old mirrored quantity is carried over.
            object.__setattr__(self, "quantity", float(lots))
            # Spread metadata is optional for broker positions. Stage 3.3.3b.1
            # intentionally does not enforce execution-price consistency with
            # reference_entry_bid + spread_at_entry; that is deferred to execution
            # wiring/canonical normalization in Stage 3.3.4.
            return

        raise ValueError("Unsupported quantity mode.")

    def __setattr__(self, key, value) -> None:
        if key == "_init_done":
            object.__setattr__(self, key, value)
            return
        if not getattr(self, "_init_done", False):
            object.__setattr__(self, key, value)
            return

        # Quantity-mode/spread-metadata/commission invariants are security/correctness
        # critical. Block direct mutation after construction.
        if key in {
            "quantity_mode",
            "quantity",
            "volume_lots",
            "reference_entry_bid",
            "spread_at_entry",
            "entry_commission_money",
            "exit_commission_money",
            "total_commission_money",
            "commission_currency",
            "commission_basis",
            "commission_rate",
        }:
            raise AttributeError(
                f"Position.{key} is immutable after construction; create a new Position."
            )

        object.__setattr__(self, key, value)


def _position_state_error(position, message: str) -> ValueError:
    position_id = getattr(position, "position_id", "?")
    return ValueError(f"Position {position_id} {message}")


def _validate_position_spread_metadata_state(position: Position, mode: QuantityMode) -> None:
    """Validate optional spread metadata without enforcing execution-price consistency."""
    reference_entry_bid = getattr(position, "reference_entry_bid", None)
    spread_at_entry = getattr(position, "spread_at_entry", None)

    has_ref = reference_entry_bid is not None
    has_spread = spread_at_entry is not None
    if has_ref != has_spread:
        raise _position_state_error(
            position,
            "has malformed spread metadata: reference_entry_bid and spread_at_entry must both be present or both be absent.",
        )
    if not has_ref:
        return

    if mode is QuantityMode.LEGACY_BASE_UNITS:
        raise _position_state_error(
            position, "has malformed legacy state: spread metadata must be None."
        )
    if mode is not QuantityMode.BROKER_LOTS_MT5:
        raise _position_state_error(position, "has unsupported quantity_mode.")

    if isinstance(reference_entry_bid, bool) or not isinstance(reference_entry_bid, Decimal):
        raise _position_state_error(position, "has invalid reference_entry_bid.")
    if not reference_entry_bid.is_finite() or reference_entry_bid <= 0:
        raise _position_state_error(position, "has invalid reference_entry_bid.")

    if isinstance(spread_at_entry, bool) or not isinstance(spread_at_entry, Decimal):
        raise _position_state_error(position, "has invalid spread_at_entry.")
    if not spread_at_entry.is_finite() or spread_at_entry < 0:
        raise _position_state_error(position, "has invalid spread_at_entry.")


def _validate_position_commission_metadata_state(position: Position, mode: QuantityMode) -> None:
    """Validate optional commission metadata without applying charges."""
    entry = getattr(position, "entry_commission_money", None)
    exit_money = getattr(position, "exit_commission_money", None)
    total = getattr(position, "total_commission_money", None)
    currency = getattr(position, "commission_currency", None)
    basis = getattr(position, "commission_basis", None)
    rate = getattr(position, "commission_rate", None)

    values = [entry, exit_money, total, currency, basis, rate]
    if all(value is None for value in values):
        return

    if mode is QuantityMode.LEGACY_BASE_UNITS:
        raise _position_state_error(
            position, "has malformed legacy state: commission metadata must be None."
        )
    if mode is not QuantityMode.BROKER_LOTS_MT5:
        raise _position_state_error(position, "has unsupported quantity_mode.")

    required = [entry, currency, basis, rate]
    if any(value is None for value in required):
        raise _position_state_error(position, "has incomplete commission metadata.")

    if isinstance(entry, bool) or not isinstance(entry, Decimal) or not entry.is_finite() or entry < 0:
        raise _position_state_error(position, "has invalid entry_commission_money.")
    if exit_money is not None and (
        isinstance(exit_money, bool) or not isinstance(exit_money, Decimal) or not exit_money.is_finite() or exit_money < 0
    ):
        raise _position_state_error(position, "has invalid exit_commission_money.")
    if total is not None and (
        isinstance(total, bool) or not isinstance(total, Decimal) or not total.is_finite() or total < 0
    ):
        raise _position_state_error(position, "has invalid total_commission_money.")
    if not isinstance(currency, str) or len(currency) != 3 or not currency.isascii() or not currency.isalpha() or currency != currency.upper():
        raise _position_state_error(position, "has invalid commission_currency.")
    if not isinstance(basis, CommissionBasis):
        raise _position_state_error(position, "has invalid commission_basis.")
    if isinstance(rate, bool) or not isinstance(rate, Decimal) or not rate.is_finite() or rate < 0:
        raise _position_state_error(position, "has invalid commission_rate.")

    try:
        CommissionModel(rate=rate, currency=currency, basis=basis)
    except Exception:
        raise _position_state_error(position, "has invalid commission metadata.")

    if total is not None:
        expected_total = entry if exit_money is None else (entry + exit_money)
        if total != expected_total:
            raise _position_state_error(position, "has inconsistent total_commission_money.")


def _validate_position_state_for_account(position: Position) -> QuantityMode:
    """Validate a position's quantity-mode invariants for account-level checks.

    This mirrors defensive boundary checks without importing risk-layer validators,
    avoiding dependency cycles. It rejects malformed/corrupted state, including
    state created through direct object.__setattr__ bypasses.
    """
    if not isinstance(position, Position):
        raise ValueError("Open position must be a Position.")

    mode = getattr(position, "quantity_mode", None)
    if not isinstance(mode, QuantityMode):
        raise _position_state_error(position, "has invalid quantity_mode.")

    quantity = getattr(position, "quantity", None)
    if isinstance(quantity, bool) or not isinstance(quantity, (int, float)):
        raise _position_state_error(position, "has invalid quantity.")
    if not math.isfinite(quantity) or quantity <= 0:
        raise _position_state_error(position, "has invalid quantity.")

    volume_lots = getattr(position, "volume_lots", None)
    if mode is QuantityMode.LEGACY_BASE_UNITS:
        if volume_lots is not None:
            raise _position_state_error(
                position, "has malformed legacy state: volume_lots must be None."
            )
        _validate_position_spread_metadata_state(position, mode)
        _validate_position_commission_metadata_state(position, mode)
        return mode

    if mode is QuantityMode.BROKER_LOTS_MT5:
        if isinstance(volume_lots, bool) or not isinstance(volume_lots, Decimal):
            raise _position_state_error(position, "has invalid broker volume_lots.")
        if not volume_lots.is_finite() or volume_lots <= 0:
            raise _position_state_error(position, "has invalid broker volume_lots.")
        # quantity is compatibility-only; reject corrupted mirror state.
        if float(volume_lots) != float(quantity):
            raise _position_state_error(
                position,
                "has malformed broker state: quantity mirror does not match volume_lots.",
            )
        _validate_position_spread_metadata_state(position, mode)
        _validate_position_commission_metadata_state(position, mode)
        return mode

    raise _position_state_error(position, "has unsupported quantity_mode.")


def validate_account_quantity_mode(account: "Account") -> QuantityMode | None:
    """Validate account quantity-mode invariant before account-consuming operations.

    Invariant:
    - account.quantity_mode is None or a valid QuantityMode.
    - every open position is a valid Position with valid quantity-mode invariants.
    - all open positions share the same quantity_mode.
    - if open positions exist, account.quantity_mode must be established and match.
    - mixed legacy/broker positions are rejected; corrupted state is rejected.

    Backward-compatibility side effect (intentional):
    - When an Account has valid open positions but quantity_mode is None, this
      validator establishes account.quantity_mode from those validated positions.
    - This side effect only occurs after positions are validated and a consistent
      mode is established; invalid or mixed positions do not establish a mode.
    - An already-established sticky mode is never silently changed.

    The account mode is sticky: callers must not reset it when positions close.
    """
    if not isinstance(account, Account):
        raise ValueError("Account must be an Account.")

    mode = getattr(account, "quantity_mode", None)
    if mode is not None and not isinstance(mode, QuantityMode):
        raise ValueError("Account quantity_mode must be None or a valid QuantityMode.")

    open_positions = getattr(account, "open_positions", None)
    if not isinstance(open_positions, list):
        raise ValueError("Account open_positions must be a list.")

    established_mode: QuantityMode | None = mode
    for position in open_positions:
        position_mode = _validate_position_state_for_account(position)

        if established_mode is None:
            # Existing positions establish the account mode. This handles legacy
            # Account construction patterns where open positions are supplied but
            # quantity_mode was not explicitly provided. Defer assignment until all
            # positions are validated so failed validation never mutates account mode.
            established_mode = position_mode
        elif position_mode is not established_mode:
            raise ValueError(
                "Account has mixed position quantity modes; "
                f"expected {established_mode.value}, got {position_mode.value}."
            )

    # Intentional backward-compatibility side effect: establish mode only after
    # full validation succeeds.
    if mode is None and established_mode is not None:
        account.quantity_mode = established_mode

    if mode is not None and established_mode is not None and mode is not established_mode:
        # Defensive: should be unreachable given checks above.
        raise ValueError("Account quantity_mode does not match open position modes.")

    return established_mode


@dataclass
class Account:
    """Track the balance and positions of a simulated trading account."""

    balance: float = INITIAL_BALANCE
    open_positions: list[Position] = field(default_factory=list)
    closed_positions: list[dict] = field(default_factory=list)
    next_position_id: int = 1
    quantity_mode: QuantityMode | None = None
    account_currency: str | None = None


def _validate_account_currency(account_currency) -> str | None:
    if account_currency is None:
        return None
    if not isinstance(account_currency, str):
        raise ValueError("account_currency must be a 3-letter alphabetic currency code.")
    normalized = account_currency.strip().upper()
    if len(normalized) != 3 or not normalized.isascii() or not normalized.isalpha():
        raise ValueError("account_currency must be a 3-letter alphabetic currency code.")
    return normalized


def create_account(
    initial_balance: float = INITIAL_BALANCE,
    account_currency: str | None = None,
) -> Account:
    """Create an account with a validated starting balance."""

    if initial_balance <= 0:
        raise ValueError("Initial balance must be greater than zero.")

    return Account(
        balance=initial_balance,
        quantity_mode=None,
        account_currency=_validate_account_currency(account_currency),
    )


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

    quantity = _validate_legacy_quantity(quantity)

    if stop_loss_price is not None:
        if stop_loss_price <= 0:
            raise ValueError("Stop-loss price must be greater than zero.")

        if action == "BUY" and stop_loss_price >= entry_price:
            raise ValueError("BUY stop-loss must be below the entry price.")

        if action == "SELL" and stop_loss_price <= entry_price:
            raise ValueError("SELL stop-loss must be above the entry price.")

    # Enforce account-level quantity-mode invariant before mutating the account.
    # open_position is legacy-only: it may establish LEGACY_BASE_UNITS but must
    # never operate on a BROKER_LOTS_MT5 account.
    account_mode_before_validation = account.quantity_mode
    try:
        account_mode = validate_account_quantity_mode(account)
        if account_mode is QuantityMode.BROKER_LOTS_MT5:
            raise ValueError(
                "Cannot open legacy position on BROKER_LOTS_MT5 account."
            )

        position = Position(
            position_id=account.next_position_id,
            action=action,
            entry_price=entry_price,
            quantity=quantity,
            stop_loss_price=stop_loss_price,
            quantity_mode=QuantityMode.LEGACY_BASE_UNITS,
            volume_lots=None,
        )
    except Exception:
        # No account mutation has occurred; restore any validator-established mode.
        account.quantity_mode = account_mode_before_validation
        raise

    account.open_positions.append(position)
    account.next_position_id += 1
    # Sticky mode: opening the first legacy position establishes the mode and it
    # must not be reset when the last position is later closed.
    account.quantity_mode = QuantityMode.LEGACY_BASE_UNITS

    return position


def open_broker_position(
    account: Account,
    action: str,
    entry_price: float,
    volume_lots,
    stop_loss_price: float | None,
    broker_spec: BrokerSymbolSpec,
    reference_entry_bid: Decimal | None = None,
    spread_at_entry: Decimal | None = None,
    commission_model: CommissionModel | None = None,
    account_currency: str | None = None,
) -> Position:
    """Record a validated broker-lot position in the account.

    This is an account mutation primitive for BROKER_LOTS_MT5 positions. It does
    not perform sizing, risk approval, order recording, or P&L handling.
    Explicit volume_lots is validated strictly and never rounded/floored.

    entry_price is the actual execution fill. stop_loss_price is the BID
    reference stop trigger. Optional spread metadata may be supplied only for
    broker positions and must be supplied/omitted together.

    Stage 3.4.3b.1 (entry commission, additive):
    - Optional commission_model may be supplied. None or zero-rate commission
      preserves existing behavior.
    - Non-zero commission requires explicit account currency; it is never
      inferred from broker symbol profit currency.
    - Entry commission is calculated from canonical volume_lots after validation.
    - Entry commission deduction and position creation are atomic; any failure
      leaves account balance/positions/id/mode unchanged.
    - Commission metadata stored on Position is sufficient for later exit
      commission calculation. Exit commission is not deducted in this stage.

    Stage 3.3.4 contract:
    - Canonical execution-price consistency is validated defensively.
    - For spread-aware positions, entry_price must be exactly consistent with
      reference_entry_bid/spread_at_entry (BUY: ref+spread, SELL: ref) using
      exact Decimal comparison. No approximate float tolerance is used.
    """
    if not isinstance(account, Account):
        raise ValueError("Account must be an Account.")
    if not isinstance(broker_spec, BrokerSymbolSpec):
        raise ValueError("broker_spec must be a BrokerSymbolSpec.")

    action = action.upper()
    if action not in ("BUY", "SELL"):
        raise ValueError("Action must be BUY or SELL.")

    if isinstance(entry_price, bool):
        raise ValueError("Entry price must be a finite number.")
    if isinstance(entry_price, Decimal):
        entry_dec = entry_price
    elif isinstance(entry_price, (int, float)):
        if not math.isfinite(entry_price):
            raise ValueError("Entry price must be a finite number.")
        entry_dec = Decimal(str(entry_price))
    else:
        raise ValueError("Entry price must be a finite number.")

    if not entry_dec.is_finite():
        raise ValueError("Entry price must be a finite number.")
    if entry_dec <= 0:
        raise ValueError("Entry price must be greater than zero.")

    canonical_volume = _validate_broker_position_volume(volume_lots, broker_spec)
    ref_bid_dec, spread_dec = _validate_spread_metadata(reference_entry_bid, spread_at_entry)
    has_spread_metadata = ref_bid_dec is not None

    explicit_account_currency = _validate_account_currency(account_currency)
    if explicit_account_currency is not None and getattr(account, "account_currency", None) is not None:
        existing_account_currency = _validate_account_currency(getattr(account, "account_currency", None))
        if existing_account_currency != explicit_account_currency:
            raise ValueError("account_currency does not match account.account_currency.")

    resolved_account_currency = explicit_account_currency or _validate_account_currency(
        getattr(account, "account_currency", None)
    )

    entry_commission_money = None
    exit_commission_money = None
    total_commission_money = None
    commission_currency = None
    commission_basis = None
    commission_rate = None

    if commission_model is not None:
        if not isinstance(commission_model, CommissionModel):
            raise ValueError("commission_model must be a CommissionModel.")
        commission_model = CommissionModel(
            rate=commission_model.rate,
            currency=commission_model.currency,
            basis=commission_model.basis,
        )
        commission_rate = commission_model.rate
        commission_currency = commission_model.currency
        commission_basis = commission_model.basis
        if commission_rate > 0 and resolved_account_currency is None:
            raise ValueError("account_currency is required for non-zero commission.")
        if resolved_account_currency is not None and commission_currency != resolved_account_currency:
            raise ValueError("commission currency must match account currency.")
        entry_commission_money = calculate_entry_commission(canonical_volume, commission_model)
        # Stage 3.4.3b.1: reserve/record full metadata for later exit accounting;
        # do not deduct exit commission now.
        exit_commission_money = Decimal("0")
        total_commission_money = entry_commission_money + exit_commission_money

    if stop_loss_price is not None:
        if isinstance(stop_loss_price, bool) or not isinstance(stop_loss_price, (int, float)):
            raise ValueError("Stop-loss price must be a finite number.")
        if not math.isfinite(stop_loss_price):
            raise ValueError("Stop-loss price must be a finite number.")
        if stop_loss_price <= 0:
            raise ValueError("Stop-loss price must be greater than zero.")
        stop_dec = Decimal(str(stop_loss_price))
        # For spread-aware positions, stop_loss_price is a BID reference trigger
        # and must be validated against the BID reference, not ASK execution fill.
        stop_reference = ref_bid_dec if has_spread_metadata else entry_dec
        if action == "BUY" and stop_dec >= stop_reference:
            raise ValueError("BUY stop-loss must be below the entry price.")
        if action == "SELL" and stop_dec <= stop_reference:
            raise ValueError("SELL stop-loss must be above the entry price.")
    else:
        stop_dec = None

    # Stage 3.3.4 defensive execution-price consistency checks. These protect the
    # account boundary from contradictory broker-position inputs. They use exact
    # Decimal comparisons and do not require spread metadata for legacy/no-spread.
    if has_spread_metadata:
        if ref_bid_dec is None or spread_dec is None:
            raise ValueError("Spread metadata is incomplete.")
        if not ref_bid_dec.is_finite() or ref_bid_dec <= 0:
            raise ValueError("reference_entry_bid must be finite and positive.")
        if not spread_dec.is_finite() or spread_dec < 0:
            raise ValueError("spread_at_entry must be finite and non-negative.")
        expected_entry = ref_bid_dec + spread_dec if action == "BUY" else ref_bid_dec
        if entry_dec != expected_entry:
            raise ValueError(
                "Spread-aware broker position entry_price is inconsistent with reference_entry_bid/spread_at_entry."
            )
        if stop_dec is not None and stop_dec == ref_bid_dec:
            # Direction checks above already reject equal; keep explicit guard.
            raise ValueError("Stop-loss must not equal reference entry BID.")

    # Validate account invariant before any mutation. This rejects mixed-mode,
    # corrupted, and non-Position state. It may intentionally establish mode for
    # legacy-compatible unset-mode accounts with valid positions, but we reject
    # any established legacy mode below before mutating.
    account_mode_before_validation = account.quantity_mode
    try:
        account_mode = validate_account_quantity_mode(account)
        if account_mode is QuantityMode.LEGACY_BASE_UNITS:
            raise ValueError("Cannot open broker position on LEGACY_BASE_UNITS account.")
        if account_mode is not None and account_mode is not QuantityMode.BROKER_LOTS_MT5:
            raise ValueError("Account quantity_mode is incompatible for broker positions.")

        position = Position(
            position_id=account.next_position_id,
            action=action,
            entry_price=float(entry_dec),
            quantity=float(canonical_volume),
            stop_loss_price=stop_loss_price,
            quantity_mode=QuantityMode.BROKER_LOTS_MT5,
            volume_lots=canonical_volume,
            reference_entry_bid=ref_bid_dec,
            spread_at_entry=spread_dec,
            entry_commission_money=entry_commission_money,
            exit_commission_money=exit_commission_money,
            total_commission_money=total_commission_money,
            commission_currency=commission_currency,
            commission_basis=commission_basis,
            commission_rate=commission_rate,
        )
    except Exception:
        # No account mutation has occurred; restore any validator-established mode.
        account.quantity_mode = account_mode_before_validation
        raise

    # All validations succeeded; mutate account atomically for this primitive.
    snapshot = {
        "balance": account.balance,
        "next_position_id": account.next_position_id,
        "quantity_mode": account.quantity_mode,
        "open_positions": list(account.open_positions),
        "closed_positions": list(account.closed_positions),
        "account_currency": getattr(account, "account_currency", None),
    }
    try:
        with localcontext() as decimal_ctx:
            decimal_ctx.prec = 28
            balance_dec = _validate_account_balance_decimal(account)
            entry_commission_dec = (
                Decimal("0") if entry_commission_money is None else entry_commission_money
            )
            if not isinstance(entry_commission_dec, Decimal) or not entry_commission_dec.is_finite() or entry_commission_dec < 0:
                raise ValueError("entry_commission_money must be a finite non-negative number.")
            new_balance_dec = balance_dec - entry_commission_dec
            if not new_balance_dec.is_finite():
                raise ValueError("Resulting account balance must be finite.")
        new_balance = float(new_balance_dec)
        if not math.isfinite(new_balance):
            raise ValueError("Resulting account balance must be finite.")

        account.balance = new_balance
        account.open_positions.append(position)
        account.next_position_id += 1
        account.quantity_mode = QuantityMode.BROKER_LOTS_MT5
        if resolved_account_currency is not None and getattr(account, "account_currency", None) is None:
            account.account_currency = resolved_account_currency
    except Exception:
        account.balance = snapshot["balance"]
        account.next_position_id = snapshot["next_position_id"]
        account.quantity_mode = snapshot["quantity_mode"]
        account.open_positions = snapshot["open_positions"]
        account.closed_positions = snapshot["closed_positions"]
        account.account_currency = snapshot["account_currency"]
        raise

    return position


def _coerce_exit_price_decimal(exit_price) -> Decimal:
    if isinstance(exit_price, bool) or not isinstance(exit_price, (int, float, Decimal)):
        raise ValueError("Exit price must be a finite number.")
    if isinstance(exit_price, Decimal):
        dec = exit_price
    elif isinstance(exit_price, (int, float)):
        if not math.isfinite(exit_price):
            raise ValueError("Exit price must be a finite number.")
        dec = Decimal(str(exit_price))
    else:
        dec = Decimal(str(exit_price))
    if not dec.is_finite():
        raise ValueError("Exit price must be a finite number.")
    if dec <= 0:
        raise ValueError("Exit price must be greater than zero.")
    return dec


def _validate_exit_price(exit_price) -> float:
    return float(_coerce_exit_price_decimal(exit_price))


def calculate_position_pnl(
    position: Position,
    current_price: float,
) -> float:
    """Calculate simplified unrealized P&L for a EUR/USD position.

    Legacy path only: uses `position.quantity` for LEGACY_BASE_UNITS.
    """
    # Defensive boundary validation: reject malformed/corrupted position state.
    _validate_position_state_for_account(position)
    if position.quantity_mode is not QuantityMode.LEGACY_BASE_UNITS:
        raise ValueError("Legacy P&L calculation requires LEGACY_BASE_UNITS position.")

    current_price = _validate_exit_price(current_price)

    # This simplified model treats quantity as EUR units.
    price_change = current_price - position.entry_price

    if position.action == "SELL":
        price_change = -price_change

    return price_change * position.quantity


def _validate_broker_monetary_context(ctx: MonetaryContext) -> MonetaryContext:
    ctx = validate_monetary_context(ctx)
    if ctx.mode is not QuantityMode.BROKER_LOTS_MT5:
        raise ValueError("BROKER_LOTS_MT5 MonetaryContext is required.")
    if ctx.broker_spec is None or not isinstance(ctx.broker_spec, BrokerSymbolSpec):
        raise ValueError("broker_spec must be a BrokerSymbolSpec.")
    return ctx


def _validate_account_balance_decimal(account: Account) -> Decimal:
    balance = getattr(account, "balance", None)
    if isinstance(balance, bool) or not isinstance(balance, (int, float, Decimal)):
        raise ValueError("Account balance must be a finite number.")
    balance_dec = Decimal(str(balance))
    if not balance_dec.is_finite():
        raise ValueError("Account balance must be a finite number.")
    return balance_dec


def _get_position_commission_close_accounting(
    position: Position, account: Account
) -> dict:
    """Return validated commission close-accounting inputs from position metadata.

    No commission metadata => all None. Metadata present => reconstruct and
    validate CommissionModel from immutable position metadata, validate currency
    match against account.account_currency when present, and return Decimal values.
    """
    entry = getattr(position, "entry_commission_money", None)
    exit_money_meta = getattr(position, "exit_commission_money", None)
    total_meta = getattr(position, "total_commission_money", None)
    currency = getattr(position, "commission_currency", None)
    basis = getattr(position, "commission_basis", None)
    rate = getattr(position, "commission_rate", None)

    values = [entry, exit_money_meta, total_meta, currency, basis, rate]
    if all(value is None for value in values):
        return {
            "has_commission_model": False,
            "entry_commission_money": None,
            "exit_commission_money": None,
            "total_commission_money": None,
            "net_pnl_money": None,
            "commission_currency": None,
            "commission_basis": None,
            "commission_rate": None,
            "commission_model": None,
        }

    # Re-validate state defensively before mutation.
    _validate_position_commission_metadata_state(position, QuantityMode.BROKER_LOTS_MT5)

    if not isinstance(currency, str):
        raise _position_state_error(position, "has invalid commission_currency.")
    if not isinstance(basis, CommissionBasis):
        raise _position_state_error(position, "has invalid commission_basis.")
    if not isinstance(rate, Decimal) or isinstance(rate, bool) or not rate.is_finite() or rate < 0:
        raise _position_state_error(position, "has invalid commission_rate.")
    if not isinstance(entry, Decimal) or isinstance(entry, bool) or not entry.is_finite() or entry < 0:
        raise _position_state_error(position, "has invalid entry_commission_money.")

    model = CommissionModel(rate=rate, currency=currency, basis=basis)

    account_currency = _validate_account_currency(getattr(account, "account_currency", None))
    if account_currency is not None and model.currency != account_currency:
        raise ValueError("commission currency must match account currency.")

    return {
        "has_commission_model": True,
        "entry_commission_money": entry,
        "commission_currency": model.currency,
        "commission_basis": model.basis,
        "commission_rate": model.rate,
        "commission_model": model,
    }


def calculate_broker_position_pnl_money(
    position: Position,
    exit_price,
    ctx: MonetaryContext,
) -> Decimal:
    """Calculate broker-lot monetary P&L using canonical volume_lots.

    Broker P&L must never use the legacy quantity mirror. For spread-aware
    broker positions with reference_entry_bid/spread_at_entry metadata, P&L uses
    calculate_spread_aware_pnl_money() on BID reference prices so the canonical
    execution price is preserved exactly (no rounded float entry_price). For
    broker positions without spread metadata, the existing no-spread calculation
    is preserved exactly.
    """
    ctx = _validate_broker_monetary_context(ctx)

    mode = _validate_position_state_for_account(position)
    if mode is not QuantityMode.BROKER_LOTS_MT5:
        raise ValueError("Broker P&L calculation requires BROKER_LOTS_MT5 position.")

    exit_dec = _coerce_exit_price_decimal(exit_price)

    reference_entry_bid = getattr(position, "reference_entry_bid", None)
    spread_at_entry = getattr(position, "spread_at_entry", None)
    has_spread_metadata = reference_entry_bid is not None and spread_at_entry is not None

    # Canonical broker quantity only. Never use position.quantity.
    if has_spread_metadata:
        return calculate_spread_aware_pnl_money(
            action=position.action,
            entry_bid=reference_entry_bid,
            exit_bid=exit_dec,
            quantity=position.volume_lots,
            ctx=ctx,
            spread_model=SpreadModel(spread_at_entry),
        )

    return calculate_pnl_money(
        action=position.action,
        entry_price=position.entry_price,
        exit_price=exit_dec,
        quantity=position.volume_lots,
        ctx=ctx,
    )


def calculate_broker_position_unrealized_pnl_money(
    position: Position,
    current_price,
    ctx: MonetaryContext,
) -> Decimal:
    """Calculate unrealized broker-lot monetary P&L at a current market price.

    Treats current_price as a hypothetical exit price and delegates to
    calculate_broker_position_pnl_money() to avoid duplicating monetary formulas.
    Stop-loss is not required.
    """
    return calculate_broker_position_pnl_money(position, current_price, ctx)


def calculate_broker_unrealized_pnl_money(
    account: Account,
    current_price,
    ctx: MonetaryContext,
) -> Decimal:
    """Calculate total unrealized broker-lot monetary P&L for an account.

    Assumes all open broker positions belong to the same broker symbol and
    monetary context as `ctx`. Current model does not support per-position
    symbols or multi-symbol price maps.
    """
    if not isinstance(account, Account):
        raise ValueError("Account must be an Account.")

    account_mode_before = getattr(account, "quantity_mode", None)
    if account_mode_before is not QuantityMode.BROKER_LOTS_MT5:
        # Read-only API: do not allow validate_account_quantity_mode() to
        # establish or mutate an unset/invalid/legacy mode.
        raise ValueError("Account quantity_mode must be BROKER_LOTS_MT5.")

    ctx = _validate_broker_monetary_context(ctx)
    _validate_exit_price(current_price)

    open_positions = getattr(account, "open_positions", None)
    if not isinstance(open_positions, list):
        raise ValueError("Account open_positions must be a list.")
    closed_positions = getattr(account, "closed_positions", None)
    if not isinstance(closed_positions, list):
        raise ValueError("Account closed_positions must be a list.")

    account_mode = validate_account_quantity_mode(account)
    if account_mode is not QuantityMode.BROKER_LOTS_MT5:
        raise ValueError("Account quantity_mode must be BROKER_LOTS_MT5.")
    if getattr(account, "quantity_mode", None) != account_mode_before:
        # Defensive guard: read-only API must not mutate account mode.
        account.quantity_mode = account_mode_before
        raise ValueError("Read-only broker P&L calculation must not mutate account quantity_mode.")

    with localcontext() as decimal_ctx:
        decimal_ctx.prec = 28
        total = Decimal("0")
        for position in open_positions:
            total += calculate_broker_position_unrealized_pnl_money(
                position, current_price, ctx
            )

    if not total.is_finite():
        raise ValueError("Unrealized P&L result must be finite.")
    return total


def estimate_broker_position_exit_commission_money(
    position: Position,
    account: Account | None = None,
) -> Decimal:
    """Estimate unpaid exit commission for an open broker position.

    Uses canonical volume_lots and immutable commission metadata stored on the
    position. Positions without commission metadata contribute Decimal("0").
    Entry commission is never deducted again by this read-only helper.
    """
    if not isinstance(position, Position):
        raise ValueError("Position must be a Position.")

    mode = _validate_position_state_for_account(position)
    if mode is not QuantityMode.BROKER_LOTS_MT5:
        raise ValueError("Broker exit commission estimation requires BROKER_LOTS_MT5 position.")

    account_for_validation = account if isinstance(account, Account) else Account()
    if not isinstance(account, Account):
        # Metadata/currency validation only needs position metadata; avoid mutating
        # caller state. account_currency defaults to None and is permitted when
        # commission metadata is internally consistent.
        account_for_validation.account_currency = None

    commission_accounting = _get_position_commission_close_accounting(position, account_for_validation)
    if not commission_accounting["has_commission_model"]:
        return Decimal("0")

    exit_commission = calculate_exit_commission(
        position.volume_lots, commission_accounting["commission_model"]
    )
    if (
        not isinstance(exit_commission, Decimal)
        or isinstance(exit_commission, bool)
        or not exit_commission.is_finite()
        or exit_commission < 0
    ):
        raise ValueError("exit_commission_money must be a finite non-negative Decimal.")
    return exit_commission


def calculate_broker_estimated_exit_commission_money(
    account: Account,
) -> Decimal:
    """Sum estimated unpaid exit commission across open broker positions.

    Read-only. Returns Decimal("0") when no open positions carry commission
    metadata. Corrupted/invalid commission metadata fails closed.
    """
    if not isinstance(account, Account):
        raise ValueError("Account must be an Account.")

    account_mode_before = getattr(account, "quantity_mode", None)
    if account_mode_before is not QuantityMode.BROKER_LOTS_MT5:
        raise ValueError("Account quantity_mode must be BROKER_LOTS_MT5.")

    open_positions = getattr(account, "open_positions", None)
    if not isinstance(open_positions, list):
        raise ValueError("Account open_positions must be a list.")
    closed_positions = getattr(account, "closed_positions", None)
    if not isinstance(closed_positions, list):
        raise ValueError("Account closed_positions must be a list.")

    account_mode = validate_account_quantity_mode(account)
    if account_mode is not QuantityMode.BROKER_LOTS_MT5:
        raise ValueError("Account quantity_mode must be BROKER_LOTS_MT5.")
    if getattr(account, "quantity_mode", None) != account_mode_before:
        account.quantity_mode = account_mode_before
        raise ValueError(
            "Read-only broker exit commission calculation must not mutate account quantity_mode."
        )

    with localcontext() as decimal_ctx:
        decimal_ctx.prec = 28
        total = Decimal("0")
        for position in open_positions:
            total += estimate_broker_position_exit_commission_money(position, account)

    if not total.is_finite() or total < 0:
        raise ValueError("Estimated exit commission result must be a finite non-negative Decimal.")
    return total


def calculate_broker_liquidation_equity_money(
    account: Account,
    current_price,
    ctx: MonetaryContext,
) -> Decimal:
    """Calculate broker liquidation equity using the approved 3.4.3d formula.

    liquidation_equity =
        account_balance
        + total_unrealized_gross_pnl
        - total_estimated_exit_commission

    Entry commission has already been deducted from account balance and is never
    deducted again. Only unpaid exit commission is reserved. Gross unrealized
    P&L calculations are reused unchanged.
    """
    if not isinstance(account, Account):
        raise ValueError("Account must be an Account.")

    account_mode_before = getattr(account, "quantity_mode", None)
    if account_mode_before is not QuantityMode.BROKER_LOTS_MT5:
        raise ValueError("Account quantity_mode must be BROKER_LOTS_MT5.")

    balance_dec = _validate_account_balance_decimal(account)
    unrealized = calculate_broker_unrealized_pnl_money(account, current_price, ctx)
    estimated_exit_commission = calculate_broker_estimated_exit_commission_money(account)

    if getattr(account, "quantity_mode", None) != account_mode_before:
        account.quantity_mode = account_mode_before
        raise ValueError(
            "Read-only broker liquidation equity calculation must not mutate account quantity_mode."
        )

    with localcontext() as decimal_ctx:
        decimal_ctx.prec = 28
        liquidation_equity = balance_dec + unrealized - estimated_exit_commission

    if not liquidation_equity.is_finite():
        raise ValueError("Liquidation equity result must be finite.")
    return liquidation_equity


def calculate_broker_equity_money(
    account: Account,
    current_price,
    ctx: MonetaryContext,
) -> Decimal:
    """Calculate broker account equity as balance plus unrealized P&L.

    Equity = Decimal(str(account.balance)) + total unrealized P&L
    Returns Decimal; does not mutate account state.
    """
    if not isinstance(account, Account):
        raise ValueError("Account must be an Account.")

    account_mode_before = getattr(account, "quantity_mode", None)
    if account_mode_before is not QuantityMode.BROKER_LOTS_MT5:
        raise ValueError("Account quantity_mode must be BROKER_LOTS_MT5.")

    balance_dec = _validate_account_balance_decimal(account)
    unrealized = calculate_broker_unrealized_pnl_money(account, current_price, ctx)

    if getattr(account, "quantity_mode", None) != account_mode_before:
        account.quantity_mode = account_mode_before
        raise ValueError("Read-only broker equity calculation must not mutate account quantity_mode.")

    with localcontext() as decimal_ctx:
        decimal_ctx.prec = 28
        equity = balance_dec + unrealized

    if not equity.is_finite():
        raise ValueError("Equity result must be finite.")
    return equity


def calculate_unrealized_pnl(
    account: Account,
    current_price: float,
) -> float:
    """Calculate the combined unrealized P&L of open positions."""

    validate_account_quantity_mode(account)

    return sum(
        calculate_position_pnl(position, current_price)
        for position in account.open_positions
    )


def calculate_equity(
    account: Account,
    current_price: float,
) -> float:
    """Calculate account equity, including open-position P&L."""

    validate_account_quantity_mode(account)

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

    current_price = _validate_exit_price(current_price)

    # Validate full account state before mutating it. This detects direct
    # append/corruption of mixed or malformed positions.
    validate_account_quantity_mode(account)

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

    # Sticky account mode invariant: closing the last open position must NOT
    # reset account.quantity_mode.
    return pnl


def close_broker_position(
    account: Account,
    position_id: int,
    exit_price,
    ctx: MonetaryContext,
) -> Decimal:
    """Close a broker-lot position and update account balance by monetary P&L.

    Uses canonical Position.volume_lots and risk.monetary.calculate_pnl_money().
    pnl_money remains gross price P&L. Exit commission is deducted exactly once
    at close when position commission metadata is present. Entry commission is
    never deducted again.
    """
    if not isinstance(account, Account):
        raise ValueError("Account must be an Account.")

    ctx = _validate_broker_monetary_context(ctx)

    exit_price_dec = _coerce_exit_price_decimal(exit_price)
    exit_price_valid = float(exit_price_dec)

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

    # Validate/calculate all accounting inputs before any account mutation.
    pnl_money = calculate_broker_position_pnl_money(position, exit_price_dec, ctx)
    commission_accounting = _get_position_commission_close_accounting(position, account)

    with localcontext() as decimal_ctx:
        decimal_ctx.prec = 28
        if not isinstance(pnl_money, Decimal) or not pnl_money.is_finite():
            raise ValueError("pnl_money must be a finite Decimal.")

        if not commission_accounting["has_commission_model"]:
            entry_commission_money = None
            exit_commission_money = None
            total_commission_money = None
            net_pnl_money = None
            commission_currency = None
            commission_basis = None
            commission_rate = None
        else:
            model = commission_accounting["commission_model"]
            entry_commission_money = commission_accounting["entry_commission_money"]
            exit_commission_money = calculate_exit_commission(position.volume_lots, model)
            if not isinstance(exit_commission_money, Decimal) or not exit_commission_money.is_finite() or exit_commission_money < 0:
                raise ValueError("exit_commission_money must be a finite non-negative Decimal.")
            total_commission_money = entry_commission_money + exit_commission_money
            net_pnl_money = pnl_money - entry_commission_money - exit_commission_money
            if not total_commission_money.is_finite() or total_commission_money < 0:
                raise ValueError("total_commission_money must be a finite non-negative Decimal.")
            if not net_pnl_money.is_finite():
                raise ValueError("net_pnl_money must be a finite Decimal.")
            commission_currency = commission_accounting["commission_currency"]
            commission_basis = commission_accounting["commission_basis"]
            commission_rate = commission_accounting["commission_rate"]

        balance_dec = _validate_account_balance_decimal(account)
        exit_commission_for_balance = (
            Decimal("0") if exit_commission_money is None else exit_commission_money
        )
        new_balance_dec = balance_dec + pnl_money - exit_commission_for_balance
        if not new_balance_dec.is_finite():
            raise ValueError("Resulting account balance must be finite.")

    new_balance = float(new_balance_dec)
    if not math.isfinite(new_balance):
        raise ValueError("Resulting account balance must be finite.")

    closed_record = {
        "position_id": position.position_id,
        "action": position.action,
        "entry_price": position.entry_price,
        "exit_price": (
            exit_price
            if isinstance(exit_price, Decimal) and exit_price.is_finite() and exit_price > 0
            else exit_price_valid
        ),
        "quantity_mode": QuantityMode.BROKER_LOTS_MT5.value,
        "volume_lots": position.volume_lots,
        "pnl_money": pnl_money,
        "entry_commission_money": entry_commission_money,
        "exit_commission_money": exit_commission_money,
        "total_commission_money": total_commission_money,
        "net_pnl_money": net_pnl_money,
        "commission_currency": commission_currency,
        "commission_basis": commission_basis,
        "commission_rate": commission_rate,
    }

    snapshot = {
        "balance": account.balance,
        "open_positions": list(account.open_positions),
        "closed_positions": list(account.closed_positions),
        "quantity_mode": account.quantity_mode,
        "next_position_id": account.next_position_id,
        "account_currency": getattr(account, "account_currency", None),
    }

    try:
        account.balance = new_balance
        account.open_positions.remove(position)
        account.closed_positions.append(closed_record)
        # Sticky mode: never reset after last broker position closes.
        account.quantity_mode = QuantityMode.BROKER_LOTS_MT5
    except Exception:
        account.balance = snapshot["balance"]
        account.open_positions = snapshot["open_positions"]
        account.closed_positions = snapshot["closed_positions"]
        account.quantity_mode = snapshot["quantity_mode"]
        account.next_position_id = snapshot["next_position_id"]
        account.account_currency = snapshot["account_currency"]
        raise

    return pnl_money
