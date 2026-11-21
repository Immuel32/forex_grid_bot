import math
from dataclasses import dataclass, field
from decimal import Decimal

from config.broker_spec import (
    BrokerSymbolSpec,
    is_volume_above_maximum,
    is_volume_below_minimum,
    is_volume_on_step,
    validate_volume_finite_and_positive,
)
from config.quantity import QuantityMode
from config.settings import INITIAL_BALANCE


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

    def __post_init__(self) -> None:
        self._validate_and_normalize_state()
        object.__setattr__(self, "_init_done", True)

    def _validate_and_normalize_state(self) -> None:
        mode = _validate_quantity_mode(self.quantity_mode)
        object.__setattr__(self, "quantity_mode", mode)

        if mode is QuantityMode.LEGACY_BASE_UNITS:
            object.__setattr__(self, "quantity", _validate_legacy_quantity(self.quantity))
            if self.volume_lots is not None:
                raise ValueError("Legacy positions must not include volume_lots.")
            object.__setattr__(self, "volume_lots", None)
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
            return

        raise ValueError("Unsupported quantity mode.")

    def __setattr__(self, key, value) -> None:
        if key == "_init_done":
            object.__setattr__(self, key, value)
            return
        if not getattr(self, "_init_done", False):
            object.__setattr__(self, key, value)
            return

        # Quantity-mode invariants are security/correctness critical. Block direct
        # mutation of mode/quantity fields; require construction of a new Position.
        if key in {"quantity_mode", "quantity", "volume_lots"}:
            raise AttributeError(
                f"Position.{key} is immutable after construction; create a new Position."
            )

        object.__setattr__(self, key, value)


def _position_state_error(position, message: str) -> ValueError:
    position_id = getattr(position, "position_id", "?")
    return ValueError(f"Position {position_id} {message}")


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


def create_account(initial_balance: float = INITIAL_BALANCE) -> Account:
    """Create an account with a validated starting balance."""

    if initial_balance <= 0:
        raise ValueError("Initial balance must be greater than zero.")

    return Account(balance=initial_balance, quantity_mode=None)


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
) -> Position:
    """Record a validated broker-lot position in the account.

    This is an account mutation primitive for BROKER_LOTS_MT5 positions. It does
    not perform sizing, risk approval, order recording, or P&L handling.
    Explicit volume_lots is validated strictly and never rounded/floored.
    """
    if not isinstance(account, Account):
        raise ValueError("Account must be an Account.")
    if not isinstance(broker_spec, BrokerSymbolSpec):
        raise ValueError("broker_spec must be a BrokerSymbolSpec.")

    action = action.upper()
    if action not in ("BUY", "SELL"):
        raise ValueError("Action must be BUY or SELL.")

    if isinstance(entry_price, bool) or not isinstance(entry_price, (int, float)):
        raise ValueError("Entry price must be a finite number.")
    if not math.isfinite(entry_price):
        raise ValueError("Entry price must be a finite number.")
    if entry_price <= 0:
        raise ValueError("Entry price must be greater than zero.")

    canonical_volume = _validate_broker_position_volume(volume_lots, broker_spec)

    if stop_loss_price is not None:
        if isinstance(stop_loss_price, bool) or not isinstance(stop_loss_price, (int, float)):
            raise ValueError("Stop-loss price must be a finite number.")
        if not math.isfinite(stop_loss_price):
            raise ValueError("Stop-loss price must be a finite number.")
        if stop_loss_price <= 0:
            raise ValueError("Stop-loss price must be greater than zero.")
        if action == "BUY" and stop_loss_price >= entry_price:
            raise ValueError("BUY stop-loss must be below the entry price.")
        if action == "SELL" and stop_loss_price <= entry_price:
            raise ValueError("SELL stop-loss must be above the entry price.")

    # Validate account invariant before any mutation. This rejects mixed-mode,
    # corrupted, and non-Position state. It may intentionally establish mode for
    # legacy-compatible unset-mode accounts with valid positions, but we reject
    # any established legacy mode below before mutating.
    account_mode = validate_account_quantity_mode(account)
    if account_mode is QuantityMode.LEGACY_BASE_UNITS:
        raise ValueError("Cannot open broker position on LEGACY_BASE_UNITS account.")
    if account_mode is not None and account_mode is not QuantityMode.BROKER_LOTS_MT5:
        raise ValueError("Account quantity_mode is incompatible for broker positions.")

    position = Position(
        position_id=account.next_position_id,
        action=action,
        entry_price=entry_price,
        quantity=float(canonical_volume),
        stop_loss_price=stop_loss_price,
        quantity_mode=QuantityMode.BROKER_LOTS_MT5,
        volume_lots=canonical_volume,
    )

    # All validations succeeded; mutate account atomically for this primitive.
    account.open_positions.append(position)
    account.next_position_id += 1
    account.quantity_mode = QuantityMode.BROKER_LOTS_MT5

    return position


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

    if current_price <= 0:
        raise ValueError("Current price must be greater than zero.")

    # This simplified model treats quantity as EUR units.
    price_change = current_price - position.entry_price

    if position.action == "SELL":
        price_change = -price_change

    return price_change * position.quantity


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

    if current_price <= 0:
        raise ValueError("Current price must be greater than zero.")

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
