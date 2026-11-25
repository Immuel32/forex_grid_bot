from decimal import Decimal

import pytest

from config.broker_spec import EURUSDm_EXNESS_STANDARD_SPEC
from config.quantity import QuantityMode
from portfolio.account_manager import (
    Position,
    calculate_broker_position_pnl_money,
    calculate_equity,
    calculate_position_pnl,
    calculate_unrealized_pnl,
    close_broker_position,
    close_position,
    create_account,
    open_broker_position,
    open_position,
)
from config.spread import SpreadModel
from risk.monetary import (
    MonetaryContext,
    calculate_pnl_money,
    calculate_spread_aware_pnl_money,
)


def test_create_account():
    account = create_account(10.00)

    assert account.balance == 10.00
    assert account.open_positions == []
    assert account.closed_positions == []


def test_reject_invalid_initial_balance():
    with pytest.raises(ValueError):
        create_account(0)


def test_open_buy_position():
    account = create_account(10.00)

    position = open_position(
        account,
        "BUY",
        1.08000,
        1000,
    )

    assert position.action == "BUY"
    assert position.position_id == 1
    assert len(account.open_positions) == 1


def test_reject_invalid_action():
    account = create_account(10.00)

    with pytest.raises(ValueError):
        open_position(account, "HOLD", 1.08000, 1000)


def test_reject_invalid_entry_price():
    account = create_account(10.00)

    with pytest.raises(ValueError):
        open_position(account, "BUY", 0, 1000)


def test_reject_invalid_quantity():
    account = create_account(10.00)

    with pytest.raises(ValueError):
        open_position(account, "BUY", 1.08000, 0)


def test_calculate_buy_profit():
    account = create_account(10.00)

    position = open_position(
        account,
        "BUY",
        1.08000,
        1000,
    )

    assert calculate_position_pnl(
        position,
        1.08010,
    ) == pytest.approx(0.10)


def test_calculate_sell_profit():
    account = create_account(10.00)

    position = open_position(
        account,
        "SELL",
        1.08000,
        1000,
    )

    assert calculate_position_pnl(
        position,
        1.07990,
    ) == pytest.approx(0.10)


def test_calculate_unrealized_pnl():
    account = create_account(10.00)

    open_position(account, "BUY", 1.08000, 1000)
    open_position(account, "SELL", 1.08000, 500)

    pnl = calculate_unrealized_pnl(account, 1.08010)

    assert pnl == pytest.approx(0.05)


def test_calculate_equity():
    account = create_account(10.00)

    open_position(account, "BUY", 1.08000, 1000)

    assert calculate_equity(
        account,
        1.08010,
    ) == pytest.approx(10.10)


def test_close_position_updates_balance():
    account = create_account(10.00)

    position = open_position(
        account,
        "BUY",
        1.08000,
        1000,
    )

    pnl = close_position(
        account,
        position.position_id,
        1.08010,
    )

    assert pnl == pytest.approx(0.10)
    assert account.balance == pytest.approx(10.10)
    assert account.open_positions == []
    assert len(account.closed_positions) == 1
    assert account.closed_positions[0]["quantity"] == 1000


def test_reject_closing_unknown_position():
    account = create_account(10.00)

    with pytest.raises(ValueError):
        close_position(account, 999, 1.08000)


def test_default_quantity_mode_is_legacy():
    position = Position(
        position_id=1,
        action="BUY",
        entry_price=1.08000,
        quantity=1000,
        stop_loss_price=1.07900,
    )
    assert position.quantity_mode is QuantityMode.LEGACY_BASE_UNITS
    assert position.volume_lots is None


def test_existing_legacy_position_construction_remains_valid():
    account = create_account(10.00)
    position = open_position(account, "BUY", 1.08000, 1000, 1.07900)
    assert position.quantity_mode is QuantityMode.LEGACY_BASE_UNITS
    assert position.quantity == 1000
    assert position.volume_lots is None


def test_existing_positional_position_construction_remains_valid():
    position = Position(1, "BUY", 1.08000, 1000, 1.07900)
    assert position.position_id == 1
    assert position.action == "BUY"
    assert position.entry_price == 1.08000
    assert position.quantity == 1000
    assert position.stop_loss_price == 1.07900
    assert position.quantity_mode is QuantityMode.LEGACY_BASE_UNITS
    assert position.volume_lots is None


def test_existing_keyword_position_construction_remains_valid():
    position = Position(
        position_id=2,
        action="SELL",
        entry_price=1.08000,
        quantity=500,
        stop_loss_price=1.08100,
    )
    assert position.quantity_mode is QuantityMode.LEGACY_BASE_UNITS
    assert position.volume_lots is None


def test_valid_broker_position_requires_explicit_mode_and_volume_lots():
    position = Position(
        position_id=1,
        action="BUY",
        entry_price=1.08000,
        quantity=0.01,
        stop_loss_price=1.07900,
        quantity_mode=QuantityMode.BROKER_LOTS_MT5,
        volume_lots=Decimal("0.01"),
    )
    assert position.quantity_mode is QuantityMode.BROKER_LOTS_MT5
    assert position.volume_lots == Decimal("0.01")
    assert position.quantity == pytest.approx(0.01)


def test_missing_broker_volume_is_rejected():
    with pytest.raises(ValueError, match="require volume_lots"):
        Position(
            position_id=1,
            action="BUY",
            entry_price=1.08000,
            quantity=0.01,
            stop_loss_price=1.07900,
            quantity_mode=QuantityMode.BROKER_LOTS_MT5,
            volume_lots=None,
        )


@pytest.mark.parametrize("bad_qty", [0, -1, float("nan"), float("inf"), float("-inf"), True])
def test_invalid_non_finite_zero_negative_legacy_quantities_rejected(bad_qty):
    with pytest.raises(ValueError):
        Position(
            position_id=1,
            action="BUY",
            entry_price=1.08000,
            quantity=bad_qty,
            stop_loss_price=1.07900,
        )


@pytest.mark.parametrize("bad_lots", [0, -0.01, Decimal("0"), Decimal("-1"), float("nan"), float("inf"), True])
def test_invalid_broker_volume_lots_rejected(bad_lots):
    with pytest.raises(ValueError):
        Position(
            position_id=1,
            action="BUY",
            entry_price=1.08000,
            quantity=0.01,
            stop_loss_price=1.07900,
            quantity_mode=QuantityMode.BROKER_LOTS_MT5,
            volume_lots=bad_lots,
        )


def test_legacy_positions_cannot_carry_volume_lots():
    with pytest.raises(ValueError, match="must not include volume_lots"):
        Position(
            position_id=1,
            action="BUY",
            entry_price=1.08000,
            quantity=1000,
            stop_loss_price=1.07900,
            quantity_mode=QuantityMode.LEGACY_BASE_UNITS,
            volume_lots=Decimal("0.01"),
        )


def test_no_automatic_conversion_between_units():
    legacy = Position(
        position_id=1,
        action="BUY",
        entry_price=1.08000,
        quantity=1000,
        stop_loss_price=1.07900,
    )
    broker = Position(
        position_id=2,
        action="BUY",
        entry_price=1.08000,
        quantity=0.01,
        stop_loss_price=1.07900,
        quantity_mode=QuantityMode.BROKER_LOTS_MT5,
        volume_lots=Decimal("0.01"),
    )
    assert legacy.quantity_mode is QuantityMode.LEGACY_BASE_UNITS
    assert legacy.volume_lots is None
    assert legacy.quantity == 1000
    assert broker.quantity_mode is QuantityMode.BROKER_LOTS_MT5
    assert broker.volume_lots == Decimal("0.01")
    assert broker.quantity == pytest.approx(0.01)


def test_legacy_position_cannot_be_mutated_to_broker_mode_without_volume_lots():
    position = Position(1, "BUY", 1.08000, 1000, 1.07900)
    with pytest.raises(AttributeError, match="quantity_mode is immutable"):
        position.quantity_mode = QuantityMode.BROKER_LOTS_MT5


def test_legacy_position_cannot_attach_volume_lots_after_construction():
    position = Position(1, "BUY", 1.08000, 1000, 1.07900)
    with pytest.raises(AttributeError, match="volume_lots is immutable"):
        position.volume_lots = Decimal("0.01")


def test_broker_volume_lots_cannot_be_mutated_to_invalid_values():
    position = Position(
        1,
        "BUY",
        1.08000,
        0.01,
        1.07900,
        QuantityMode.BROKER_LOTS_MT5,
        Decimal("0.01"),
    )
    for bad in [Decimal("0"), Decimal("-1"), Decimal("NaN"), Decimal("Infinity")]:
        with pytest.raises(AttributeError, match="volume_lots is immutable"):
            position.volume_lots = bad


def test_broker_quantity_cannot_be_changed_independently():
    position = Position(
        1,
        "BUY",
        1.08000,
        0.01,
        1.07900,
        QuantityMode.BROKER_LOTS_MT5,
        Decimal("0.01"),
    )
    with pytest.raises(AttributeError, match="quantity is immutable"):
        position.quantity = 999999


def test_quantity_mode_invalid_value_cannot_be_assigned_after_construction():
    position = Position(1, "BUY", 1.08000, 1000, 1.07900)
    with pytest.raises(AttributeError, match="quantity_mode is immutable"):
        position.quantity_mode = "BROKER_LOTS_MT5"


def test_decimal_broker_volume_preserved():
    position = Position(
        1,
        "BUY",
        1.08000,
        0.01,
        1.07900,
        QuantityMode.BROKER_LOTS_MT5,
        Decimal("0.01"),
    )
    assert isinstance(position.volume_lots, Decimal)
    assert position.volume_lots == Decimal("0.01")


def test_legacy_position_behavior_unchanged_after_hardening():
    account = create_account(10.00)
    position = open_position(account, "BUY", 1.08000, 1000, 1.07900)
    pnl = calculate_position_pnl(position, 1.08010)
    assert pnl == pytest.approx(0.10)
    assert close_position(account, position.position_id, 1.08010) == pytest.approx(0.10)


def test_dataclasses_replace_legacy_position_preserves_invariants():
    import dataclasses

    position = Position(1, "BUY", 1.08000, 1000, 1.07900)
    replaced = dataclasses.replace(position, action="SELL", stop_loss_price=1.08100)
    assert replaced.action == "SELL"
    assert replaced.stop_loss_price == 1.08100
    assert replaced.quantity_mode is QuantityMode.LEGACY_BASE_UNITS
    assert replaced.volume_lots is None
    assert replaced.quantity == 1000


def test_dataclasses_replace_broker_position_without_volume_change():
    import dataclasses

    position = Position(
        1, "BUY", 1.08000, 0.01, 1.07900, QuantityMode.BROKER_LOTS_MT5, Decimal("0.01")
    )
    replaced = dataclasses.replace(position, stop_loss_price=1.07850)
    assert replaced.stop_loss_price == 1.07850
    assert replaced.quantity_mode is QuantityMode.BROKER_LOTS_MT5
    assert replaced.volume_lots == Decimal("0.01")
    assert replaced.quantity == pytest.approx(0.01)


def test_dataclasses_replace_broker_position_recomputes_quantity_from_canonical_lots():
    import dataclasses

    position = Position(
        1, "BUY", 1.08000, 0.01, 1.07900, QuantityMode.BROKER_LOTS_MT5, Decimal("0.01")
    )
    replaced = dataclasses.replace(position, volume_lots=Decimal("0.02"))
    assert replaced.volume_lots == Decimal("0.02")
    assert replaced.quantity == pytest.approx(0.02)


def test_dataclasses_replace_rejects_invalid_broker_reconstruction():
    import dataclasses

    position = Position(
        1, "BUY", 1.08000, 0.01, 1.07900, QuantityMode.BROKER_LOTS_MT5, Decimal("0.01")
    )
    with pytest.raises(ValueError):
        dataclasses.replace(position, volume_lots=Decimal("-1"))
    with pytest.raises(ValueError):
        dataclasses.replace(position, volume_lots=None)
    with pytest.raises(ValueError):
        dataclasses.replace(position, quantity_mode=QuantityMode.LEGACY_BASE_UNITS)


def test_dataclasses_replace_rejects_invalid_legacy_reconstruction():
    import dataclasses

    position = Position(1, "BUY", 1.08000, 1000, 1.07900)
    with pytest.raises(ValueError):
        dataclasses.replace(position, volume_lots=Decimal("0.01"))
    with pytest.raises(ValueError):
        dataclasses.replace(position, quantity=0)


def test_dataclasses_replace_preserves_decimal_precision_for_broker_lots():
    import dataclasses

    position = Position(
        1, "BUY", 1.08000, 0.01, 1.07900, QuantityMode.BROKER_LOTS_MT5, Decimal("0.01")
    )
    replaced = dataclasses.replace(position, volume_lots=Decimal("0.10"))
    assert isinstance(replaced.volume_lots, Decimal)
    assert replaced.volume_lots == Decimal("0.10")
    assert replaced.quantity == pytest.approx(0.10)


# --- Stage 3.2b.2.1c: account-level quantity-mode invariant ---

from portfolio.account_manager import Account, validate_account_quantity_mode


def make_legacy_position(**overrides):
    data = dict(
        position_id=1,
        action="BUY",
        entry_price=1.08000,
        quantity=1000.0,
        stop_loss_price=1.07900,
        quantity_mode=QuantityMode.LEGACY_BASE_UNITS,
        volume_lots=None,
    )
    data.update(overrides)
    return Position(**data)


def make_broker_position(**overrides):
    data = dict(
        position_id=1,
        action="BUY",
        entry_price=1.08000,
        quantity=float(Decimal("0.01")),
        stop_loss_price=1.07900,
        quantity_mode=QuantityMode.BROKER_LOTS_MT5,
        volume_lots=Decimal("0.01"),
    )
    data.update(overrides)
    return Position(**data)


def test_new_account_defaults_to_quantity_mode_none():
    account = Account()
    assert account.quantity_mode is None
    assert validate_account_quantity_mode(account) is None


def test_create_account_defaults_to_quantity_mode_none():
    account = create_account(10.00)
    assert account.quantity_mode is None


def test_existing_account_construction_remains_compatible():
    account = Account()
    assert account.balance == 10.00
    assert account.open_positions == []
    assert account.closed_positions == []
    assert account.next_position_id == 1
    assert account.quantity_mode is None

    account2 = Account(balance=20.0)
    assert account2.balance == 20.0
    assert account2.quantity_mode is None


def test_opening_first_legacy_position_establishes_account_mode():
    account = create_account(10.00)
    open_position(account, "BUY", 1.08000, 1000, 1.07900)
    assert account.quantity_mode is QuantityMode.LEGACY_BASE_UNITS


def test_additional_legacy_positions_are_accepted():
    account = create_account(10.00)
    open_position(account, "BUY", 1.08000, 100, 1.07900)
    open_position(account, "SELL", 1.08100, 100, 1.08200)
    assert len(account.open_positions) == 2
    assert account.quantity_mode is QuantityMode.LEGACY_BASE_UNITS
    assert validate_account_quantity_mode(account) is QuantityMode.LEGACY_BASE_UNITS


def test_broker_mode_account_rejects_legacy_open_position():
    account = create_account(10.00)
    account.quantity_mode = QuantityMode.BROKER_LOTS_MT5
    with pytest.raises(ValueError, match="BROKER_LOTS_MT5"):
        open_position(account, "BUY", 1.08000, 1000, 1.07900)


def test_closing_last_legacy_position_preserves_sticky_account_mode():
    account = create_account(10.00)
    position = open_position(account, "BUY", 1.08000, 1000, 1.07900)
    assert account.quantity_mode is QuantityMode.LEGACY_BASE_UNITS
    close_position(account, position.position_id, 1.08010)
    assert account.open_positions == []
    # Sticky: mode must not be reset to None after last position closes.
    assert account.quantity_mode is QuantityMode.LEGACY_BASE_UNITS
    assert validate_account_quantity_mode(account) is QuantityMode.LEGACY_BASE_UNITS


def test_mixed_mode_open_positions_list_is_rejected():
    account = create_account(10.00)
    account.open_positions.append(make_legacy_position(position_id=1))
    account.open_positions.append(make_broker_position(position_id=2))
    with pytest.raises(ValueError, match="mixed position quantity modes"):
        validate_account_quantity_mode(account)


def test_directly_appended_incompatible_position_detected_at_boundary():
    account = create_account(10.00)
    open_position(account, "BUY", 1.08000, 1000, 1.07900)
    # Direct list mutation bypasses open_position guard.
    account.open_positions.append(make_broker_position(position_id=99))
    with pytest.raises(ValueError, match="mixed"):
        calculate_unrealized_pnl(account, 1.08010)
    with pytest.raises(ValueError, match="mixed"):
        calculate_equity(account, 1.08010)
    with pytest.raises(ValueError, match="mixed"):
        close_position(account, 1, 1.08010)


def test_directly_appended_malformed_position_rejected():
    account = create_account(10.00)
    bad = make_legacy_position(position_id=1)
    object.__setattr__(bad, "quantity", -1.0)
    account.open_positions.append(bad)
    with pytest.raises(ValueError, match="invalid quantity"):
        validate_account_quantity_mode(account)


def test_corrupted_account_quantity_mode_rejected():
    account = create_account(10.00)
    account.quantity_mode = "LEGACY_BASE_UNITS"
    with pytest.raises(ValueError, match="quantity_mode must be None or a valid QuantityMode"):
        validate_account_quantity_mode(account)


def test_calculate_position_pnl_rejects_incompatible_account_state_indirectly():
    # Position-level P&L still rejects broker/corrupted position state.
    broker = make_broker_position()
    with pytest.raises(ValueError, match="LEGACY_BASE_UNITS"):
        calculate_position_pnl(broker, 1.08010)


def test_calculate_unrealized_pnl_rejects_incompatible_account_state():
    account = create_account(10.00)
    account.open_positions.append(make_legacy_position(position_id=1))
    account.open_positions.append(make_broker_position(position_id=2))
    with pytest.raises(ValueError, match="mixed"):
        calculate_unrealized_pnl(account, 1.08010)


def test_calculate_equity_rejects_incompatible_account_state():
    account = create_account(10.00)
    account.open_positions.append(make_legacy_position(position_id=1))
    account.open_positions.append(make_broker_position(position_id=2))
    with pytest.raises(ValueError, match="mixed"):
        calculate_equity(account, 1.08010)


def test_close_position_rejects_incompatible_account_state():
    account = create_account(10.00)
    account.open_positions.append(make_legacy_position(position_id=1))
    account.open_positions.append(make_broker_position(position_id=2))
    with pytest.raises(ValueError, match="mixed"):
        close_position(account, 1, 1.08010)


def test_account_with_positions_but_no_mode_is_normalized_safely():
    # Backward-compatible construction: legacy positions present, mode not set.
    pos = make_legacy_position(position_id=1)
    account = Account(balance=10.0, open_positions=[pos], closed_positions=[], next_position_id=2)
    assert account.quantity_mode is None
    mode = validate_account_quantity_mode(account)
    assert mode is QuantityMode.LEGACY_BASE_UNITS
    assert account.quantity_mode is QuantityMode.LEGACY_BASE_UNITS


def test_account_with_mixed_positions_and_no_mode_is_rejected():
    account = Account(
        balance=10.0,
        open_positions=[make_legacy_position(position_id=1), make_broker_position(position_id=2)],
        closed_positions=[],
        next_position_id=3,
    )
    with pytest.raises(ValueError, match="mixed position quantity modes"):
        validate_account_quantity_mode(account)


def test_existing_legacy_account_behavior_and_numerical_results_unchanged():
    account = create_account(10.00)
    p1 = open_position(account, "BUY", 1.08000, 1000, 1.07900)
    p2 = open_position(account, "SELL", 1.08000, 500, 1.08100)
    assert calculate_position_pnl(p1, 1.08010) == pytest.approx(0.10)
    assert calculate_position_pnl(p2, 1.08010) == pytest.approx(-0.05)
    assert calculate_unrealized_pnl(account, 1.08010) == pytest.approx(0.05)
    assert calculate_equity(account, 1.08010) == pytest.approx(10.05)
    pnl = close_position(account, p1.position_id, 1.08010)
    assert pnl == pytest.approx(0.10)
    assert account.balance == pytest.approx(10.10)
    assert len(account.open_positions) == 1
    assert account.quantity_mode is QuantityMode.LEGACY_BASE_UNITS


# --- Stage 3.2b.2.1d: test hardening / coverage closure ---


def snapshot_account(account):
    return {
        "balance": account.balance,
        "open_positions": list(account.open_positions),
        "closed_positions": list(account.closed_positions),
        "next_position_id": account.next_position_id,
        "quantity_mode": account.quantity_mode,
    }


def assert_account_unchanged(account, snapshot):
    assert account.balance == snapshot["balance"]
    assert account.open_positions == snapshot["open_positions"]
    assert account.closed_positions == snapshot["closed_positions"]
    assert account.next_position_id == snapshot["next_position_id"]
    assert account.quantity_mode == snapshot["quantity_mode"]


def test_validator_establishes_legacy_mode_for_valid_positions_when_unset():
    # Intentional backward-compatibility side effect: valid legacy positions
    # with no explicit account mode establish LEGACY_BASE_UNITS.
    account = Account(
        balance=10.0,
        open_positions=[make_legacy_position(position_id=1), make_legacy_position(position_id=2)],
        closed_positions=[],
        next_position_id=3,
        quantity_mode=None,
    )
    assert validate_account_quantity_mode(account) is QuantityMode.LEGACY_BASE_UNITS
    assert account.quantity_mode is QuantityMode.LEGACY_BASE_UNITS


def test_validator_does_not_establish_mode_for_invalid_or_mixed_positions():
    mixed = Account(
        balance=10.0,
        open_positions=[make_legacy_position(position_id=1), make_broker_position(position_id=2)],
        closed_positions=[],
        next_position_id=3,
        quantity_mode=None,
    )
    with pytest.raises(ValueError, match="mixed position quantity modes"):
        validate_account_quantity_mode(mixed)
    assert mixed.quantity_mode is None

    corrupted = Account(
        balance=10.0,
        open_positions=[make_legacy_position(position_id=1)],
        closed_positions=[],
        next_position_id=2,
        quantity_mode=None,
    )
    object.__setattr__(corrupted.open_positions[0], "quantity", -1.0)
    with pytest.raises(ValueError, match="invalid quantity"):
        validate_account_quantity_mode(corrupted)
    assert corrupted.quantity_mode is None


def test_validator_never_silently_changes_established_sticky_mode():
    account = create_account(10.0)
    open_position(account, "BUY", 1.08000, 1000, 1.07900)
    assert account.quantity_mode is QuantityMode.LEGACY_BASE_UNITS
    # Corrupt a position to force validation failure; mode must remain sticky.
    object.__setattr__(account.open_positions[0], "quantity", -1.0)
    with pytest.raises(ValueError):
        validate_account_quantity_mode(account)
    assert account.quantity_mode is QuantityMode.LEGACY_BASE_UNITS


def test_open_position_on_broker_mode_account_does_not_mutate_state():
    account = create_account(10.0)
    account.quantity_mode = QuantityMode.BROKER_LOTS_MT5
    snap = snapshot_account(account)
    with pytest.raises(ValueError, match="BROKER_LOTS_MT5"):
        open_position(account, "BUY", 1.08000, 1000, 1.07900)
    assert_account_unchanged(account, snap)


def test_open_position_rejects_mixed_mode_account_without_mutation():
    account = Account(
        balance=10.0,
        open_positions=[make_legacy_position(position_id=1), make_broker_position(position_id=2)],
        closed_positions=[],
        next_position_id=3,
        quantity_mode=None,
    )
    snap = snapshot_account(account)
    with pytest.raises(ValueError, match="mixed position quantity modes"):
        open_position(account, "BUY", 1.08000, 1000, 1.07900)
    assert_account_unchanged(account, snap)


def test_open_position_rejects_corrupted_existing_position_without_mutation():
    account = create_account(10.0)
    pos = make_legacy_position(position_id=1)
    object.__setattr__(pos, "quantity", -1.0)
    account.open_positions.append(pos)
    account.quantity_mode = QuantityMode.LEGACY_BASE_UNITS
    account.next_position_id = 2
    snap = snapshot_account(account)
    with pytest.raises(ValueError, match="invalid quantity"):
        open_position(account, "BUY", 1.08100, 100, 1.08000)
    assert_account_unchanged(account, snap)


def test_open_position_rejects_non_position_entry_without_mutation():
    account = create_account(10.0)
    account.open_positions.append({"not": "a position"})
    account.quantity_mode = QuantityMode.LEGACY_BASE_UNITS
    snap = snapshot_account(account)
    with pytest.raises(ValueError, match="Open position must be a Position"):
        open_position(account, "BUY", 1.08100, 100, 1.08000)
    assert_account_unchanged(account, snap)


def test_close_position_on_broker_only_account_rejects_without_mutation():
    account = Account(
        balance=10.0,
        open_positions=[make_broker_position(position_id=1)],
        closed_positions=[],
        next_position_id=2,
        quantity_mode=QuantityMode.BROKER_LOTS_MT5,
    )
    snap = snapshot_account(account)
    with pytest.raises(ValueError, match="LEGACY_BASE_UNITS"):
        close_position(account, 1, 1.08010)
    assert_account_unchanged(account, snap)


def test_close_position_on_mixed_mode_account_rejects_without_mutation():
    account = Account(
        balance=10.0,
        open_positions=[make_legacy_position(position_id=1), make_broker_position(position_id=2)],
        closed_positions=[],
        next_position_id=3,
        quantity_mode=QuantityMode.LEGACY_BASE_UNITS,
    )
    snap = snapshot_account(account)
    with pytest.raises(ValueError, match="mixed position quantity modes"):
        close_position(account, 1, 1.08010)
    assert_account_unchanged(account, snap)


@pytest.mark.parametrize(
    "bad_mode",
    ["BROKER_LOTS_MT5", "LEGACY_BASE_UNITS", 123, None],
)
def test_validator_rejects_corrupted_account_quantity_mode_values(bad_mode):
    account = create_account(10.0)
    # None is valid for empty account; others are invalid.
    account.quantity_mode = bad_mode
    if bad_mode is None:
        assert validate_account_quantity_mode(account) is None
    else:
        with pytest.raises(ValueError, match="quantity_mode must be None or a valid QuantityMode"):
            validate_account_quantity_mode(account)


def test_account_boundaries_reject_broker_mode_with_legacy_open_positions():
    account = Account(
        balance=10.0,
        open_positions=[make_legacy_position(position_id=1)],
        closed_positions=[],
        next_position_id=2,
        quantity_mode=QuantityMode.BROKER_LOTS_MT5,
    )
    with pytest.raises(ValueError, match="mixed position quantity modes|expected BROKER_LOTS_MT5"):
        validate_account_quantity_mode(account)
    with pytest.raises(ValueError):
        calculate_unrealized_pnl(account, 1.08010)
    with pytest.raises(ValueError):
        calculate_equity(account, 1.08010)
    with pytest.raises(ValueError):
        close_position(account, 1, 1.08010)
    with pytest.raises(ValueError):
        open_position(account, "BUY", 1.08100, 100, 1.08000)


def test_account_boundaries_reject_corrupted_position_quantity_mode():
    account = create_account(10.0)
    open_position(account, "BUY", 1.08000, 1000, 1.07900)
    object.__setattr__(account.open_positions[0], "quantity_mode", "LEGACY_BASE_UNITS")
    with pytest.raises(ValueError, match="invalid quantity_mode"):
        validate_account_quantity_mode(account)
    with pytest.raises(ValueError):
        calculate_unrealized_pnl(account, 1.08010)


def test_account_boundaries_reject_corrupted_legacy_quantity():
    account = create_account(10.0)
    open_position(account, "BUY", 1.08000, 1000, 1.07900)
    object.__setattr__(account.open_positions[0], "quantity", float("nan"))
    with pytest.raises(ValueError, match="invalid quantity"):
        validate_account_quantity_mode(account)
    with pytest.raises(ValueError):
        calculate_equity(account, 1.08010)


# --- Stage 3.2b.4.1: broker monetary P&L and close primitives ---

BROKER_CTX = MonetaryContext(
    mode=QuantityMode.BROKER_LOTS_MT5,
    broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
)


def broker_account_with_position(action="BUY", entry=1.08000, stop=1.07900, lots=Decimal("0.01"), balance=1000.0):
    account = create_account(balance)
    pos = open_broker_position(
        account=account,
        action=action,
        entry_price=entry,
        volume_lots=lots,
        stop_loss_price=stop,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
    )
    return account, pos


def test_calculate_broker_position_pnl_money_buy_profit_and_loss():
    _account, pos = broker_account_with_position(action="BUY", entry=1.08000, lots=Decimal("0.01"))
    profit = calculate_broker_position_pnl_money(pos, 1.08100, BROKER_CTX)
    loss = calculate_broker_position_pnl_money(pos, 1.07900, BROKER_CTX)
    assert profit == Decimal("1.00")
    assert loss == Decimal("-1.00")
    assert isinstance(profit, Decimal)


def test_calculate_broker_position_pnl_money_sell_profit_and_loss():
    _account, pos = broker_account_with_position(action="SELL", entry=1.08000, stop=1.08100, lots=Decimal("0.01"))
    profit = calculate_broker_position_pnl_money(pos, 1.07900, BROKER_CTX)
    loss = calculate_broker_position_pnl_money(pos, 1.08100, BROKER_CTX)
    assert profit == Decimal("1.00")
    assert loss == Decimal("-1.00")


def test_calculate_broker_position_pnl_money_uses_canonical_volume_lots():
    _account, pos = broker_account_with_position(action="BUY", entry=1.08000, lots=Decimal("0.02"))
    # Corrupt mirror quantity only; canonical volume_lots must still drive result.
    object.__setattr__(pos, "quantity", 999999.0)
    with pytest.raises(ValueError, match="quantity mirror does not match volume_lots"):
        calculate_broker_position_pnl_money(pos, 1.08100, BROKER_CTX)

    # Valid canonical case
    _account2, pos2 = broker_account_with_position(action="BUY", entry=1.08000, lots=Decimal("0.02"))
    pnl = calculate_broker_position_pnl_money(pos2, 1.08100, BROKER_CTX)
    assert pnl == Decimal("2.00")


def test_calculate_broker_position_pnl_money_rejects_legacy_position():
    pos = Position(position_id=1, action="BUY", entry_price=1.08000, quantity=1000, stop_loss_price=1.07900)
    assert pos.reference_entry_bid is None
    assert pos.spread_at_entry is None
    with pytest.raises(ValueError, match="BROKER_LOTS_MT5 position"):
        calculate_broker_position_pnl_money(pos, 1.08100, BROKER_CTX)


def test_calculate_broker_position_pnl_money_rejects_invalid_context_and_price():
    _account, pos = broker_account_with_position()
    with pytest.raises(ValueError):
        calculate_broker_position_pnl_money(pos, 1.08100, MonetaryContext(mode=QuantityMode.LEGACY_BASE_UNITS))
    with pytest.raises(ValueError):
        calculate_broker_position_pnl_money(pos, 0.0, BROKER_CTX)
    with pytest.raises(ValueError):
        calculate_broker_position_pnl_money(pos, float("nan"), BROKER_CTX)


def test_close_broker_position_updates_balance_and_records():
    account, pos = broker_account_with_position(action="BUY", entry=1.08000, lots=Decimal("0.01"), balance=1000.0)
    pnl = close_broker_position(account, pos.position_id, 1.08100, BROKER_CTX)
    assert pnl == Decimal("1.00")
    assert isinstance(pnl, Decimal)
    assert account.balance == pytest.approx(1001.0)
    assert account.open_positions == []
    assert len(account.closed_positions) == 1
    rec = account.closed_positions[0]
    assert rec["position_id"] == pos.position_id
    assert rec["action"] == "BUY"
    assert rec["entry_price"] == 1.08000
    assert rec["exit_price"] == pytest.approx(1.08100)
    assert rec["quantity_mode"] == "BROKER_LOTS_MT5"
    assert rec["volume_lots"] == Decimal("0.01")
    assert isinstance(rec["volume_lots"], Decimal)
    assert rec["pnl_money"] == Decimal("1.00")
    assert isinstance(rec["pnl_money"], Decimal)
    assert "quantity" not in rec
    assert "pnl" not in rec
    assert account.quantity_mode is QuantityMode.BROKER_LOTS_MT5


def test_close_broker_position_preserves_sticky_mode_after_last_close():
    account, pos = broker_account_with_position(action="SELL", entry=1.08000, stop=1.08100, lots=Decimal("0.01"), balance=1000.0)
    close_broker_position(account, pos.position_id, 1.07900, BROKER_CTX)
    assert account.open_positions == []
    assert account.quantity_mode is QuantityMode.BROKER_LOTS_MT5
    assert validate_account_quantity_mode(account) is QuantityMode.BROKER_LOTS_MT5


def test_close_broker_position_rejects_invalid_account_or_mode():
    account, pos = broker_account_with_position()
    with pytest.raises(ValueError, match="Account must be an Account"):
        close_broker_position(object(), pos.position_id, 1.08100, BROKER_CTX)
    with pytest.raises(ValueError, match="BROKER_LOTS_MT5 MonetaryContext is required"):
        close_broker_position(account, pos.position_id, 1.08100, MonetaryContext(mode=QuantityMode.LEGACY_BASE_UNITS))


@pytest.mark.parametrize(
    "field,bad_value,match",
    [
        ("commission_basis", "PER_LOT_PER_SIDE", "invalid commission_basis|commission_basis must be a valid CommissionBasis"),
        ("commission_rate", Decimal("-1"), "invalid commission_rate|commission rate must be greater than or equal to zero"),
        ("entry_commission_money", Decimal("-0.01"), "invalid entry_commission_money|entry_commission_money must be greater than or equal to zero"),
        ("exit_commission_money", Decimal("-0.01"), "invalid exit_commission_money|exit_commission_money must be greater than or equal to zero"),
        ("total_commission_money", Decimal("999"), "inconsistent total_commission_money|total_commission_money must equal"),
    ],
)
def test_close_broker_position_corrupted_commission_metadata_rejected_before_mutation(field, bad_value, match):
    account = create_account(1000.00, account_currency="USD")
    model = CommissionModel(rate=Decimal("1"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    pos = open_broker_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        volume_lots=Decimal("0.10"),
        stop_loss_price=1.07900,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
        commission_model=model,
        account_currency="USD",
    )
    object.__setattr__(pos, field, bad_value)
    pos_meta_before = (
        pos.entry_commission_money,
        pos.exit_commission_money,
        pos.total_commission_money,
        pos.commission_currency,
        pos.commission_basis,
        pos.commission_rate,
        pos.volume_lots,
    )
    snap = snapshot_account(account)
    with pytest.raises(ValueError, match=match):
        close_broker_position(account, pos.position_id, 1.08100, BROKER_CTX)
    assert_account_unchanged(account, snap)
    assert (
        pos.entry_commission_money,
        pos.exit_commission_money,
        pos.total_commission_money,
        pos.commission_currency,
        pos.commission_basis,
        pos.commission_rate,
        pos.volume_lots,
    ) == pos_meta_before


def test_close_broker_position_invalid_commission_currency_rejected_before_mutation():
    account = create_account(1000.00, account_currency="USD")
    model = CommissionModel(rate=Decimal("1"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    pos = open_broker_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        volume_lots=Decimal("0.10"),
        stop_loss_price=1.07900,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
        commission_model=model,
        account_currency="USD",
    )
    object.__setattr__(pos, "commission_currency", "US")
    snap = snapshot_account(account)
    with pytest.raises(ValueError, match="invalid commission_currency|currency must be a 3-letter alphabetic currency code"):
        close_broker_position(account, pos.position_id, 1.08100, BROKER_CTX)
    assert_account_unchanged(account, snap)


def test_close_broker_position_rollback_on_open_positions_remove_failure(monkeypatch):
    account = create_account(1000.00, account_currency="USD")
    model = CommissionModel(rate=Decimal("1"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    pos = open_broker_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        volume_lots=Decimal("0.10"),
        stop_loss_price=1.07900,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
        commission_model=model,
        account_currency="USD",
    )
    snap = snapshot_account(account)

    class FailingOpenPositions(list):
        def remove(self, item):
            raise RuntimeError("remove failed")

    account.open_positions = FailingOpenPositions(account.open_positions)
    with pytest.raises(RuntimeError, match="remove failed"):
        close_broker_position(account, pos.position_id, 1.08100, BROKER_CTX)

    assert_account_unchanged(account, snap)


def test_close_broker_position_invalid_resulting_balance_fails_without_partial_mutation(monkeypatch):
    account = create_account(1000.00, account_currency="USD")
    model = CommissionModel(rate=Decimal("1"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    pos = open_broker_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        volume_lots=Decimal("0.10"),
        stop_loss_price=1.07900,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
        commission_model=model,
        account_currency="USD",
    )
    snap = snapshot_account(account)
    import portfolio.account_manager as am

    class BadDecimal:
        def is_finite(self):
            return False
        def __float__(self):
            return float("nan")

    monkeypatch.setattr(am, "calculate_exit_commission", lambda lots, model: BadDecimal())
    with pytest.raises(ValueError, match="exit_commission_money must be a finite non-negative Decimal|Resulting account balance must be finite"):
        close_broker_position(account, pos.position_id, 1.08100, BROKER_CTX)
    assert_account_unchanged(account, snap)


def test_close_broker_position_second_close_cannot_deduct_exit_commission_again():
    account = create_account(1000.00, account_currency="USD")
    model = CommissionModel(rate=Decimal("1"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    pos = open_broker_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        volume_lots=Decimal("0.10"),
        stop_loss_price=1.07900,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
        commission_model=model,
        account_currency="USD",
    )
    pnl = close_broker_position(account, pos.position_id, 1.08100, BROKER_CTX)
    assert pnl == Decimal("10.00000")
    balance_after_close = account.balance
    snap = snapshot_account(account)
    with pytest.raises(ValueError, match="Position not found"):
        close_broker_position(account, pos.position_id, 1.08100, BROKER_CTX)
    assert account.balance == balance_after_close
    assert_account_unchanged(account, snap)


def test_close_broker_position_rejects_legacy_account_without_mutation():
    account = create_account(1000.0)
    open_position(account, "BUY", 1.08000, 1000, 1.07900)
    snap = snapshot_account(account)
    with pytest.raises(ValueError, match="established BROKER_LOTS_MT5 account"):
        close_broker_position(account, 1, 1.08100, BROKER_CTX)
    assert_account_unchanged(account, snap)


def test_close_broker_position_rejects_unknown_position_without_mutation():
    account, _pos = broker_account_with_position()
    snap = snapshot_account(account)
    with pytest.raises(ValueError, match="Position not found"):
        close_broker_position(account, 999, 1.08100, BROKER_CTX)
    assert_account_unchanged(account, snap)


def test_close_broker_position_rollback_on_closed_record_append_failure(monkeypatch):
    account, pos = broker_account_with_position(balance=1000.0)

    original_open_positions = list(account.open_positions)
    original_open_positions_ids = [p.position_id for p in account.open_positions]
    original_closed_contents = list(account.closed_positions)
    snap = {
        "balance": account.balance,
        "open_positions": list(account.open_positions),
        "open_positions_ids": [p.position_id for p in account.open_positions],
        "closed_positions_contents": list(account.closed_positions),
        "quantity_mode": account.quantity_mode,
        "next_position_id": account.next_position_id,
        "account_currency": account.account_currency,
    }

    class FailingClosedPositions(list):
        def append(self, item):
            raise RuntimeError("append failed")

    account.closed_positions = FailingClosedPositions(account.closed_positions)

    with pytest.raises(RuntimeError, match="append failed"):
        close_broker_position(account, pos.position_id, 1.08100, BROKER_CTX)

    assert account.balance == snap["balance"]
    assert [p.position_id for p in account.open_positions] == snap["open_positions_ids"]
    assert account.open_positions == original_open_positions
    assert account.open_positions is not original_open_positions  # restored from snapshot list copy
    assert account.closed_positions == snap["closed_positions_contents"]
    assert account.closed_positions == original_closed_contents
    assert isinstance(account.closed_positions, list)
    assert account.quantity_mode == snap["quantity_mode"]
    assert account.next_position_id == snap["next_position_id"]
    assert account.account_currency == snap["account_currency"]
    assert len(account.closed_positions) == 0


def test_close_broker_position_multiple_open_positions_closes_only_requested():
    account = create_account(1000.0)
    p1 = open_broker_position(account, "BUY", 1.08000, Decimal("0.01"), 1.07900, EURUSDm_EXNESS_STANDARD_SPEC)
    p2 = open_broker_position(account, "SELL", 1.08100, Decimal("0.02"), 1.08200, EURUSDm_EXNESS_STANDARD_SPEC)
    p3 = open_broker_position(account, "BUY", 1.08200, Decimal("0.03"), 1.08100, EURUSDm_EXNESS_STANDARD_SPEC)
    assert [p.position_id for p in account.open_positions] == [p1.position_id, p2.position_id, p3.position_id]

    balance_before = account.balance
    pnl = close_broker_position(account, p2.position_id, 1.08000, BROKER_CTX)
    expected_pnl = Decimal("2.00")  # SELL 0.02 lots * 0.0010 * 100000

    assert pnl == expected_pnl
    assert account.balance == pytest.approx(balance_before + float(expected_pnl))
    assert [p.position_id for p in account.open_positions] == [p1.position_id, p3.position_id]
    assert account.open_positions[0] is p1
    assert account.open_positions[1] is p3
    assert p1.volume_lots == Decimal("0.01")
    assert p3.volume_lots == Decimal("0.03")
    assert len(account.closed_positions) == 1
    rec = account.closed_positions[0]
    assert rec["position_id"] == p2.position_id
    assert rec["volume_lots"] == Decimal("0.02")
    assert rec["pnl_money"] == expected_pnl
    assert rec["quantity_mode"] == "BROKER_LOTS_MT5"
    assert account.quantity_mode is QuantityMode.BROKER_LOTS_MT5


def test_broker_pnl_and_close_without_stop_loss():
    account = create_account(1000.0)
    pos = open_broker_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        volume_lots=Decimal("0.01"),
        stop_loss_price=None,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
    )
    assert pos.stop_loss_price is None

    pnl_money = calculate_broker_position_pnl_money(pos, 1.08100, BROKER_CTX)
    assert pnl_money == Decimal("1.00")

    closed_pnl = close_broker_position(account, pos.position_id, 1.08100, BROKER_CTX)
    assert closed_pnl == Decimal("1.00")
    assert account.balance == pytest.approx(1001.0)
    assert account.open_positions == []
    assert len(account.closed_positions) == 1
    rec = account.closed_positions[0]
    assert rec["position_id"] == pos.position_id
    assert rec["pnl_money"] == Decimal("1.00")
    assert rec["volume_lots"] == Decimal("0.01")
    assert rec["quantity_mode"] == "BROKER_LOTS_MT5"
    assert account.quantity_mode is QuantityMode.BROKER_LOTS_MT5


def test_close_broker_position_rejects_mixed_mode_account_without_mutation():
    account = Account(
        balance=1000.0,
        open_positions=[make_legacy_position(position_id=1), make_broker_position(position_id=2)],
        closed_positions=[],
        next_position_id=3,
        quantity_mode=QuantityMode.LEGACY_BASE_UNITS,
    )
    snap = snapshot_account(account)
    with pytest.raises(ValueError, match="mixed position quantity modes|BROKER_LOTS_MT5"):
        close_broker_position(account, 2, 1.08100, BROKER_CTX)
    assert_account_unchanged(account, snap)


def test_legacy_close_position_schema_unchanged():
    account = create_account(10.00)
    position = open_position(account, "BUY", 1.08000, 1000)
    pnl = close_position(account, position.position_id, 1.08010)
    assert pnl == pytest.approx(0.10)
    rec = account.closed_positions[0]
    assert set(rec.keys()) == {"position_id", "action", "entry_price", "exit_price", "quantity", "pnl"}
    assert rec["quantity"] == 1000
    assert rec["pnl"] == pytest.approx(0.10)


@pytest.mark.parametrize(
    "bad_lots",
    [None, Decimal("0"), Decimal("-0.01"), Decimal("NaN"), Decimal("Infinity"), 0.01, True],
)
def test_account_boundaries_reject_missing_or_invalid_broker_volume_lots(bad_lots):
    account = Account(
        balance=10.0,
        open_positions=[make_broker_position(position_id=1)],
        closed_positions=[],
        next_position_id=2,
        quantity_mode=QuantityMode.BROKER_LOTS_MT5,
    )
    object.__setattr__(account.open_positions[0], "volume_lots", bad_lots)
    with pytest.raises(ValueError, match="volume_lots"):
        validate_account_quantity_mode(account)
    with pytest.raises(ValueError):
        calculate_unrealized_pnl(account, 1.08010)


def test_account_boundaries_reject_broker_quantity_mirror_mismatch():
    account = Account(
        balance=10.0,
        open_positions=[make_broker_position(position_id=1)],
        closed_positions=[],
        next_position_id=2,
        quantity_mode=QuantityMode.BROKER_LOTS_MT5,
    )
    object.__setattr__(account.open_positions[0], "quantity", 999.0)
    with pytest.raises(ValueError, match="mirror"):
        validate_account_quantity_mode(account)
    with pytest.raises(ValueError):
        close_position(account, 1, 1.08010)


def test_account_boundaries_reject_invalid_open_positions_container_and_non_position():
    account = create_account(10.0)
    account.open_positions = tuple()  # wrong container type
    with pytest.raises(ValueError, match="open_positions must be a list"):
        validate_account_quantity_mode(account)

    account = create_account(10.0)
    account.open_positions.append(object())
    with pytest.raises(ValueError, match="Open position must be a Position"):
        validate_account_quantity_mode(account)
    with pytest.raises(ValueError):
        calculate_unrealized_pnl(account, 1.08010)


def make_spec(**overrides):
    from config.broker_spec import BrokerSymbolSpec
    data = {
        "symbol": "TESTPAIR",
        "contract_size": Decimal("100000"),
        "volume_min": Decimal("0.01"),
        "volume_max": Decimal("200.00"),
        "volume_step": Decimal("0.01"),
        "base_currency": "AAA",
        "quote_currency": "USD",
        "profit_currency": "USD",
    }
    data.update(overrides)
    return BrokerSymbolSpec(**data)


def test_broker_open_risk_aggregation_uses_spread_metadata_when_present():
    from risk.position_sizer import calculate_broker_open_risk_money

    spec = make_spec()
    ctx = MonetaryContext(mode=QuantityMode.BROKER_LOTS_MT5, broker_spec=spec)
    pos = Position(
        position_id=1,
        action="BUY",
        entry_price=1.10020,  # ASK fill
        stop_loss_price=1.09900,  # BID stop
        quantity=0.01,
        quantity_mode=QuantityMode.BROKER_LOTS_MT5,
        volume_lots=Decimal("0.01"),
        reference_entry_bid=Decimal("1.10000"),
        spread_at_entry=Decimal("0.00020"),
    )
    assert calculate_broker_open_risk_money([pos], ctx) == Decimal("1.20")


def test_broker_open_risk_aggregation_mixed_positions_account_integration():
    from risk.position_sizer import calculate_broker_open_risk_money
    from portfolio.account_manager import validate_account_quantity_mode

    spec = make_spec()
    ctx = MonetaryContext(mode=QuantityMode.BROKER_LOTS_MT5, broker_spec=spec)
    with_meta = Position(
        position_id=1,
        action="SELL",
        entry_price=1.10000,
        stop_loss_price=1.10100,
        quantity=0.01,
        quantity_mode=QuantityMode.BROKER_LOTS_MT5,
        volume_lots=Decimal("0.01"),
        reference_entry_bid=Decimal("1.10000"),
        spread_at_entry=Decimal("0.00030"),
    )  # (1.10130-1.10000)*0.01*100000 = 1.30
    no_meta = Position(
        position_id=2,
        action="BUY",
        entry_price=1.20000,
        stop_loss_price=1.19900,
        quantity=0.01,
        quantity_mode=QuantityMode.BROKER_LOTS_MT5,
        volume_lots=Decimal("0.01"),
    )  # 1.00
    account = Account(quantity_mode=QuantityMode.BROKER_LOTS_MT5)
    account.open_positions.extend([with_meta, no_meta])
    validate_account_quantity_mode(account)
    assert calculate_broker_open_risk_money(account.open_positions, ctx) == Decimal("2.30")


def test_open_broker_position_accepts_spread_metadata_and_preserves_entry_fill():
    account = create_account(1000.00)
    pos = open_broker_position(
        account=account,
        action="BUY",
        entry_price=1.08020,  # actual ASK fill
        volume_lots=Decimal("0.01"),
        stop_loss_price=1.07900,  # BID reference stop
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
        reference_entry_bid=Decimal("1.08000"),
        spread_at_entry=Decimal("0.00020"),
    )
    assert pos.entry_price == 1.08020
    assert pos.stop_loss_price == 1.07900
    assert pos.reference_entry_bid == Decimal("1.08000")
    assert pos.spread_at_entry == Decimal("0.00020")
    assert account.quantity_mode is QuantityMode.BROKER_LOTS_MT5


def test_open_broker_position_rejects_partial_spread_metadata_without_mutation():
    account = create_account(1000.00)
    snap = {"balance": account.balance, "next_position_id": account.next_position_id, "quantity_mode": account.quantity_mode, "open_positions": list(account.open_positions), "closed_positions": list(account.closed_positions)}
    with pytest.raises(ValueError, match="both be present or both be absent"):
        open_broker_position(
            account, "BUY", 1.08020, Decimal("0.01"), 1.07900, EURUSDm_EXNESS_STANDARD_SPEC,
            reference_entry_bid=Decimal("1.08000"), spread_at_entry=None,
        )
    assert account.balance == snap["balance"] and account.next_position_id == snap["next_position_id"] and account.quantity_mode == snap["quantity_mode"] and account.open_positions == snap["open_positions"] and account.closed_positions == snap["closed_positions"]


def test_open_broker_position_rejects_invalid_spread_metadata_without_mutation():
    account = create_account(1000.00)
    snap = {"balance": account.balance, "next_position_id": account.next_position_id, "quantity_mode": account.quantity_mode, "open_positions": list(account.open_positions), "closed_positions": list(account.closed_positions)}
    with pytest.raises(ValueError):
        open_broker_position(
            account, "BUY", 1.08020, Decimal("0.01"), 1.07900, EURUSDm_EXNESS_STANDARD_SPEC,
            reference_entry_bid=Decimal("0"), spread_at_entry=Decimal("0.00020"),
        )
    assert account.balance == snap["balance"] and account.next_position_id == snap["next_position_id"] and account.quantity_mode == snap["quantity_mode"] and account.open_positions == snap["open_positions"] and account.closed_positions == snap["closed_positions"]


def test_open_broker_position_rejects_inconsistent_spread_aware_buy_fill_without_mutation():
    account = create_account(1000.00)
    snap = snapshot_account(account)
    with pytest.raises(ValueError, match="Spread-aware broker position entry_price is inconsistent"):
        open_broker_position(
            account,
            "BUY",
            1.08021,  # inconsistent with 1.08000 + 0.00020
            Decimal("0.01"),
            1.07900,
            EURUSDm_EXNESS_STANDARD_SPEC,
            reference_entry_bid=Decimal("1.08000"),
            spread_at_entry=Decimal("0.00020"),
        )
    assert snapshot_account(account) == snap


def test_open_broker_position_rejects_inconsistent_spread_aware_sell_fill_without_mutation():
    account = create_account(1000.00)
    snap = snapshot_account(account)
    with pytest.raises(ValueError, match="Spread-aware broker position entry_price is inconsistent"):
        open_broker_position(
            account,
            "SELL",
            1.08001,  # SELL spread-aware fill must equal reference BID
            Decimal("0.01"),
            1.08100,
            EURUSDm_EXNESS_STANDARD_SPEC,
            reference_entry_bid=Decimal("1.08000"),
            spread_at_entry=Decimal("0.00020"),
        )
    assert snapshot_account(account) == snap


def test_open_broker_position_spread_aware_buy_stop_validated_against_reference_bid():
    account = create_account(1000.00)
    # stop below ASK fill but above BID reference would be invalid for spread-aware BUY stop trigger semantics
    with pytest.raises(ValueError, match="BUY stop-loss must be below the entry price"):
        open_broker_position(
            account, "BUY", 1.08020, Decimal("0.01"), 1.08010, EURUSDm_EXNESS_STANDARD_SPEC,
            reference_entry_bid=Decimal("1.08000"), spread_at_entry=Decimal("0.00020"),
        )
    assert account.open_positions == []


def test_open_broker_position_spread_aware_accepts_canonical_decimal_float_precision_boundary():
    # Stage 3.3.4 regression (Finding 1): valid Decimal ASK can lose precision
    # when represented as float. The account boundary must preserve deterministic
    # exact Decimal consistency without approximate float tolerance.
    reference_bid = Decimal("1.0800000000000001")
    spread_at_entry = Decimal("0.00020")
    expected_ask = reference_bid + spread_at_entry
    float_ask = float(expected_ask)
    assert Decimal(str(float_ask)) != expected_ask

    account = create_account(1000.00)
    pos = open_broker_position(
        account,
        "BUY",
        expected_ask,  # additive canonical Decimal path
        Decimal("0.01"),
        1.0799,
        EURUSDm_EXNESS_STANDARD_SPEC,
        reference_entry_bid=reference_bid,
        spread_at_entry=spread_at_entry,
    )
    # Position storage remains float for compatibility; canonical contract is
    # preserved via spread metadata and exact Decimal consistency at boundary.
    assert pos.entry_price == pytest.approx(float(expected_ask))
    assert pos.reference_entry_bid == reference_bid
    assert pos.spread_at_entry == spread_at_entry
    assert Decimal(str(pos.reference_entry_bid)) + pos.spread_at_entry == expected_ask
    assert len(account.open_positions) == 1

    # Genuinely inconsistent entry price must be rejected with no mutation.
    account2 = create_account(1000.00)
    snap = snapshot_account(account2)
    with pytest.raises(ValueError, match="Spread-aware broker position entry_price is inconsistent"):
        open_broker_position(
            account2,
            "BUY",
            expected_ask + Decimal("0.00001"),
            Decimal("0.01"),
            1.0799,
            EURUSDm_EXNESS_STANDARD_SPEC,
            reference_entry_bid=reference_bid,
            spread_at_entry=spread_at_entry,
        )
    assert snapshot_account(account2) == snap

    # Control: the same float-representation boundary remains valid when the
    # spread-aware stop trigger is compared against the Decimal BID reference.
    account3 = create_account(1000.00)
    pos3 = open_broker_position(
        account3,
        "BUY",
        expected_ask,
        Decimal("0.01"),
        1.08,  # below Decimal reference BID, even though float(reference_bid)==1.08
        EURUSDm_EXNESS_STANDARD_SPEC,
        reference_entry_bid=reference_bid,
        spread_at_entry=spread_at_entry,
    )
    assert pos3.stop_loss_price == 1.08
    assert pos3.reference_entry_bid == reference_bid


def test_spread_aware_broker_monetary_precision_boundary_buy_downstream_paths():
    # B1/B2 regression: rounded Position.entry_price must not be used for
    # spread-aware broker monetary P&L when canonical metadata is present.
    reference_bid = Decimal("1.0800000000000001")
    spread_at_entry = Decimal("0.00020")
    expected_ask = reference_bid + spread_at_entry
    assert Decimal(str(float(expected_ask))) != expected_ask

    exit_bid = Decimal("1.08100")
    ctx = BROKER_CTX
    spread_model = SpreadModel(spread_at_entry)
    expected_pnl = calculate_spread_aware_pnl_money(
        "BUY", reference_bid, exit_bid, Decimal("0.01"), ctx, spread_model
    )
    # (1.08100 - 1.0802000000000001) * 0.01 * 100000 = 0.799999999999900000
    assert expected_pnl == Decimal("0.799999999999900000")

    account = create_account(10000.00)
    pos = open_broker_position(
        account,
        "BUY",
        expected_ask,
        Decimal("0.01"),
        1.0799,
        EURUSDm_EXNESS_STANDARD_SPEC,
        reference_entry_bid=reference_bid,
        spread_at_entry=spread_at_entry,
    )

    pos_pnl = calculate_broker_position_pnl_money(pos, exit_bid, ctx)
    pos_unreal = calculate_broker_position_unrealized_pnl_money(pos, exit_bid, ctx)
    acc_unreal = calculate_broker_unrealized_pnl_money(account, exit_bid, ctx)
    equity = calculate_broker_equity_money(account, exit_bid, ctx)
    assert pos_pnl == expected_pnl
    assert pos_unreal == expected_pnl
    assert acc_unreal == expected_pnl
    assert equity == Decimal("10000.00") + expected_pnl

    close_pnl = close_broker_position(account, pos.position_id, exit_bid, ctx)
    assert close_pnl == expected_pnl
    # Account balance is float storage; monetary P&L correctness is exact via Decimal P&L.
    assert account.balance == float(Decimal("10000.00") + expected_pnl)
    assert account.open_positions == []
    assert account.quantity_mode is QuantityMode.BROKER_LOTS_MT5
    assert account.closed_positions[0]["pnl_money"] == expected_pnl


def test_spread_aware_broker_monetary_precision_boundary_sell_downstream_paths():
    # SELL spread-aware: effective entry=entry_bid, effective exit=bid_to_ask(exit_bid).
    reference_bid = Decimal("1.0800000000000001")
    spread_at_entry = Decimal("0.00020")
    assert Decimal(str(float(reference_bid))) != reference_bid

    exit_bid = Decimal("1.07900")
    ctx = BROKER_CTX
    spread_model = SpreadModel(spread_at_entry)
    expected_pnl = calculate_spread_aware_pnl_money(
        "SELL", reference_bid, exit_bid, Decimal("0.01"), ctx, spread_model
    )
    # effective exit ask = 1.07920; pnl = (1.0800000000000001 - 1.07920)*0.01*100000
    assert expected_pnl == Decimal("0.800000000000100000")

    account = create_account(10000.00)
    pos = open_broker_position(
        account,
        "SELL",
        reference_bid,  # canonical SELL spread-aware fill is reference BID
        Decimal("0.01"),
        1.0810,
        EURUSDm_EXNESS_STANDARD_SPEC,
        reference_entry_bid=reference_bid,
        spread_at_entry=spread_at_entry,
    )

    pos_pnl = calculate_broker_position_pnl_money(pos, exit_bid, ctx)
    pos_unreal = calculate_broker_position_unrealized_pnl_money(pos, exit_bid, ctx)
    acc_unreal = calculate_broker_unrealized_pnl_money(account, exit_bid, ctx)
    equity = calculate_broker_equity_money(account, exit_bid, ctx)
    assert pos_pnl == expected_pnl
    assert pos_unreal == expected_pnl
    assert acc_unreal == expected_pnl
    assert equity == Decimal("10000.00") + expected_pnl

    close_pnl = close_broker_position(account, pos.position_id, exit_bid, ctx)
    assert close_pnl == expected_pnl
    assert account.balance == float(Decimal("10000.00") + expected_pnl)
    assert account.closed_positions[0]["pnl_money"] == expected_pnl


def test_no_spread_metadata_broker_monetary_uses_existing_entry_price_path():
    account = create_account(10000.00)
    pos = open_broker_position(
        account,
        "BUY",
        1.08000,
        Decimal("0.01"),
        1.07900,
        EURUSDm_EXNESS_STANDARD_SPEC,
    )
    ctx = BROKER_CTX
    expected = calculate_pnl_money("BUY", 1.08000, 1.08100, Decimal("0.01"), ctx)
    assert calculate_broker_position_pnl_money(pos, 1.08100, ctx) == expected
    assert calculate_broker_unrealized_pnl_money(account, 1.08100, ctx) == expected
    assert calculate_broker_equity_money(account, 1.08100, ctx) == Decimal("10000.0") + expected


# --- Stage 3.2b.3a: broker-aware account opening primitive ---

from config.broker_spec import EURUSDm_EXNESS_STANDARD_SPEC
from portfolio.account_manager import open_broker_position


def test_open_broker_position_success_and_canonical_fields():
    account = create_account(10.00)
    pos = open_broker_position(
        account=account,
        action="buy",
        entry_price=1.08000,
        volume_lots=Decimal("0.01"),
        stop_loss_price=1.07900,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
    )
    assert pos.position_id == 1
    assert pos.action == "BUY"
    assert pos.quantity_mode is QuantityMode.BROKER_LOTS_MT5
    assert pos.volume_lots == Decimal("0.01")
    assert isinstance(pos.volume_lots, Decimal)
    assert pos.quantity == pytest.approx(0.01)
    assert account.next_position_id == 2
    assert account.quantity_mode is QuantityMode.BROKER_LOTS_MT5
    assert account.open_positions == [pos]


def test_open_broker_position_accepts_existing_broker_account():
    account = create_account(10.00)
    p1 = open_broker_position(account, "BUY", 1.08000, Decimal("0.01"), 1.07900, EURUSDm_EXNESS_STANDARD_SPEC)
    p2 = open_broker_position(account, "SELL", 1.08100, Decimal("0.02"), 1.08200, EURUSDm_EXNESS_STANDARD_SPEC)
    assert p1.position_id == 1
    assert p2.position_id == 2
    assert account.next_position_id == 3
    assert account.quantity_mode is QuantityMode.BROKER_LOTS_MT5
    assert [p.volume_lots for p in account.open_positions] == [Decimal("0.01"), Decimal("0.02")]


def test_open_broker_position_rejects_legacy_established_account_without_mutation():
    account = create_account(10.00)
    open_position(account, "BUY", 1.08000, 1000, 1.07900)
    snap = snapshot_account(account)
    with pytest.raises(ValueError, match="LEGACY_BASE_UNITS"):
        open_broker_position(account, "BUY", 1.08100, Decimal("0.01"), 1.08000, EURUSDm_EXNESS_STANDARD_SPEC)
    assert_account_unchanged(account, snap)


def test_open_broker_position_rejects_mixed_mode_account_without_mutation():
    account = Account(
        balance=10.0,
        open_positions=[make_legacy_position(position_id=1), make_broker_position(position_id=2)],
        closed_positions=[],
        next_position_id=3,
        quantity_mode=None,
    )
    snap = snapshot_account(account)
    with pytest.raises(ValueError, match="mixed position quantity modes"):
        open_broker_position(account, "BUY", 1.08100, Decimal("0.01"), 1.08000, EURUSDm_EXNESS_STANDARD_SPEC)
    assert_account_unchanged(account, snap)


def test_open_broker_position_rejects_corrupted_account_without_mutation():
    account = create_account(10.0)
    account.open_positions.append(make_broker_position(position_id=1))
    account.quantity_mode = QuantityMode.BROKER_LOTS_MT5
    object.__setattr__(account.open_positions[0], "volume_lots", Decimal("-1"))
    snap = snapshot_account(account)
    with pytest.raises(ValueError, match="volume_lots"):
        open_broker_position(account, "BUY", 1.08100, Decimal("0.01"), 1.08000, EURUSDm_EXNESS_STANDARD_SPEC)
    assert_account_unchanged(account, snap)


@pytest.mark.parametrize(
    "bad_volume",
    [True, False, "0.01", "abc", None, object(), Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity"), float("nan"), float("inf"), float("-inf"), 0, -1, Decimal("0"), Decimal("-0.01")],
)
def test_open_broker_position_rejects_invalid_volumes_without_mutation(bad_volume):
    account = create_account(10.0)
    snap = snapshot_account(account)
    with pytest.raises(ValueError):
        open_broker_position(account, "BUY", 1.08000, bad_volume, 1.07900, EURUSDm_EXNESS_STANDARD_SPEC)
    assert_account_unchanged(account, snap)


def test_open_broker_position_rejects_below_min_above_max_off_step_without_mutation():
    account = create_account(10.0)
    snap = snapshot_account(account)
    with pytest.raises(ValueError, match="below broker minimum"):
        open_broker_position(account, "BUY", 1.08000, Decimal("0.009"), 1.07900, EURUSDm_EXNESS_STANDARD_SPEC)
    assert_account_unchanged(account, snap)

    with pytest.raises(ValueError, match="above broker maximum"):
        open_broker_position(account, "BUY", 1.08000, Decimal("200.01"), 1.07900, EURUSDm_EXNESS_STANDARD_SPEC)
    assert_account_unchanged(account, snap)

    with pytest.raises(ValueError, match="not aligned to broker step"):
        open_broker_position(account, "BUY", 1.08000, Decimal("0.015"), 1.07900, EURUSDm_EXNESS_STANDARD_SPEC)
    assert_account_unchanged(account, snap)


def test_open_broker_position_does_not_round_explicit_volume():
    account = create_account(10.0)
    snap = snapshot_account(account)
    # Off-step explicit volume must be rejected, never rounded/floored.
    with pytest.raises(ValueError, match="not aligned"):
        open_broker_position(account, "BUY", 1.08000, Decimal("0.014"), 1.07900, EURUSDm_EXNESS_STANDARD_SPEC)
    assert_account_unchanged(account, snap)


def test_open_broker_position_preserves_exact_decimal_volume():
    account = create_account(10.0)
    pos = open_broker_position(account, "BUY", 1.08000, Decimal("0.10"), 1.07900, EURUSDm_EXNESS_STANDARD_SPEC)
    assert pos.volume_lots == Decimal("0.10")
    assert isinstance(pos.volume_lots, Decimal)
    assert str(pos.volume_lots) == "0.10"


def test_open_broker_position_rejects_invalid_action_price_stop_without_mutation():
    account = create_account(10.0)
    snap = snapshot_account(account)
    with pytest.raises(ValueError, match="Action must be BUY or SELL"):
        open_broker_position(account, "HOLD", 1.08000, Decimal("0.01"), 1.07900, EURUSDm_EXNESS_STANDARD_SPEC)
    assert_account_unchanged(account, snap)

    with pytest.raises(ValueError, match="Entry price must be greater than zero"):
        open_broker_position(account, "BUY", 0.0, Decimal("0.01"), 1.07900, EURUSDm_EXNESS_STANDARD_SPEC)
    assert_account_unchanged(account, snap)

    with pytest.raises(ValueError, match="BUY stop-loss must be below the entry price"):
        open_broker_position(account, "BUY", 1.08000, Decimal("0.01"), 1.08100, EURUSDm_EXNESS_STANDARD_SPEC)
    assert_account_unchanged(account, snap)


def test_existing_legacy_open_position_regression_unchanged():
    account = create_account(10.00)
    pos = open_position(account, "BUY", 1.08000, 1000, 1.07900)
    assert pos.quantity_mode is QuantityMode.LEGACY_BASE_UNITS
    assert pos.volume_lots is None
    assert pos.quantity == 1000.0
    assert account.quantity_mode is QuantityMode.LEGACY_BASE_UNITS


# --- Stage 3.2b.4.2: broker unrealized P&L and equity ---

from portfolio.account_manager import (
    calculate_broker_equity_money,
    calculate_broker_position_unrealized_pnl_money,
    calculate_broker_unrealized_pnl_money,
)


def test_broker_position_unrealized_pnl_buy_sell_zero_and_no_stop_loss_required():
    _account, buy = broker_account_with_position(action="BUY", entry=1.08000, stop=None, lots=Decimal("0.01"))
    _account2, sell = broker_account_with_position(action="SELL", entry=1.08000, stop=None, lots=Decimal("0.01"))
    assert buy.stop_loss_price is None
    assert sell.stop_loss_price is None

    assert calculate_broker_position_unrealized_pnl_money(buy, 1.08100, BROKER_CTX) == Decimal("1.00")
    assert calculate_broker_position_unrealized_pnl_money(buy, 1.07900, BROKER_CTX) == Decimal("-1.00")
    assert calculate_broker_position_unrealized_pnl_money(buy, 1.08000, BROKER_CTX) == Decimal("0")

    assert calculate_broker_position_unrealized_pnl_money(sell, 1.07900, BROKER_CTX) == Decimal("1.00")
    assert calculate_broker_position_unrealized_pnl_money(sell, 1.08100, BROKER_CTX) == Decimal("-1.00")
    assert calculate_broker_position_unrealized_pnl_money(sell, 1.08000, BROKER_CTX) == Decimal("0")


def test_broker_position_unrealized_pnl_uses_canonical_volume_lots():
    _account, pos = broker_account_with_position(action="BUY", entry=1.08000, lots=Decimal("0.02"))
    assert calculate_broker_position_unrealized_pnl_money(pos, 1.08100, BROKER_CTX) == Decimal("2.00")
    object.__setattr__(pos, "quantity", 999999.0)
    with pytest.raises(ValueError, match="quantity mirror does not match volume_lots"):
        calculate_broker_position_unrealized_pnl_money(pos, 1.08100, BROKER_CTX)


@pytest.mark.parametrize("bad_price", [0, -1.0, float("nan"), float("inf"), float("-inf"), True, False, "1.08", None])
def test_broker_position_unrealized_pnl_rejects_invalid_prices(bad_price):
    _account, pos = broker_account_with_position()
    with pytest.raises(ValueError):
        calculate_broker_position_unrealized_pnl_money(pos, bad_price, BROKER_CTX)


def test_broker_position_unrealized_pnl_rejects_legacy_and_invalid_context():
    legacy = Position(position_id=1, action="BUY", entry_price=1.08000, quantity=1000, stop_loss_price=1.07900)
    with pytest.raises(ValueError):
        calculate_broker_position_unrealized_pnl_money(legacy, 1.08100, BROKER_CTX)
    _account, pos = broker_account_with_position()
    with pytest.raises(ValueError):
        calculate_broker_position_unrealized_pnl_money(pos, 1.08100, MonetaryContext(mode=QuantityMode.LEGACY_BASE_UNITS))
    with pytest.raises(ValueError):
        calculate_broker_position_unrealized_pnl_money(pos, 1.08100, MonetaryContext(mode=QuantityMode.BROKER_LOTS_MT5, broker_spec=None))


def test_broker_unrealized_pnl_money_single_and_multiple_positions():
    account, p1 = broker_account_with_position(action="BUY", entry=1.08000, lots=Decimal("0.01"), balance=1000.0)
    p2 = open_broker_position(account, "SELL", 1.08100, Decimal("0.02"), 1.08200, EURUSDm_EXNESS_STANDARD_SPEC)
    snap = snapshot_account(account)

    total = calculate_broker_unrealized_pnl_money(account, 1.08050, BROKER_CTX)
    expected = (
        calculate_broker_position_unrealized_pnl_money(p1, 1.08050, BROKER_CTX)
        + calculate_broker_position_unrealized_pnl_money(p2, 1.08050, BROKER_CTX)
    )
    assert total == expected
    assert total == Decimal("1.5")
    assert isinstance(total, Decimal)
    assert_account_unchanged(account, snap)


def test_broker_unrealized_pnl_money_empty_established_broker_account_returns_zero():
    account = create_account(1000.0)
    account.quantity_mode = QuantityMode.BROKER_LOTS_MT5
    snap = snapshot_account(account)
    total = calculate_broker_unrealized_pnl_money(account, 1.08000, BROKER_CTX)
    assert total == Decimal("0")
    assert isinstance(total, Decimal)
    assert_account_unchanged(account, snap)


def test_broker_unrealized_pnl_ignores_closed_positions():
    account, p1 = broker_account_with_position(action="BUY", entry=1.08000, lots=Decimal("0.01"), balance=1000.0)
    close_broker_position(account, p1.position_id, 1.08100, BROKER_CTX)
    assert account.open_positions == []
    assert len(account.closed_positions) == 1
    snap = snapshot_account(account)
    total = calculate_broker_unrealized_pnl_money(account, 1.09000, BROKER_CTX)
    assert total == Decimal("0")
    assert_account_unchanged(account, snap)


def test_broker_unrealized_pnl_rejects_unset_legacy_mixed_corrupted_without_mutation():
    # unset
    account = create_account(1000.0)
    snap = snapshot_account(account)
    with pytest.raises(ValueError, match="BROKER_LOTS_MT5"):
        calculate_broker_unrealized_pnl_money(account, 1.08000, BROKER_CTX)
    assert_account_unchanged(account, snap)

    # unset but contains valid broker position: must reject without establishing mode
    account = Account(
        balance=1000.0,
        open_positions=[make_broker_position(position_id=1)],
        closed_positions=[],
        next_position_id=2,
        quantity_mode=None,
    )
    snap = snapshot_account(account)
    with pytest.raises(ValueError, match="BROKER_LOTS_MT5"):
        calculate_broker_unrealized_pnl_money(account, 1.08000, BROKER_CTX)
    assert account.quantity_mode is None
    assert account.balance == snap["balance"]
    assert account.open_positions == snap["open_positions"]
    assert account.closed_positions == snap["closed_positions"]
    assert account.next_position_id == snap["next_position_id"]

    # legacy
    account = create_account(1000.0)
    open_position(account, "BUY", 1.08000, 1000, 1.07900)
    snap = snapshot_account(account)
    with pytest.raises(ValueError, match="BROKER_LOTS_MT5"):
        calculate_broker_unrealized_pnl_money(account, 1.08000, BROKER_CTX)
    assert_account_unchanged(account, snap)

    # mixed
    account = Account(
        balance=1000.0,
        open_positions=[make_legacy_position(position_id=1), make_broker_position(position_id=2)],
        closed_positions=[],
        next_position_id=3,
        quantity_mode=QuantityMode.BROKER_LOTS_MT5,
    )
    snap = snapshot_account(account)
    with pytest.raises(ValueError, match="mixed|BROKER_LOTS_MT5|corrupted|invalid"):
        calculate_broker_unrealized_pnl_money(account, 1.08000, BROKER_CTX)
    assert account.quantity_mode == QuantityMode.BROKER_LOTS_MT5
    assert [p.position_id for p in account.open_positions] == [1, 2]

    # corrupted broker position
    account, pos = broker_account_with_position()
    object.__setattr__(pos, "volume_lots", Decimal("-1"))
    snap = snapshot_account(account)
    with pytest.raises(ValueError):
        calculate_broker_unrealized_pnl_money(account, 1.08000, BROKER_CTX)
    assert account.balance == snap["balance"]
    assert account.quantity_mode == snap["quantity_mode"]
    assert len(account.open_positions) == 1
    assert account.open_positions[0].volume_lots == Decimal("-1")


def test_broker_unrealized_pnl_rejects_invalid_price_without_mutation():
    account, _pos = broker_account_with_position()
    snap = snapshot_account(account)
    with pytest.raises(ValueError):
        calculate_broker_unrealized_pnl_money(account, float("nan"), BROKER_CTX)
    assert_account_unchanged(account, snap)


def test_broker_equity_money_calculations_and_return_type():
    account, _p1 = broker_account_with_position(action="BUY", entry=1.08000, lots=Decimal("0.01"), balance=1000.0)
    open_broker_position(account, "SELL", 1.08100, Decimal("0.02"), 1.08200, EURUSDm_EXNESS_STANDARD_SPEC)
    snap = snapshot_account(account)

    equity = calculate_broker_equity_money(account, 1.08050, BROKER_CTX)
    unrealized = calculate_broker_unrealized_pnl_money(account, 1.08050, BROKER_CTX)
    assert equity == Decimal(str(1000.0)) + unrealized
    assert equity == Decimal("1001.5")
    assert isinstance(equity, Decimal)
    assert_account_unchanged(account, snap)

    # negative floating
    equity_neg = calculate_broker_equity_money(account, 1.09000, BROKER_CTX)
    assert equity_neg < Decimal("1000.0")
    assert isinstance(equity_neg, Decimal)


def test_broker_equity_money_empty_account_and_invalid_inputs():
    account = create_account(1000.0)
    account.quantity_mode = QuantityMode.BROKER_LOTS_MT5
    assert calculate_broker_equity_money(account, 1.08000, BROKER_CTX) == Decimal("1000.0")

    account, _ = broker_account_with_position()
    snap = snapshot_account(account)
    with pytest.raises(ValueError):
        calculate_broker_equity_money(account, 1.08000, MonetaryContext(mode=QuantityMode.LEGACY_BASE_UNITS))
    assert_account_unchanged(account, snap)

    account.balance = float("nan")
    with pytest.raises(ValueError, match="Account balance must be a finite number"):
        calculate_broker_equity_money(account, 1.08000, BROKER_CTX)


# --- Stage 3.3.3b.1: additive spread metadata on Position ---


def test_broker_position_with_valid_spread_metadata():
    pos = Position(
        position_id=1,
        action="BUY",
        entry_price=1.08020,
        quantity=0.01,
        stop_loss_price=1.07900,
        quantity_mode=QuantityMode.BROKER_LOTS_MT5,
        volume_lots=Decimal("0.01"),
        reference_entry_bid=Decimal("1.08000"),
        spread_at_entry=Decimal("0.00020"),
    )
    assert pos.reference_entry_bid == Decimal("1.08000")
    assert pos.spread_at_entry == Decimal("0.00020")
    assert pos.entry_price == 1.08020
    assert pos.stop_loss_price == 1.07900


def test_broker_position_with_both_spread_metadata_absent():
    pos = Position(
        position_id=1,
        action="SELL",
        entry_price=1.08000,
        quantity=0.01,
        stop_loss_price=1.08100,
        quantity_mode=QuantityMode.BROKER_LOTS_MT5,
        volume_lots=Decimal("0.01"),
    )
    assert pos.reference_entry_bid is None
    assert pos.spread_at_entry is None


def test_legacy_position_with_spread_metadata_rejected():
    with pytest.raises(ValueError, match="Legacy positions must not include spread metadata"):
        Position(
            position_id=1,
            action="BUY",
            entry_price=1.08000,
            quantity=1000,
            stop_loss_price=1.07900,
            quantity_mode=QuantityMode.LEGACY_BASE_UNITS,
            volume_lots=None,
            reference_entry_bid=Decimal("1.08000"),
            spread_at_entry=Decimal("0.00020"),
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"reference_entry_bid": Decimal("1.08000"), "spread_at_entry": None},
        {"reference_entry_bid": None, "spread_at_entry": Decimal("0.00020")},
    ],
)
def test_partial_spread_metadata_rejected(kwargs):
    base = dict(
        position_id=1,
        action="BUY",
        entry_price=1.08020,
        quantity=0.01,
        stop_loss_price=1.07900,
        quantity_mode=QuantityMode.BROKER_LOTS_MT5,
        volume_lots=Decimal("0.01"),
    )
    base.update(kwargs)
    with pytest.raises(ValueError, match="both be present or both be absent"):
        Position(**base)


@pytest.mark.parametrize("bad_ref", [Decimal("0"), Decimal("-1"), 0, -1.0, 0.0])
def test_non_positive_reference_bid_rejected(bad_ref):
    with pytest.raises(ValueError, match="reference_entry_bid"):
        Position(
            position_id=1,
            action="BUY",
            entry_price=1.08020,
            quantity=0.01,
            stop_loss_price=1.07900,
            quantity_mode=QuantityMode.BROKER_LOTS_MT5,
            volume_lots=Decimal("0.01"),
            reference_entry_bid=bad_ref,
            spread_at_entry=Decimal("0.00020"),
        )


@pytest.mark.parametrize("bad_spread", [Decimal("-0.00001"), -0.00001, -1])
def test_negative_spread_rejected(bad_spread):
    with pytest.raises(ValueError, match="spread_at_entry"):
        Position(
            position_id=1,
            action="BUY",
            entry_price=1.08020,
            quantity=0.01,
            stop_loss_price=1.07900,
            quantity_mode=QuantityMode.BROKER_LOTS_MT5,
            volume_lots=Decimal("0.01"),
            reference_entry_bid=Decimal("1.08000"),
            spread_at_entry=bad_spread,
        )


@pytest.mark.parametrize(
    "bad_value",
    [float("nan"), float("inf"), float("-inf"), Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity")],
)
def test_spread_metadata_nan_infinity_rejected(bad_value):
    with pytest.raises(ValueError):
        Position(
            position_id=1,
            action="BUY",
            entry_price=1.08020,
            quantity=0.01,
            stop_loss_price=1.07900,
            quantity_mode=QuantityMode.BROKER_LOTS_MT5,
            volume_lots=Decimal("0.01"),
            reference_entry_bid=bad_value,
            spread_at_entry=Decimal("0.00020"),
        )
    with pytest.raises(ValueError):
        Position(
            position_id=1,
            action="BUY",
            entry_price=1.08020,
            quantity=0.01,
            stop_loss_price=1.07900,
            quantity_mode=QuantityMode.BROKER_LOTS_MT5,
            volume_lots=Decimal("0.01"),
            reference_entry_bid=Decimal("1.08000"),
            spread_at_entry=bad_value,
        )


@pytest.mark.parametrize("bad_ref", [True, False, "1.08000", [], {}])
def test_boolean_or_unsupported_reference_bid_rejected(bad_ref):
    with pytest.raises(ValueError, match="reference_entry_bid"):
        Position(
            position_id=1,
            action="BUY",
            entry_price=1.08020,
            quantity=0.01,
            stop_loss_price=1.07900,
            quantity_mode=QuantityMode.BROKER_LOTS_MT5,
            volume_lots=Decimal("0.01"),
            reference_entry_bid=bad_ref,
            spread_at_entry=Decimal("0.00020"),
        )


@pytest.mark.parametrize("bad_spread", [True, False, "0.00020", [], {}])
def test_boolean_or_unsupported_spread_rejected(bad_spread):
    with pytest.raises(ValueError, match="spread_at_entry"):
        Position(
            position_id=1,
            action="BUY",
            entry_price=1.08020,
            quantity=0.01,
            stop_loss_price=1.07900,
            quantity_mode=QuantityMode.BROKER_LOTS_MT5,
            volume_lots=Decimal("0.01"),
            reference_entry_bid=Decimal("1.08000"),
            spread_at_entry=bad_spread,
        )


def test_zero_spread_accepted_for_broker_metadata():
    pos = Position(
        position_id=1,
        action="SELL",
        entry_price=1.08000,
        quantity=0.01,
        stop_loss_price=1.08100,
        quantity_mode=QuantityMode.BROKER_LOTS_MT5,
        volume_lots=Decimal("0.01"),
        reference_entry_bid=Decimal("1.08000"),
        spread_at_entry=Decimal("0"),
    )
    assert pos.spread_at_entry == Decimal("0")


def test_spread_metadata_immutable_after_construction():
    pos = Position(
        position_id=1,
        action="BUY",
        entry_price=1.08020,
        quantity=0.01,
        stop_loss_price=1.07900,
        quantity_mode=QuantityMode.BROKER_LOTS_MT5,
        volume_lots=Decimal("0.01"),
        reference_entry_bid=Decimal("1.08000"),
        spread_at_entry=Decimal("0.00020"),
    )
    with pytest.raises(AttributeError, match="reference_entry_bid is immutable"):
        pos.reference_entry_bid = Decimal("1.08010")
    with pytest.raises(AttributeError, match="spread_at_entry is immutable"):
        pos.spread_at_entry = Decimal("0.00030")


def test_corrupted_spread_metadata_detected_by_account_validation():
    account, pos = broker_account_with_position()
    object.__setattr__(pos, "reference_entry_bid", Decimal("1.08000"))
    object.__setattr__(pos, "spread_at_entry", None)
    with pytest.raises(ValueError, match="both be present or both be absent|spread metadata"):
        validate_account_quantity_mode(account)

    account2, pos2 = broker_account_with_position()
    object.__setattr__(pos2, "reference_entry_bid", Decimal("1.08000"))
    object.__setattr__(pos2, "spread_at_entry", Decimal("0.00020"))
    object.__setattr__(pos2, "reference_entry_bid", Decimal("-1"))
    with pytest.raises(ValueError, match="invalid reference_entry_bid"):
        validate_account_quantity_mode(account2)

    account3, pos3 = broker_account_with_position()
    object.__setattr__(pos3, "reference_entry_bid", Decimal("1.08000"))
    object.__setattr__(pos3, "spread_at_entry", Decimal("-0.0001"))
    with pytest.raises(ValueError, match="invalid spread_at_entry"):
        validate_account_quantity_mode(account3)


def test_positional_constructor_compatibility_preserved():
    legacy = Position(1, "BUY", 1.08000, 1000, 1.07900)
    assert legacy.reference_entry_bid is None
    assert legacy.spread_at_entry is None

    broker = Position(2, "BUY", 1.08000, 0.01, 1.07900, QuantityMode.BROKER_LOTS_MT5, Decimal("0.01"))
    assert broker.reference_entry_bid is None
    assert broker.spread_at_entry is None


# --- Stage 3.4.3b.1: entry commission accounting ---


from config.commission import CommissionBasis, CommissionModel


def test_open_broker_position_deducts_entry_commission_atomically():
    account = create_account(1000.00, account_currency="USD")
    model = CommissionModel(rate=Decimal("3.5"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    pos = open_broker_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        volume_lots=Decimal("0.10"),
        stop_loss_price=1.07900,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
        commission_model=model,
        account_currency="USD",
    )
    assert account.balance == pytest.approx(999.65)
    assert pos.entry_commission_money == Decimal("0.35")
    assert pos.exit_commission_money == Decimal("0")
    assert pos.total_commission_money == Decimal("0.35")
    assert pos.commission_currency == "USD"
    assert pos.commission_basis == CommissionBasis.PER_LOT_PER_SIDE
    assert pos.commission_rate == Decimal("3.5")


def test_open_broker_position_zero_commission_preserves_behavior():
    account = create_account(1000.00, account_currency="USD")
    model = CommissionModel(rate=Decimal("0"), currency="USD", basis=CommissionBasis.PER_LOT_ROUND_TRIP)
    pos = open_broker_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        volume_lots=Decimal("0.10"),
        stop_loss_price=1.07900,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
        commission_model=model,
        account_currency="USD",
    )
    assert account.balance == pytest.approx(1000.00)
    assert pos.entry_commission_money == Decimal("0")
    assert pos.exit_commission_money == Decimal("0")
    assert pos.total_commission_money == Decimal("0")
    assert pos.commission_currency == "USD"


def test_open_broker_position_missing_commission_model_preserves_behavior():
    account = create_account(1000.00)
    pos = open_broker_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        volume_lots=Decimal("0.10"),
        stop_loss_price=1.07900,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
    )
    assert account.balance == pytest.approx(1000.00)
    assert pos.entry_commission_money is None
    assert pos.commission_currency is None


def test_open_broker_position_rejects_currency_mismatch_before_mutation():
    account = create_account(1000.00, account_currency="USD")
    model = CommissionModel(rate=Decimal("1"), currency="EUR", basis=CommissionBasis.PER_LOT_PER_SIDE)
    snap = (account.balance, account.next_position_id, account.quantity_mode, list(account.open_positions))
    with pytest.raises(ValueError, match="commission currency must match account currency"):
        open_broker_position(
            account=account,
            action="BUY",
            entry_price=1.08000,
            volume_lots=Decimal("0.10"),
            stop_loss_price=1.07900,
            broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
            commission_model=model,
            account_currency="USD",
        )
    assert (account.balance, account.next_position_id, account.quantity_mode, list(account.open_positions)) == snap


def test_open_broker_position_rejects_missing_account_currency_for_nonzero_commission():
    account = create_account(1000.00)
    model = CommissionModel(rate=Decimal("1"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    snap = (account.balance, account.next_position_id, account.quantity_mode, list(account.open_positions))
    with pytest.raises(ValueError, match="account_currency is required for non-zero commission"):
        open_broker_position(
            account=account,
            action="BUY",
            entry_price=1.08000,
            volume_lots=Decimal("0.10"),
            stop_loss_price=1.07900,
            broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
            commission_model=model,
        )
    assert (account.balance, account.next_position_id, account.quantity_mode, list(account.open_positions)) == snap


def test_open_broker_position_uses_canonical_volume_lots_for_commission():
    account = create_account(1000.00, account_currency="USD")
    model = CommissionModel(rate=Decimal("2"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    pos = open_broker_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        volume_lots=Decimal("0.10"),
        stop_loss_price=1.07900,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
        commission_model=model,
        account_currency="USD",
    )
    assert pos.volume_lots == Decimal("0.10")
    assert pos.entry_commission_money == Decimal("0.20")
    assert account.balance == pytest.approx(999.80)


def test_position_commission_metadata_immutable():
    account = create_account(1000.00, account_currency="USD")
    model = CommissionModel(rate=Decimal("1"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    pos = open_broker_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        volume_lots=Decimal("0.10"),
        stop_loss_price=1.07900,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
        commission_model=model,
        account_currency="USD",
    )
    with pytest.raises(AttributeError):
        pos.entry_commission_money = Decimal("0")  # type: ignore[misc]


def test_open_broker_position_rolls_back_on_position_append_failure(monkeypatch):
    account = create_account(1000.00, account_currency="USD")
    model = CommissionModel(rate=Decimal("1"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)

    class BoomList(list):
        def append(self, _pos):
            raise RuntimeError("append failed")

    account.open_positions = BoomList(account.open_positions)
    snap = (account.balance, account.next_position_id, account.quantity_mode, list(account.open_positions), account.account_currency)
    with pytest.raises(RuntimeError, match="append failed"):
        open_broker_position(
            account=account,
            action="BUY",
            entry_price=1.08000,
            volume_lots=Decimal("0.10"),
            stop_loss_price=1.07900,
            broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
            commission_model=model,
            account_currency="USD",
        )
    assert (account.balance, account.next_position_id, account.quantity_mode, list(account.open_positions), account.account_currency) == snap


def test_open_broker_position_rejects_explicit_account_currency_conflict_before_mutation():
    account = create_account(1000.00, account_currency="USD")
    model = CommissionModel(rate=Decimal("1"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    snap = (
        account.balance,
        account.next_position_id,
        account.quantity_mode,
        list(account.open_positions),
        account.account_currency,
    )
    with pytest.raises(ValueError, match="account_currency does not match account.account_currency"):
        open_broker_position(
            account=account,
            action="BUY",
            entry_price=1.08000,
            volume_lots=Decimal("0.10"),
            stop_loss_price=1.07900,
            broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
            commission_model=model,
            account_currency="EUR",
        )
    assert (
        account.balance,
        account.next_position_id,
        account.quantity_mode,
        list(account.open_positions),
        account.account_currency,
    ) == snap


def test_close_broker_position_no_commission_model_preserves_behavior_and_schema():
    account, pos = broker_account_with_position(action="BUY", entry=1.08000, lots=Decimal("0.01"), balance=1000.0)
    snap_open = snapshot_account(account)
    pnl = close_broker_position(account, pos.position_id, 1.08100, BROKER_CTX)

    assert pnl == Decimal("1.00")
    assert account.balance == pytest.approx(1001.0)
    assert account.open_positions == []
    assert len(account.closed_positions) == 1
    rec = account.closed_positions[0]
    assert rec["pnl_money"] == Decimal("1.00")
    assert rec["entry_commission_money"] is None
    assert rec["exit_commission_money"] is None
    assert rec["total_commission_money"] is None
    assert rec["net_pnl_money"] is None
    assert rec["commission_currency"] is None
    assert rec["commission_basis"] is None
    assert rec["commission_rate"] is None
    assert account.account_currency is None
    assert snap_open["balance"] == 1000.0


def test_close_broker_position_zero_rate_commission_distinguishable_and_net_equals_gross():
    account = create_account(1000.00, account_currency="USD")
    model = CommissionModel(rate=Decimal("0"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    pos = open_broker_position(
        account=account,
        action="BUY",
        entry_price=Decimal("1.08000"),
        volume_lots=Decimal("0.10"),
        stop_loss_price=1.07900,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
        commission_model=model,
        account_currency="USD",
    )
    assert account.balance == pytest.approx(1000.0)

    pnl = close_broker_position(account, pos.position_id, Decimal("1.08100"), BROKER_CTX)
    assert pnl == Decimal("10.00000")
    assert account.balance == pytest.approx(1010.0)
    rec = account.closed_positions[0]
    assert rec["pnl_money"] == Decimal("10.00000")
    assert rec["entry_commission_money"] == Decimal("0")
    assert rec["exit_commission_money"] == Decimal("0")
    assert rec["total_commission_money"] == Decimal("0")
    assert rec["net_pnl_money"] == Decimal("10.00000")
    assert rec["commission_currency"] == "USD"
    assert rec["commission_basis"] == CommissionBasis.PER_LOT_PER_SIDE
    assert rec["commission_rate"] == Decimal("0")


@pytest.mark.parametrize(
    "basis,expected_entry,expected_exit",
    [
        (CommissionBasis.PER_LOT_PER_SIDE, Decimal("0.35"), Decimal("0.35")),
        (CommissionBasis.PER_LOT_ROUND_TRIP, Decimal("0.175"), Decimal("0.175")),
    ],
)
def test_close_broker_position_recomputes_exit_commission_from_metadata_not_stored_fields(
    basis, expected_entry, expected_exit
):
    account = create_account(1000.00, account_currency="USD")
    model = CommissionModel(rate=Decimal("3.5"), currency="USD", basis=basis)
    pos = open_broker_position(
        account=account,
        action="BUY",
        entry_price=Decimal("1.08000"),
        volume_lots=Decimal("0.10"),
        stop_loss_price=1.07900,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
        commission_model=model,
        account_currency="USD",
    )
    balance_after_open = account.balance
    entry_commission = pos.entry_commission_money
    assert entry_commission == expected_entry

    # Internally consistent but stale opening-stage metadata: exit not yet finalized.
    # Close must recompute exit from immutable rate/basis/canonical volume_lots.
    object.__setattr__(pos, "exit_commission_money", Decimal("0"))
    object.__setattr__(pos, "total_commission_money", entry_commission)
    pos_meta_before = (
        pos.entry_commission_money,
        pos.exit_commission_money,
        pos.total_commission_money,
        pos.commission_currency,
        pos.commission_basis,
        pos.commission_rate,
        pos.volume_lots,
    )

    pnl = close_broker_position(account, pos.position_id, Decimal("1.08100"), BROKER_CTX)

    expected_total = entry_commission + expected_exit
    expected_net = pnl - entry_commission - expected_exit
    assert pnl == Decimal("10.00000")
    assert account.balance == pytest.approx(float(Decimal(str(balance_after_open)) + pnl - expected_exit))
    rec = account.closed_positions[0]
    assert rec["pnl_money"] == Decimal("10.00000")
    assert rec["entry_commission_money"] == entry_commission
    assert rec["exit_commission_money"] == expected_exit
    assert rec["total_commission_money"] == expected_total
    assert rec["net_pnl_money"] == expected_net
    assert rec["commission_currency"] == "USD"
    assert rec["commission_basis"] == basis
    assert rec["commission_rate"] == Decimal("3.5")
    assert (
        pos.entry_commission_money,
        pos.exit_commission_money,
        pos.total_commission_money,
        pos.commission_currency,
        pos.commission_basis,
        pos.commission_rate,
        pos.volume_lots,
    ) == pos_meta_before


def test_close_broker_position_round_trip_exact_split():
    account = create_account(1000.00, account_currency="USD")
    model = CommissionModel(rate=Decimal("7"), currency="USD", basis=CommissionBasis.PER_LOT_ROUND_TRIP)
    pos = open_broker_position(
        account=account,
        action="BUY",
        entry_price=Decimal("1.08000"),
        volume_lots=Decimal("1.00"),
        stop_loss_price=1.07900,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
        commission_model=model,
        account_currency="USD",
    )
    assert account.balance == pytest.approx(996.5)  # 3.5 entry

    pnl = close_broker_position(account, pos.position_id, Decimal("1.08100"), BROKER_CTX)
    assert pnl == Decimal("100.00000")
    rec = account.closed_positions[0]
    assert rec["entry_commission_money"] == Decimal("3.5")
    assert rec["exit_commission_money"] == Decimal("3.5")
    assert rec["total_commission_money"] == Decimal("7.0")
    assert rec["entry_commission_money"] + rec["exit_commission_money"] == rec["total_commission_money"]
    assert rec["net_pnl_money"] == Decimal("93.00000")
    assert account.balance == pytest.approx(1093.0)


def test_close_broker_position_spread_aware_gross_pnl_unchanged_and_exit_commission_deducted():
    account = create_account(1000.00, account_currency="USD")
    model = CommissionModel(rate=Decimal("2"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    pos = open_broker_position(
        account=account,
        action="BUY",
        entry_price=Decimal("1.08020"),
        volume_lots=Decimal("0.10"),
        stop_loss_price=1.07900,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
        reference_entry_bid=Decimal("1.08000"),
        spread_at_entry=Decimal("0.00020"),
        commission_model=model,
        account_currency="USD",
    )
    assert account.balance == pytest.approx(999.80)  # 0.2 entry

    pnl = close_broker_position(account, pos.position_id, Decimal("1.08100"), BROKER_CTX)
    assert pnl == Decimal("8.0000000")  # gross spread-aware pnl unchanged
    assert account.balance == pytest.approx(1007.60)  # +8 gross -0.2 exit
    rec = account.closed_positions[0]
    assert rec["pnl_money"] == Decimal("8.0000000")
    assert rec["exit_commission_money"] == Decimal("0.2")
    assert rec["total_commission_money"] == Decimal("0.4")
    assert rec["net_pnl_money"] == Decimal("7.6000000")


def test_close_broker_position_rejects_commission_currency_mismatch_before_mutation():
    account = create_account(1000.00, account_currency="USD")
    model = CommissionModel(rate=Decimal("1"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    pos = open_broker_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        volume_lots=Decimal("0.10"),
        stop_loss_price=1.07900,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
        commission_model=model,
        account_currency="USD",
    )
    # Corrupt account currency after open to simulate mismatch boundary.
    account.account_currency = "EUR"
    snap = snapshot_account(account)
    with pytest.raises(ValueError, match="commission currency must match account currency"):
        close_broker_position(account, pos.position_id, 1.08100, BROKER_CTX)
    assert_account_unchanged(account, snap)
    assert account.account_currency == "EUR"


def test_close_broker_position_allows_missing_account_currency_with_valid_position_metadata():
    account = create_account(1000.00, account_currency="USD")
    model = CommissionModel(rate=Decimal("1"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    pos = open_broker_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        volume_lots=Decimal("0.10"),
        stop_loss_price=1.07900,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
        commission_model=model,
        account_currency="USD",
    )
    account.account_currency = None  # allowed by 3.4.3b.2a rule; do not infer
    pnl = close_broker_position(account, pos.position_id, 1.08100, BROKER_CTX)
    assert pnl == Decimal("10.00000")
    assert account.account_currency is None
    rec = account.closed_positions[0]
    assert rec["commission_currency"] == "USD"
    assert rec["exit_commission_money"] == Decimal("0.1")


# --- Stage 3.4.3d.1: broker liquidation equity helpers ---


from portfolio.account_manager import (
    calculate_broker_estimated_exit_commission_money,
    calculate_broker_liquidation_equity_money,
    estimate_broker_position_exit_commission_money,
)


def test_broker_liquidation_equity_no_open_positions():
    account = create_account(1000.00, account_currency="USD")
    account.quantity_mode = QuantityMode.BROKER_LOTS_MT5
    snap = snapshot_account(account)

    assert calculate_broker_estimated_exit_commission_money(account) == Decimal("0")
    assert calculate_broker_liquidation_equity_money(account, 1.08000, BROKER_CTX) == Decimal("1000.00")
    assert calculate_broker_equity_money(account, 1.08000, BROKER_CTX) == Decimal("1000.00")
    assert_account_unchanged(account, snap)


def test_broker_liquidation_equity_positions_without_commission_metadata():
    account = create_account(1000.00)
    pos = open_broker_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        volume_lots=Decimal("0.10"),
        stop_loss_price=1.07900,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
    )
    snap = snapshot_account(account)
    gross = calculate_broker_position_pnl_money(pos, 1.08100, BROKER_CTX)
    assert calculate_broker_estimated_exit_commission_money(account) == Decimal("0")
    liquidation = calculate_broker_liquidation_equity_money(account, 1.08100, BROKER_CTX)
    gross_equity = calculate_broker_equity_money(account, 1.08100, BROKER_CTX)
    assert liquidation == gross_equity
    assert liquidation == Decimal("1000.00") + gross
    assert_account_unchanged(account, snap)


@pytest.mark.parametrize(
    "basis,expected_exit",
    [
        (CommissionBasis.PER_LOT_PER_SIDE, Decimal("0.35")),
        (CommissionBasis.PER_LOT_ROUND_TRIP, Decimal("0.175")),
    ],
)
def test_broker_liquidation_equity_commission_bearing_buy_both_bases(basis, expected_exit):
    account = create_account(1000.00, account_currency="USD")
    model = CommissionModel(rate=Decimal("3.5"), currency="USD", basis=basis)
    pos = open_broker_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        volume_lots=Decimal("0.10"),
        stop_loss_price=1.07900,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
        commission_model=model,
        account_currency="USD",
    )
    balance_after_entry = Decimal(str(account.balance))
    snap = snapshot_account(account)
    gross = calculate_broker_position_pnl_money(pos, 1.08100, BROKER_CTX)
    estimated_exit = estimate_broker_position_exit_commission_money(pos, account)
    liquidation = calculate_broker_liquidation_equity_money(account, 1.08100, BROKER_CTX)
    gross_equity = calculate_broker_equity_money(account, 1.08100, BROKER_CTX)

    assert estimated_exit == expected_exit
    assert calculate_broker_estimated_exit_commission_money(account) == expected_exit
    assert liquidation == balance_after_entry + gross - expected_exit
    assert gross_equity == balance_after_entry + gross
    assert liquidation == gross_equity - expected_exit
    assert_account_unchanged(account, snap)


def test_broker_liquidation_equity_commission_bearing_sell():
    account = create_account(1000.00, account_currency="USD")
    model = CommissionModel(rate=Decimal("3.5"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    pos = open_broker_position(
        account=account,
        action="SELL",
        entry_price=1.08000,
        volume_lots=Decimal("0.10"),
        stop_loss_price=1.08100,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
        commission_model=model,
        account_currency="USD",
    )
    balance_after_entry = Decimal(str(account.balance))
    snap = snapshot_account(account)
    gross = calculate_broker_position_pnl_money(pos, 1.07900, BROKER_CTX)
    liquidation = calculate_broker_liquidation_equity_money(account, 1.07900, BROKER_CTX)
    assert gross == Decimal("10.00000")
    assert liquidation == balance_after_entry + gross - Decimal("0.35")
    assert_account_unchanged(account, snap)


def test_broker_liquidation_equity_zero_rate_commission_metadata_preserved():
    account = create_account(1000.00, account_currency="USD")
    model = CommissionModel(rate=Decimal("0"), currency="USD", basis=CommissionBasis.PER_LOT_ROUND_TRIP)
    pos = open_broker_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        volume_lots=Decimal("0.10"),
        stop_loss_price=1.07900,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
        commission_model=model,
        account_currency="USD",
    )
    snap = snapshot_account(account)
    assert estimate_broker_position_exit_commission_money(pos, account) == Decimal("0")
    assert calculate_broker_liquidation_equity_money(account, 1.08100, BROKER_CTX) == calculate_broker_equity_money(account, 1.08100, BROKER_CTX)
    assert pos.commission_currency == "USD"
    assert pos.commission_basis == CommissionBasis.PER_LOT_ROUND_TRIP
    assert pos.commission_rate == Decimal("0")
    assert_account_unchanged(account, snap)


def test_broker_liquidation_equity_spread_aware_position():
    account = create_account(1000.00, account_currency="USD")
    model = CommissionModel(rate=Decimal("2"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    pos = open_broker_position(
        account=account,
        action="BUY",
        entry_price=Decimal("1.08020"),
        volume_lots=Decimal("0.10"),
        stop_loss_price=1.07900,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
        reference_entry_bid=Decimal("1.08000"),
        spread_at_entry=Decimal("0.00020"),
        commission_model=model,
        account_currency="USD",
    )
    balance_after_entry = Decimal(str(account.balance))
    snap = snapshot_account(account)
    gross = calculate_broker_position_pnl_money(pos, Decimal("1.08100"), BROKER_CTX)
    liquidation = calculate_broker_liquidation_equity_money(account, Decimal("1.08100"), BROKER_CTX)
    assert gross == Decimal("8.0000000")
    assert liquidation == balance_after_entry + gross - Decimal("0.2")
    assert_account_unchanged(account, snap)


def test_broker_liquidation_equity_multiple_open_positions():
    account = create_account(2000.00, account_currency="USD")
    model_a = CommissionModel(rate=Decimal("3.5"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    model_b = CommissionModel(rate=Decimal("7"), currency="USD", basis=CommissionBasis.PER_LOT_ROUND_TRIP)
    pos_a = open_broker_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        volume_lots=Decimal("0.10"),
        stop_loss_price=1.07900,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
        commission_model=model_a,
        account_currency="USD",
    )
    pos_b = open_broker_position(
        account=account,
        action="SELL",
        entry_price=1.09000,
        volume_lots=Decimal("0.20"),
        stop_loss_price=1.09100,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
        commission_model=model_b,
        account_currency="USD",
    )
    pos_c = open_broker_position(
        account=account,
        action="BUY",
        entry_price=1.07000,
        volume_lots=Decimal("0.05"),
        stop_loss_price=1.06900,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
    )
    snap = snapshot_account(account)
    gross_total = (
        calculate_broker_position_pnl_money(pos_a, 1.08100, BROKER_CTX)
        + calculate_broker_position_pnl_money(pos_b, 1.08900, BROKER_CTX)
        + calculate_broker_position_pnl_money(pos_c, 1.07100, BROKER_CTX)
    )
    expected_exit = Decimal("0.35") + Decimal("0.70") + Decimal("0")
    liquidation = calculate_broker_liquidation_equity_money(account, 1.08100, BROKER_CTX)
    # Use one price for all positions in this single-symbol model call context where possible;
    # here we validate total via explicit components using the same mark per position by calculating directly.
    # Recompute with consistent per-position marks for API semantics: liquidation helper takes one current_price.
    gross_same_mark = (
        calculate_broker_position_pnl_money(pos_a, 1.08100, BROKER_CTX)
        + calculate_broker_position_pnl_money(pos_b, 1.08100, BROKER_CTX)
        + calculate_broker_position_pnl_money(pos_c, 1.08100, BROKER_CTX)
    )
    assert calculate_broker_estimated_exit_commission_money(account) == expected_exit
    assert liquidation == Decimal(str(account.balance)) + gross_same_mark - expected_exit
    assert liquidation != Decimal(str(account.balance)) + gross_total - expected_exit
    assert_account_unchanged(account, snap)


def test_broker_liquidation_equity_entry_commission_not_deducted_again():
    account = create_account(1000.00, account_currency="USD")
    model = CommissionModel(rate=Decimal("5"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    pos = open_broker_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        volume_lots=Decimal("0.10"),
        stop_loss_price=1.07900,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
        commission_model=model,
        account_currency="USD",
    )
    # Entry commission 0.5 deducted at open; balance 999.5. Exit reserve 0.5 only once.
    assert account.balance == pytest.approx(999.5)
    liquidation = calculate_broker_liquidation_equity_money(account, 1.08000, BROKER_CTX)
    assert liquidation == Decimal("999.5") + Decimal("0") - Decimal("0.5")
    assert liquidation == Decimal("999.0")


def test_broker_liquidation_equity_estimated_exit_subtracted_exactly_once():
    account = create_account(1000.00, account_currency="USD")
    model = CommissionModel(rate=Decimal("2"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    pos = open_broker_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        volume_lots=Decimal("0.10"),
        stop_loss_price=1.07900,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
        commission_model=model,
        account_currency="USD",
    )
    snap = snapshot_account(account)
    l1 = calculate_broker_liquidation_equity_money(account, 1.08100, BROKER_CTX)
    l2 = calculate_broker_liquidation_equity_money(account, 1.08100, BROKER_CTX)
    gross = calculate_broker_position_pnl_money(pos, 1.08100, BROKER_CTX)
    assert l1 == l2
    assert l1 == Decimal(str(account.balance)) + gross - Decimal("0.2")
    assert l1 != Decimal(str(account.balance)) + gross - Decimal("0.4")
    assert_account_unchanged(account, snap)


def test_broker_liquidation_equity_corrupted_commission_metadata_fails_closed():
    account = create_account(1000.00, account_currency="USD")
    model = CommissionModel(rate=Decimal("1"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    pos = open_broker_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        volume_lots=Decimal("0.10"),
        stop_loss_price=1.07900,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
        commission_model=model,
        account_currency="USD",
    )
    object.__setattr__(pos, "commission_currency", "US")
    snap = snapshot_account(account)
    with pytest.raises(ValueError, match="invalid commission_currency|currency"):
        calculate_broker_liquidation_equity_money(account, 1.08100, BROKER_CTX)
    with pytest.raises(ValueError, match="invalid commission_currency|currency"):
        estimate_broker_position_exit_commission_money(pos, account)
    assert_account_unchanged(account, snap)


def test_broker_liquidation_equity_account_currency_inconsistency_fails_closed():
    account = create_account(1000.00, account_currency="USD")
    model = CommissionModel(rate=Decimal("1"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    open_broker_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        volume_lots=Decimal("0.10"),
        stop_loss_price=1.07900,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
        commission_model=model,
        account_currency="USD",
    )
    account.account_currency = "EUR"
    snap = snapshot_account(account)
    with pytest.raises(ValueError, match="commission currency must match account currency"):
        calculate_broker_liquidation_equity_money(account, 1.08100, BROKER_CTX)
    assert_account_unchanged(account, snap)
    assert account.account_currency == "EUR"


def test_existing_calculate_broker_equity_money_unchanged_with_commission_positions():
    account = create_account(1000.00, account_currency="USD")
    model = CommissionModel(rate=Decimal("3.5"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    pos = open_broker_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        volume_lots=Decimal("0.10"),
        stop_loss_price=1.07900,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
        commission_model=model,
        account_currency="USD",
    )
    snap = snapshot_account(account)
    gross = calculate_broker_position_pnl_money(pos, 1.08100, BROKER_CTX)
    equity = calculate_broker_equity_money(account, 1.08100, BROKER_CTX)
    liquidation = calculate_broker_liquidation_equity_money(account, 1.08100, BROKER_CTX)
    assert equity == Decimal(str(account.balance)) + gross
    assert liquidation == equity - Decimal("0.35")
    assert equity != liquidation
    assert_account_unchanged(account, snap)


def test_broker_liquidation_equity_read_only_no_mutation():
    account = create_account(1000.00, account_currency="USD")
    model = CommissionModel(rate=Decimal("1"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    open_broker_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        volume_lots=Decimal("0.10"),
        stop_loss_price=1.07900,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
        commission_model=model,
        account_currency="USD",
    )
    snap = snapshot_account(account)
    before = (
        account.balance,
        list(account.open_positions),
        list(account.closed_positions),
        account.next_position_id,
        account.quantity_mode,
        account.account_currency,
    )
    _ = calculate_broker_estimated_exit_commission_money(account)
    _ = calculate_broker_liquidation_equity_money(account, 1.08100, BROKER_CTX)
    _ = calculate_broker_equity_money(account, 1.08100, BROKER_CTX)
    after = (
        account.balance,
        list(account.open_positions),
        list(account.closed_positions),
        account.next_position_id,
        account.quantity_mode,
        account.account_currency,
    )
    assert before == after
    assert_account_unchanged(account, snap)
