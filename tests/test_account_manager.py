from decimal import Decimal

import pytest

from config.quantity import QuantityMode
from portfolio.account_manager import (
    Position,
    calculate_equity,
    calculate_position_pnl,
    calculate_unrealized_pnl,
    close_position,
    create_account,
    open_position,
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
