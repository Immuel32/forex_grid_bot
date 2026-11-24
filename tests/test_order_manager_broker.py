from decimal import Decimal

from config.spread import SpreadModel

import pytest

from config.broker_spec import EURUSDm_EXNESS_STANDARD_SPEC
from config.instrument import EURUSD_SPEC, InstrumentSpec
from config.quantity import QuantityMode
from execution.order_manager import (
    clear_simulated_broker_orders,
    place_simulated_broker_order,
    place_simulated_order,
    simulated_broker_orders,
    simulated_orders,
)
from portfolio.account_manager import Account, create_account, open_position


@pytest.fixture(autouse=True)
def clear_orders():
    simulated_orders.clear()
    clear_simulated_broker_orders()


def make_4dp_spec():
    return InstrumentSpec(
        symbol="EURUSD",
        pip_size=Decimal("0.0001"),
        tick_size=Decimal("0.0001"),
        price_digits=4,
    )


def snapshot_account(account: Account) -> dict:
    return {
        "balance": account.balance,
        "next_position_id": account.next_position_id,
        "quantity_mode": account.quantity_mode,
        "open_positions": list(account.open_positions),
        "closed_positions": list(account.closed_positions),
    }


def assert_account_unchanged(account: Account, snapshot: dict) -> None:
    assert account.balance == snapshot["balance"]
    assert account.next_position_id == snapshot["next_position_id"]
    assert account.quantity_mode == snapshot["quantity_mode"]
    assert account.open_positions == snapshot["open_positions"]
    assert account.closed_positions == snapshot["closed_positions"]


def base_kwargs(account=None, **overrides):
    kwargs = {
        "action": "BUY",
        "price": 1.08000,
        "account": account or create_account(10.00),
        "broker_spec": EURUSDm_EXNESS_STANDARD_SPEC,
        "quantity_mode": QuantityMode.BROKER_LOTS_MT5,
        "volume_lots": None,
        "daily_loss": 0.0,
        "starting_balance": 10.00,
        "instrument": EURUSD_SPEC,
        "grid_spacing_pips": 10,
    }
    kwargs.update(overrides)
    return kwargs


def test_auto_sizing_request_with_no_executable_volume_rejected():
    account = create_account(10.00)
    snap = snapshot_account(account)

    order = place_simulated_broker_order(**base_kwargs(account=account, volume_lots=None))

    assert order["quantity_mode"] == "BROKER_LOTS_MT5"
    assert order["volume_lots"] is None
    assert order["action"] == "BUY"
    assert order["price"] == pytest.approx(1.08000)
    assert order["stop_loss"] == pytest.approx(1.07900)
    assert order["status"] == "REJECTED"
    assert order["position_id"] is None
    assert order["rejection_reason"] == "no_executable_volume"
    assert isinstance(order["order_id"], int)
    assert isinstance(order["timestamp"], str)
    assert "quantity" not in order
    assert len(simulated_broker_orders) == 1
    assert simulated_orders == []
    assert_account_unchanged(account, snap)


@pytest.mark.parametrize(
    "action,expected_stop",
    [("BUY", 1.07900), ("SELL", 1.08100), ("buy", 1.07900), ("sell", 1.08100)],
)
def test_buy_and_sell_explicit_volume_executes_successfully(action, expected_stop):
    account = create_account(1000.00)
    snap = snapshot_account(account)
    order = place_simulated_broker_order(
        **base_kwargs(
            account=account,
            action=action,
            starting_balance=1000.00,
            volume_lots=Decimal("0.01"),
        )
    )
    assert order["action"] == action.upper()
    assert order["stop_loss"] == pytest.approx(expected_stop)
    assert order["status"] == "SIMULATED"
    assert order["position_id"] == 1
    assert order["volume_lots"] == Decimal("0.01")
    assert isinstance(order["volume_lots"], Decimal)
    assert "quantity" not in order
    assert len(account.open_positions) == 1
    pos = account.open_positions[0]
    assert pos.position_id == order["position_id"]
    assert pos.quantity_mode is QuantityMode.BROKER_LOTS_MT5
    assert pos.volume_lots == order["volume_lots"]
    assert account.quantity_mode is QuantityMode.BROKER_LOTS_MT5
    assert account.next_position_id == snap["next_position_id"] + 1
    assert account.balance == snap["balance"]
    assert account.closed_positions == snap["closed_positions"]


@pytest.mark.parametrize("bad_action", ["HOLD", "", None, 1])
def test_invalid_action_rejected(bad_action):
    account = create_account(10.00)
    snap = snapshot_account(account)
    order = place_simulated_broker_order(**base_kwargs(account=account, action=bad_action))
    assert order["status"] == "REJECTED"
    assert order["rejection_reason"] == "invalid_action"
    assert order["position_id"] is None
    assert "quantity" not in order
    assert_account_unchanged(account, snap)


def test_invalid_account_type_rejected():
    order = place_simulated_broker_order(**base_kwargs(account=object()))
    assert order["status"] == "REJECTED"
    assert order["rejection_reason"] == "invalid_account_type"
    assert order["position_id"] is None


def test_invalid_broker_spec_rejected():
    account = create_account(10.00)
    snap = snapshot_account(account)
    order = place_simulated_broker_order(**base_kwargs(account=account, broker_spec=object()))
    assert order["rejection_reason"] == "invalid_broker_spec"
    assert order["status"] == "REJECTED"
    assert_account_unchanged(account, snap)


@pytest.mark.parametrize("bad_mode", [QuantityMode.LEGACY_BASE_UNITS, "BROKER_LOTS_MT5", None])
def test_invalid_quantity_mode_rejected(bad_mode):
    account = create_account(10.00)
    snap = snapshot_account(account)
    order = place_simulated_broker_order(**base_kwargs(account=account, quantity_mode=bad_mode))
    assert order["rejection_reason"] == "invalid_quantity_mode"
    assert order["status"] == "REJECTED"
    assert_account_unchanged(account, snap)


@pytest.mark.parametrize("bad_price", [0, -1.0, float("nan"), float("inf"), float("-inf"), True, "1.0"])
def test_invalid_entry_price_rejected(bad_price):
    account = create_account(10.00)
    snap = snapshot_account(account)
    order = place_simulated_broker_order(**base_kwargs(account=account, price=bad_price))
    assert order["rejection_reason"] == "invalid_price"
    assert order["status"] == "REJECTED"
    assert order["position_id"] is None
    assert_account_unchanged(account, snap)


@pytest.mark.parametrize(
    "instrument,off_tick_price",
    [(EURUSD_SPEC, 1.080005), (make_4dp_spec(), 1.08005)],
)
def test_off_tick_price_rejected(instrument, off_tick_price):
    account = create_account(10.00)
    snap = snapshot_account(account)
    order = place_simulated_broker_order(
        **base_kwargs(account=account, price=off_tick_price, instrument=instrument)
    )
    assert order["rejection_reason"] == "off_tick_price"
    assert order["status"] == "REJECTED"
    assert order["position_id"] is None
    assert order["price"] == off_tick_price
    assert_account_unchanged(account, snap)


@pytest.mark.parametrize("bad_daily_loss", [-0.01, float("nan"), float("inf"), float("-inf"), True, "0.1", Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity"), Decimal("-0.01")])
def test_invalid_daily_loss_rejected(bad_daily_loss):
    account = create_account(10.00)
    snap = snapshot_account(account)
    order = place_simulated_broker_order(**base_kwargs(account=account, daily_loss=bad_daily_loss))
    assert order["rejection_reason"] == "invalid_daily_loss"
    assert order["status"] == "REJECTED"
    assert_account_unchanged(account, snap)


def test_decimal_daily_loss_accepted_and_passed_without_float_conversion(monkeypatch):
    import execution.order_manager as om

    captured = {}
    real_sizer = om.calculate_position_size_lots

    def spy(**kwargs):
        captured["daily_loss"] = kwargs.get("daily_loss")
        return real_sizer(**kwargs)

    monkeypatch.setattr(om, "calculate_position_size_lots", spy)
    account = create_account(10000.00)
    daily_loss = Decimal("0.10")
    order = place_simulated_broker_order(
        **base_kwargs(account=account, daily_loss=daily_loss, volume_lots=None, starting_balance=10000.00)
    )

    assert order["status"] == "SIMULATED", order
    assert captured["daily_loss"] == daily_loss
    assert isinstance(captured["daily_loss"], Decimal)


def test_decimal_daily_loss_precision_preserved_in_risk_boundary():
    from portfolio.account_manager import Position

    account = create_account(1000.00)
    account.open_positions.append(
        Position(
            position_id=1, action="BUY", entry_price=1.07000, quantity=0.01,
            stop_loss_price=1.06900, quantity_mode=QuantityMode.BROKER_LOTS_MT5,
            volume_lots=Decimal("0.01"),
        )
    )
    account.quantity_mode = QuantityMode.BROKER_LOTS_MT5
    account.next_position_id = 2
    snap = snapshot_account(account)
    # daily limit 10, open 1, proposed 0.02 lots => 2; boundary at daily_loss 7.
    # This Decimal is > 7 but float() rounds to 7.0 on CPython, so a float boundary would accept.
    precise_loss = Decimal("7.0000000000000001")
    assert precise_loss > Decimal("7")
    assert float(precise_loss) == 7.0
    order = place_simulated_broker_order(
        **base_kwargs(
            account=account,
            price=1.08000,
            starting_balance=1000.00,
            daily_loss=precise_loss,
            volume_lots=Decimal("0.02"),
        )
    )
    assert order["status"] == "REJECTED"
    assert order["rejection_reason"] == "daily_loss_exceeded"
    assert_account_unchanged(account, snap)

    # Control: exact Decimal boundary is accepted.
    control = place_simulated_broker_order(
        **base_kwargs(
            account=account,
            price=1.08000,
            starting_balance=1000.00,
            daily_loss=Decimal("7.0"),
            volume_lots=Decimal("0.02"),
        )
    )
    assert control["status"] == "SIMULATED"


@pytest.mark.parametrize("bad_balance", [0, -10.0, float("nan"), float("inf"), float("-inf"), True, "10"])
def test_invalid_starting_balance_rejected(bad_balance):
    account = create_account(10.00)
    snap = snapshot_account(account)
    order = place_simulated_broker_order(**base_kwargs(account=account, starting_balance=bad_balance))
    assert order["rejection_reason"] == "invalid_starting_balance"
    assert order["status"] == "REJECTED"
    assert_account_unchanged(account, snap)


@pytest.mark.parametrize("bad_spacing", [0, -10, float("nan"), float("inf"), float("-inf"), True, "10"])
def test_invalid_grid_spacing_rejected(bad_spacing):
    account = create_account(10.00)
    snap = snapshot_account(account)
    order = place_simulated_broker_order(**base_kwargs(account=account, grid_spacing_pips=bad_spacing))
    assert order["rejection_reason"] == "invalid_grid_spacing"
    assert order["status"] == "REJECTED"
    assert_account_unchanged(account, snap)


def test_invalid_account_mode_legacy_rejected():
    account = create_account(10.00)
    open_position(account, "BUY", 1.07000, 10, 1.06900)
    assert account.quantity_mode is QuantityMode.LEGACY_BASE_UNITS
    snap = snapshot_account(account)
    order = place_simulated_broker_order(**base_kwargs(account=account))
    assert order["rejection_reason"] == "legacy_account_mode"
    assert order["status"] == "REJECTED"
    assert order["position_id"] is None
    assert_account_unchanged(account, snap)


def test_rejected_broker_order_does_not_alter_sticky_legacy_mode():
    account = create_account(10.00)
    open_position(account, "BUY", 1.07000, 10, 1.06900)
    snap = snapshot_account(account)

    order = place_simulated_broker_order(**base_kwargs(account=account, volume_lots=Decimal("0.015")))

    assert order["status"] == "REJECTED"
    assert order["rejection_reason"] == "invalid_volume_lots"
    assert account.quantity_mode is QuantityMode.LEGACY_BASE_UNITS
    assert_account_unchanged(account, snap)


def test_mixed_mode_account_rejected_without_mutation():
    account = Account(
        balance=10.0,
        open_positions=[],
        closed_positions=[],
        next_position_id=1,
        quantity_mode=None,
    )
    # construct mixed valid-looking positions by bypassing normal append patterns? easier: use raw positions
    from portfolio.account_manager import Position
    account.open_positions = [
        Position(position_id=1, action="BUY", entry_price=1.07, quantity=10.0, stop_loss_price=1.06,
                 quantity_mode=QuantityMode.LEGACY_BASE_UNITS, volume_lots=None),
        Position(position_id=2, action="BUY", entry_price=1.08, quantity=0.01, stop_loss_price=1.07,
                 quantity_mode=QuantityMode.BROKER_LOTS_MT5, volume_lots=Decimal("0.01")),
    ]
    snap = snapshot_account(account)
    order = place_simulated_broker_order(**base_kwargs(account=account))
    assert order["rejection_reason"] == "invalid_account_mode"
    assert order["status"] == "REJECTED"
    assert account.quantity_mode is None
    assert len(account.open_positions) == 2
    assert account.next_position_id == 1


def test_corrupted_account_rejected_without_mutation():
    from portfolio.account_manager import Position
    account = create_account(10.0)
    pos = Position(position_id=1, action="BUY", entry_price=1.07, quantity=0.01, stop_loss_price=1.06,
                   quantity_mode=QuantityMode.BROKER_LOTS_MT5, volume_lots=Decimal("0.01"))
    account.open_positions.append(pos)
    account.quantity_mode = QuantityMode.BROKER_LOTS_MT5
    object.__setattr__(pos, "volume_lots", Decimal("-1"))
    snap = snapshot_account(account)
    order = place_simulated_broker_order(**base_kwargs(account=account))
    assert order["rejection_reason"] == "invalid_risk_state"
    assert order["status"] == "REJECTED"
    assert account.quantity_mode == QuantityMode.BROKER_LOTS_MT5
    assert len(account.open_positions) == 1
    assert account.open_positions[0].volume_lots == Decimal("-1")


def test_occupied_price_level_rejected():
    from portfolio.account_manager import Position
    account = create_account(10.0)
    pos = Position(position_id=1, action="BUY", entry_price=1.08000, quantity=0.01, stop_loss_price=1.07900,
                   quantity_mode=QuantityMode.BROKER_LOTS_MT5, volume_lots=Decimal("0.01"))
    account.open_positions.append(pos)
    account.quantity_mode = QuantityMode.BROKER_LOTS_MT5
    account.next_position_id = 2
    snap = snapshot_account(account)
    order = place_simulated_broker_order(**base_kwargs(account=account, price=1.08000))
    assert order["rejection_reason"] == "occupied_level"
    assert order["status"] == "REJECTED"
    assert order["position_id"] is None
    assert_account_unchanged(account, snap)


def test_unoccupied_price_level_passes_occupancy_check_and_executes():
    from portfolio.account_manager import Position
    account = create_account(1000.0)
    pos = Position(position_id=1, action="BUY", entry_price=1.08000, quantity=0.01, stop_loss_price=1.07900,
                   quantity_mode=QuantityMode.BROKER_LOTS_MT5, volume_lots=Decimal("0.01"))
    account.open_positions.append(pos)
    account.quantity_mode = QuantityMode.BROKER_LOTS_MT5
    account.next_position_id = 2
    snap = snapshot_account(account)
    order = place_simulated_broker_order(
        **base_kwargs(account=account, price=1.08100, starting_balance=1000.0, volume_lots=Decimal("0.01"))
    )
    assert order["status"] == "SIMULATED"
    assert order["rejection_reason"] is None if "rejection_reason" in order else True
    assert order["position_id"] == 2
    assert len(account.open_positions) == 2
    assert account.next_position_id == 3
    assert account.quantity_mode is QuantityMode.BROKER_LOTS_MT5


def test_no_account_mutation_on_rejection():
    account = create_account(10.00)
    snap = snapshot_account(account)
    order = place_simulated_broker_order(**base_kwargs(account=account, price=1.080005))
    assert order["status"] == "REJECTED"
    assert_account_unchanged(account, snap)


def test_separate_broker_and_legacy_order_collections():
    account = create_account(10.00)
    legacy = place_simulated_order(
        action="BUY", price=1.08000, quantity=1, daily_loss=0.0, account=account,
    )
    broker = place_simulated_broker_order(**base_kwargs(account=create_account(10.00)))

    assert len(simulated_orders) == 1
    assert len(simulated_broker_orders) == 1
    assert simulated_orders[0] is legacy
    assert simulated_broker_orders[0] is broker
    assert "quantity" in legacy
    assert "quantity" not in broker
    assert broker["quantity_mode"] == "BROKER_LOTS_MT5"


def test_clear_simulated_broker_orders_only_clears_broker_collection():
    account = create_account(10.00)
    place_simulated_order(action="BUY", price=1.08000, quantity=1, daily_loss=0.0, account=account)
    place_simulated_broker_order(**base_kwargs(account=create_account(10.00)))
    assert len(simulated_orders) == 1
    assert len(simulated_broker_orders) == 1
    clear_simulated_broker_orders()
    assert len(simulated_orders) == 1
    assert len(simulated_broker_orders) == 0


def test_explicit_volume_validated_and_recorded_without_rounding():
    account = create_account(1000.00)
    snap = snapshot_account(account)
    volume = Decimal("0.01")
    order = place_simulated_broker_order(
        **base_kwargs(account=account, starting_balance=1000.00, volume_lots=volume)
    )
    assert order["status"] == "SIMULATED"
    assert order["volume_lots"] == volume
    assert isinstance(order["volume_lots"], Decimal)
    assert len(account.open_positions) == 1
    pos = account.open_positions[0]
    assert pos.volume_lots == volume
    assert order["volume_lots"] == pos.volume_lots
    assert account.next_position_id == snap["next_position_id"] + 1


@pytest.mark.parametrize(
    "bad_volume",
    [True, False, "0.01", object(), Decimal("NaN"), Decimal("Infinity"), float("nan"), 0, -0.01, Decimal("0.00")],
)
def test_invalid_explicit_volume_rejected(bad_volume):
    account = create_account(10.00)
    snap = snapshot_account(account)
    order = place_simulated_broker_order(**base_kwargs(account=account, volume_lots=bad_volume))
    assert order["rejection_reason"] == "invalid_volume_lots"
    assert order["status"] == "REJECTED"
    assert order["position_id"] is None
    assert_account_unchanged(account, snap)


@pytest.mark.parametrize("bad_volume", [Decimal("0.009"), Decimal("200.01"), Decimal("0.015")])
def test_explicit_volume_boundary_and_step_rejected(bad_volume):
    account = create_account(10.00)
    snap = snapshot_account(account)
    order = place_simulated_broker_order(**base_kwargs(account=account, volume_lots=bad_volume))
    assert order["rejection_reason"] == "invalid_volume_lots"
    assert order["status"] == "REJECTED"
    assert_account_unchanged(account, snap)


def test_legacy_order_manager_regression_still_works():
    account = create_account(10.00)
    order = place_simulated_order(
        action="BUY",
        price=1.07900,
        quantity=50,
        daily_loss=0.02,
        account=account,
    )
    assert order["status"] == "SIMULATED"
    assert order["quantity"] == pytest.approx(50.0)
    assert "volume_lots" not in order
    assert "quantity_mode" not in order
    assert len(account.open_positions) == 1


def test_auto_sizing_no_executable_volume_restores_unset_broker_account_mode():
    from portfolio.account_manager import Position

    account = create_account(10.00)
    pos = Position(
        position_id=1,
        action="BUY",
        entry_price=1.07000,
        quantity=0.01,
        stop_loss_price=1.06900,
        quantity_mode=QuantityMode.BROKER_LOTS_MT5,
        volume_lots=Decimal("0.01"),
    )
    account.open_positions.append(pos)
    account.next_position_id = 2
    account.quantity_mode = None
    snap = snapshot_account(account)

    order = place_simulated_broker_order(**base_kwargs(account=account, price=1.08000))

    assert order["status"] == "REJECTED"
    assert order["rejection_reason"] == "no_executable_volume"
    assert order["position_id"] is None
    assert "quantity" not in order
    assert_account_unchanged(account, snap)
    assert account.quantity_mode is None


def test_explicit_volume_per_trade_risk_rejected():
    account = create_account(10.00)
    snap = snapshot_account(account)
    # 0.10 lots * 0.0010 * 100000 = 10 USD > 0.05 USD per-trade limit on $10 balance
    order = place_simulated_broker_order(
        **base_kwargs(account=account, volume_lots=Decimal("0.10"))
    )
    assert order["status"] == "REJECTED"
    assert order["rejection_reason"] == "per_trade_risk_exceeded"
    assert order["position_id"] is None
    assert order["volume_lots"] == Decimal("0.10")
    assert_account_unchanged(account, snap)


def test_explicit_volume_total_open_risk_rejected():
    from portfolio.account_manager import Position

    account = create_account(10.00)
    existing = Position(
        position_id=1, action="BUY", entry_price=1.07000, quantity=0.01,
        stop_loss_price=1.06900, quantity_mode=QuantityMode.BROKER_LOTS_MT5,
        volume_lots=Decimal("0.01"),
    )
    # Existing risk = 1 USD; per-trade limit 5 USD allows 0.04 lots (4 USD) but
    # total open limit is 10 USD so 1 + 4 = 5 is ok; use 0.10 lots on $100 acct? easier exact setup below.
    account = create_account(100.00)
    account.open_positions.append(
        Position(
            position_id=1, action="BUY", entry_price=1.07000, quantity=0.08,
            stop_loss_price=1.06900, quantity_mode=QuantityMode.BROKER_LOTS_MT5,
            volume_lots=Decimal("0.08"),
        )
    )
    account.quantity_mode = QuantityMode.BROKER_LOTS_MT5
    account.next_position_id = 2
    # existing risk = 0.08 * 0.001 * 100000 = 8 USD; total limit = 10 USD; remaining = 2 USD
    # proposed 0.03 lots => 3 USD, per-trade limit on 100 is 0.5 USD? No, 0.5% of 100 = 0.5 USD.
    # Need a case where per-trade passes but total fails.
    account = create_account(1000.00)
    account.open_positions.append(
        Position(
            position_id=1, action="BUY", entry_price=1.07000, quantity=0.08,
            stop_loss_price=1.06900, quantity_mode=QuantityMode.BROKER_LOTS_MT5,
            volume_lots=Decimal("0.08"),
        )
    )
    account.quantity_mode = QuantityMode.BROKER_LOTS_MT5
    account.next_position_id = 2
    snap = snapshot_account(account)
    # per-trade limit = 5 USD, total limit = 10 USD, existing = 8 USD, proposed 0.03 lots = 3 USD
    order = place_simulated_broker_order(
        **base_kwargs(
            account=account,
            price=1.08000,
            starting_balance=1000.00,
            volume_lots=Decimal("0.03"),
        )
    )
    assert order["rejection_reason"] == "total_open_risk_exceeded"
    assert order["status"] == "REJECTED"
    assert_account_unchanged(account, snap)


def test_explicit_volume_daily_loss_rejected():
    from portfolio.account_manager import Position

    account = create_account(1000.00)
    account.open_positions.append(
        Position(
            position_id=1, action="BUY", entry_price=1.07000, quantity=0.01,
            stop_loss_price=1.06900, quantity_mode=QuantityMode.BROKER_LOTS_MT5,
            volume_lots=Decimal("0.01"),
        )
    )
    account.quantity_mode = QuantityMode.BROKER_LOTS_MT5
    account.next_position_id = 2
    snap = snapshot_account(account)
    # daily limit = 10 USD (1% of 1000), daily_loss=8, open risk=1, proposed 0.02 lots=2 => 11 > 10
    order = place_simulated_broker_order(
        **base_kwargs(
            account=account,
            price=1.08000,
            starting_balance=1000.00,
            daily_loss=8.0,
            volume_lots=Decimal("0.02"),
        )
    )
    assert order["rejection_reason"] == "daily_loss_exceeded"
    assert order["status"] == "REJECTED"
    assert_account_unchanged(account, snap)


def test_daily_loss_does_not_double_count_open_risk():
    from portfolio.account_manager import Position

    account = create_account(1000.00)
    account.open_positions.append(
        Position(
            position_id=1, action="BUY", entry_price=1.07000, quantity=0.01,
            stop_loss_price=1.06900, quantity_mode=QuantityMode.BROKER_LOTS_MT5,
            volume_lots=Decimal("0.01"),
        )
    )
    account.quantity_mode = QuantityMode.BROKER_LOTS_MT5
    account.next_position_id = 2
    snap = snapshot_account(account)
    # daily limit=10, daily_loss=7, open=1, proposed 0.02 lots=2 => total 10 <= 10 accepted
    order = place_simulated_broker_order(
        **base_kwargs(
            account=account,
            price=1.08000,
            starting_balance=1000.00,
            daily_loss=7.0,
            volume_lots=Decimal("0.02"),
        )
    )
    assert order["status"] == "SIMULATED"
    assert order["volume_lots"] == Decimal("0.02")
    assert len(account.open_positions) == 2
    assert account.next_position_id == 3


def test_exact_risk_limit_boundary_accepted_just_over_rejected():
    account = create_account(1000.00)
    snap = snapshot_account(account)
    # per-trade limit 5 USD; 0.05 lots * 0.001 * 100000 = 5 USD exact
    ok = place_simulated_broker_order(
        **base_kwargs(account=account, price=1.08000, starting_balance=1000.00, volume_lots=Decimal("0.05"))
    )
    assert ok["status"] == "SIMULATED"
    assert len(account.open_positions) == 1
    assert account.next_position_id == 2

    # 0.06 lots = 6 USD > 5 USD at different unoccupied level
    bad = place_simulated_broker_order(
        **base_kwargs(account=account, price=1.08100, starting_balance=1000.00, volume_lots=Decimal("0.06"))
    )
    assert bad["rejection_reason"] == "per_trade_risk_exceeded"
    assert len(account.open_positions) == 1
    assert account.next_position_id == 2


def test_malformed_existing_broker_position_causes_invalid_risk_state():
    from portfolio.account_manager import Position

    account = create_account(1000.00)
    pos = Position(
        position_id=1, action="BUY", entry_price=1.07000, quantity=0.01,
        stop_loss_price=1.06900, quantity_mode=QuantityMode.BROKER_LOTS_MT5,
        volume_lots=Decimal("0.01"),
    )
    account.open_positions.append(pos)
    account.quantity_mode = QuantityMode.BROKER_LOTS_MT5
    account.next_position_id = 2
    object.__setattr__(pos, "volume_lots", Decimal("-1"))
    snap = snapshot_account(account)

    order = place_simulated_broker_order(
        **base_kwargs(account=account, starting_balance=1000.00, volume_lots=Decimal("0.01"))
    )
    assert order["status"] == "REJECTED"
    assert order["rejection_reason"] == "invalid_risk_state"
    assert account.next_position_id == 2
    assert len(account.open_positions) == 1
    assert account.quantity_mode == QuantityMode.BROKER_LOTS_MT5


def test_exact_total_open_risk_boundary_accepted_just_over_rejected():
    from portfolio.account_manager import Position

    account = create_account(1000.00)
    account.open_positions.append(
        Position(
            position_id=1, action="BUY", entry_price=1.07000, quantity=0.08,
            stop_loss_price=1.06900, quantity_mode=QuantityMode.BROKER_LOTS_MT5,
            volume_lots=Decimal("0.08"),
        )
    )
    account.quantity_mode = QuantityMode.BROKER_LOTS_MT5
    account.next_position_id = 2
    snap = snapshot_account(account)
    # existing 8 USD, total limit 10 USD, proposed 0.02 lots = 2 USD => exact boundary
    ok = place_simulated_broker_order(
        **base_kwargs(account=account, price=1.08000, starting_balance=1000.00, volume_lots=Decimal("0.02"))
    )
    assert ok["status"] == "SIMULATED"
    assert len(account.open_positions) == 2
    assert account.next_position_id == 3

    # proposed 0.03 lots = 3 USD => 11 USD > 10 USD at different unoccupied level
    bad = place_simulated_broker_order(
        **base_kwargs(account=account, price=1.08100, starting_balance=1000.00, volume_lots=Decimal("0.03"))
    )
    assert bad["status"] == "REJECTED"
    assert bad["rejection_reason"] == "total_open_risk_exceeded"
    assert len(account.open_positions) == 2
    assert account.next_position_id == 3


def test_exact_daily_loss_boundary_accepted_just_over_rejected():
    from portfolio.account_manager import Position

    account = create_account(1000.00)
    account.open_positions.append(
        Position(
            position_id=1, action="BUY", entry_price=1.07000, quantity=0.01,
            stop_loss_price=1.06900, quantity_mode=QuantityMode.BROKER_LOTS_MT5,
            volume_lots=Decimal("0.01"),
        )
    )
    account.quantity_mode = QuantityMode.BROKER_LOTS_MT5
    account.next_position_id = 2
    snap = snapshot_account(account)
    # daily limit 10 USD, daily_loss 7, open 1, proposed 0.02 = 2 => exact boundary
    ok = place_simulated_broker_order(
        **base_kwargs(
            account=account, price=1.08000, starting_balance=1000.00,
            daily_loss=7.0, volume_lots=Decimal("0.02"),
        )
    )
    assert ok["status"] == "SIMULATED"
    assert len(account.open_positions) == 2
    assert account.next_position_id == 3

    # daily_loss 7.01 makes projected daily 10.01 > 10 at different unoccupied level
    bad = place_simulated_broker_order(
        **base_kwargs(
            account=account, price=1.08100, starting_balance=1000.00,
            daily_loss=7.01, volume_lots=Decimal("0.02"),
        )
    )
    assert bad["status"] == "REJECTED"
    assert bad["rejection_reason"] == "daily_loss_exceeded"
    assert len(account.open_positions) == 2
    assert account.next_position_id == 3


def test_multiple_existing_broker_positions_included_in_end_to_end_risk_approval():
    from portfolio.account_manager import Position

    account = create_account(1000.00)
    account.open_positions.extend([
        Position(
            position_id=1, action="BUY", entry_price=1.07000, quantity=0.03,
            stop_loss_price=1.06900, quantity_mode=QuantityMode.BROKER_LOTS_MT5,
            volume_lots=Decimal("0.03"),
        ),
        Position(
            position_id=2, action="SELL", entry_price=1.07500, quantity=0.04,
            stop_loss_price=1.07600, quantity_mode=QuantityMode.BROKER_LOTS_MT5,
            volume_lots=Decimal("0.04"),
        ),
    ])
    account.quantity_mode = QuantityMode.BROKER_LOTS_MT5
    account.next_position_id = 3
    snap = snapshot_account(account)
    # open risk = (0.03+0.04)*0.001*100000 = 7 USD; total limit 10; proposed 0.04 lots = 4 USD => 11 > 10
    order = place_simulated_broker_order(
        **base_kwargs(account=account, price=1.08000, starting_balance=1000.00, volume_lots=Decimal("0.04"))
    )
    assert order["status"] == "REJECTED"
    assert order["rejection_reason"] == "total_open_risk_exceeded"
    assert_account_unchanged(account, snap)


def test_risk_approved_explicit_volume_calls_open_broker_position(monkeypatch):
    import execution.order_manager as om
    import portfolio.account_manager as pam

    calls = {"open_broker_position": 0}
    real_open = pam.open_broker_position

    def wrapped_open_broker_position(*args, **kwargs):
        calls["open_broker_position"] += 1
        return real_open(*args, **kwargs)

    monkeypatch.setattr(om, "open_broker_position", wrapped_open_broker_position)

    account = create_account(1000.00)
    order = place_simulated_broker_order(
        **base_kwargs(account=account, starting_balance=1000.00, volume_lots=Decimal("0.01"))
    )

    assert order["status"] == "SIMULATED"
    assert calls["open_broker_position"] == 1
    assert len(account.open_positions) == 1


def test_failed_position_opening_creates_rejection_and_preserves_account(monkeypatch):
    import execution.order_manager as om

    def boom(*args, **kwargs):
        raise ValueError("boom")

    monkeypatch.setattr(om, "open_broker_position", boom)
    account = create_account(1000.00)
    snap = snapshot_account(account)

    order = place_simulated_broker_order(
        **base_kwargs(account=account, starting_balance=1000.00, volume_lots=Decimal("0.01"))
    )

    assert order["status"] == "REJECTED"
    assert order["rejection_reason"] == "position_open_failed"
    assert order["position_id"] is None
    assert order["volume_lots"] == Decimal("0.01")
    assert_account_unchanged(account, snap)
    assert len(simulated_broker_orders) == 1


def test_unexpected_position_opening_error_rolls_back_and_propagates(monkeypatch):
    import execution.order_manager as om

    def boom(*args, **kwargs):
        raise RuntimeError("unexpected boom")

    monkeypatch.setattr(om, "open_broker_position", boom)
    account = create_account(1000.00)
    snap = snapshot_account(account)

    with pytest.raises(RuntimeError, match="unexpected boom"):
        place_simulated_broker_order(
            **base_kwargs(account=account, starting_balance=1000.00, volume_lots=Decimal("0.01"))
        )

    assert_account_unchanged(account, snap)
    assert len(simulated_broker_orders) == 0


def test_order_record_insertion_failure_rolls_back_opened_position(monkeypatch):
    import execution.order_manager as om

    real_record = om._record_broker_order

    def flaky_record(**kwargs):
        if kwargs.get("status") == "SIMULATED":
            raise RuntimeError("record fail")
        return real_record(**kwargs)

    monkeypatch.setattr(om, "_record_broker_order", flaky_record)
    account = create_account(1000.00)
    snap = snapshot_account(account)

    with pytest.raises(RuntimeError, match="record fail"):
        place_simulated_broker_order(
            **base_kwargs(account=account, starting_balance=1000.00, volume_lots=Decimal("0.01"))
        )

    assert_account_unchanged(account, snap)
    # No successful SIMULATED record and no orphaned position; unexpected error propagates.
    assert len(simulated_broker_orders) == 0


def test_order_record_insertion_failure_rolls_back_with_existing_positions(monkeypatch):
    import execution.order_manager as om
    from portfolio.account_manager import Position

    account = create_account(1000.00)
    existing_open = Position(
        position_id=1, action="BUY", entry_price=1.07000, quantity=0.01,
        stop_loss_price=1.06900, quantity_mode=QuantityMode.BROKER_LOTS_MT5,
        volume_lots=Decimal("0.01"),
    )
    account.open_positions.append(existing_open)
    account.closed_positions.append({"position_id": 99, "pnl": 0.0})
    account.quantity_mode = QuantityMode.BROKER_LOTS_MT5
    account.next_position_id = 2
    snap = snapshot_account(account)

    real_record = om._record_broker_order

    def flaky_record(**kwargs):
        if kwargs.get("status") == "SIMULATED":
            raise RuntimeError("record fail")
        return real_record(**kwargs)

    monkeypatch.setattr(om, "_record_broker_order", flaky_record)

    with pytest.raises(RuntimeError, match="record fail"):
        place_simulated_broker_order(
            **base_kwargs(account=account, price=1.08000, starting_balance=1000.00, volume_lots=Decimal("0.01"))
        )

    assert_account_unchanged(account, snap)
    assert account.quantity_mode is QuantityMode.BROKER_LOTS_MT5
    assert account.next_position_id == 2
    assert len(account.open_positions) == 1
    assert len(account.closed_positions) == 1
    assert len(simulated_broker_orders) == 0


def test_no_open_broker_position_call_for_rejection_paths(monkeypatch):
    import execution.order_manager as om
    from portfolio.account_manager import Position

    calls = {"count": 0}

    def wrapped(*args, **kwargs):
        calls["count"] += 1
        raise AssertionError("open_broker_position should not be called on rejection path")

    monkeypatch.setattr(om, "open_broker_position", wrapped)

    # invalid explicit volume
    account = create_account(1000.00)
    snap = snapshot_account(account)
    order = place_simulated_broker_order(**base_kwargs(account=account, starting_balance=1000.00, volume_lots=Decimal("0.015")))
    assert order["rejection_reason"] == "invalid_volume_lots"
    assert_account_unchanged(account, snap)

    # off-tick execution price
    account = create_account(1000.00)
    snap = snapshot_account(account)
    order = place_simulated_broker_order(**base_kwargs(account=account, price=1.080005, starting_balance=1000.00, volume_lots=Decimal("0.01")))
    assert order["rejection_reason"] == "off_tick_price"
    assert_account_unchanged(account, snap)

    # occupied grid level
    account = create_account(1000.00)
    account.open_positions.append(
        Position(position_id=1, action="BUY", entry_price=1.08000, quantity=0.01,
                 stop_loss_price=1.07900, quantity_mode=QuantityMode.BROKER_LOTS_MT5,
                 volume_lots=Decimal("0.01"))
    )
    account.quantity_mode = QuantityMode.BROKER_LOTS_MT5
    account.next_position_id = 2
    snap = snapshot_account(account)
    order = place_simulated_broker_order(**base_kwargs(account=account, price=1.08000, starting_balance=1000.00, volume_lots=Decimal("0.01")))
    assert order["rejection_reason"] == "occupied_level"
    assert_account_unchanged(account, snap)

    # invalid account mode (legacy)
    account = create_account(1000.00)
    open_position(account, "BUY", 1.07000, 10, 1.06900)
    snap = snapshot_account(account)
    order = place_simulated_broker_order(**base_kwargs(account=account, starting_balance=1000.00, volume_lots=Decimal("0.01")))
    assert order["rejection_reason"] == "legacy_account_mode"
    assert_account_unchanged(account, snap)

    # malformed broker risk state
    account = create_account(1000.00)
    pos = Position(position_id=1, action="BUY", entry_price=1.07000, quantity=0.01,
                   stop_loss_price=1.06900, quantity_mode=QuantityMode.BROKER_LOTS_MT5,
                   volume_lots=Decimal("0.01"))
    account.open_positions.append(pos)
    account.quantity_mode = QuantityMode.BROKER_LOTS_MT5
    account.next_position_id = 2
    object.__setattr__(pos, "volume_lots", Decimal("-1"))
    snap = snapshot_account(account)
    order = place_simulated_broker_order(**base_kwargs(account=account, price=1.08100, starting_balance=1000.00, volume_lots=Decimal("0.01")))
    assert order["rejection_reason"] == "invalid_risk_state"
    assert len(account.open_positions) == 1
    assert account.next_position_id == 2
    assert account.quantity_mode == QuantityMode.BROKER_LOTS_MT5

    # per-trade risk rejection
    account = create_account(1000.00)
    snap = snapshot_account(account)
    order = place_simulated_broker_order(**base_kwargs(account=account, starting_balance=1000.00, volume_lots=Decimal("0.06")))
    assert order["rejection_reason"] == "per_trade_risk_exceeded"
    assert_account_unchanged(account, snap)

    # total-open-risk rejection
    account = create_account(1000.00)
    account.open_positions.append(
        Position(position_id=1, action="BUY", entry_price=1.07000, quantity=0.09,
                 stop_loss_price=1.06900, quantity_mode=QuantityMode.BROKER_LOTS_MT5,
                 volume_lots=Decimal("0.09"))
    )
    account.quantity_mode = QuantityMode.BROKER_LOTS_MT5
    account.next_position_id = 2
    snap = snapshot_account(account)
    order = place_simulated_broker_order(**base_kwargs(account=account, price=1.08100, starting_balance=1000.00, volume_lots=Decimal("0.02")))
    assert order["rejection_reason"] == "total_open_risk_exceeded"
    assert_account_unchanged(account, snap)

    # daily-loss rejection
    account = create_account(1000.00)
    snap = snapshot_account(account)
    order = place_simulated_broker_order(**base_kwargs(account=account, price=1.08200, starting_balance=1000.00, daily_loss=9.5, volume_lots=Decimal("0.01")))
    assert order["rejection_reason"] == "daily_loss_exceeded"
    assert_account_unchanged(account, snap)

    # automatic sizing: no executable volume
    account = create_account(10.00)
    snap = snapshot_account(account)
    order = place_simulated_broker_order(**base_kwargs(account=account, starting_balance=10.00, volume_lots=None))
    assert order["rejection_reason"] == "no_executable_volume"
    assert_account_unchanged(account, snap)

    assert calls["count"] == 0

def test_auto_sizing_successful_buy_uses_sizer_and_same_canonical_volume(monkeypatch):
    import execution.order_manager as om

    calls = {}
    real_sizer = om.calculate_position_size_lots

    def wrapped_sizer(*args, **kwargs):
        calls['args'] = args
        calls['kwargs'] = kwargs
        return Decimal('0.03')

    monkeypatch.setattr(om, 'calculate_position_size_lots', wrapped_sizer)

    account = create_account(10000.00)
    snap = snapshot_account(account)
    order = place_simulated_broker_order(
        **base_kwargs(account=account, starting_balance=10000.00, volume_lots=None)
    )

    assert order['status'] == 'SIMULATED'
    assert order['action'] == 'BUY'
    assert order['volume_lots'] == Decimal('0.03')
    assert isinstance(order['volume_lots'], Decimal)
    assert order['position_id'] == 1
    assert len(account.open_positions) == 1
    pos = account.open_positions[0]
    assert pos.volume_lots == Decimal('0.03')
    assert pos.quantity_mode is QuantityMode.BROKER_LOTS_MT5
    assert account.next_position_id == snap['next_position_id'] + 1
    assert 'quantity' not in order
    assert calls['kwargs']['entry_price'] == Decimal("1.08000")
    assert calls['kwargs']['stop_loss_price'] == Decimal("1.07900")


def test_auto_sizing_successful_sell_uses_sizer_and_same_canonical_volume(monkeypatch):
    import execution.order_manager as om

    def wrapped_sizer(*args, **kwargs):
        return Decimal('0.02')

    monkeypatch.setattr(om, 'calculate_position_size_lots', wrapped_sizer)

    account = create_account(10000.00)
    order = place_simulated_broker_order(
        **base_kwargs(account=account, action='SELL', starting_balance=10000.00, volume_lots=None)
    )

    assert order['status'] == 'SIMULATED'
    assert order['action'] == 'SELL'
    assert order['stop_loss'] == pytest.approx(1.08100)
    assert order['volume_lots'] == Decimal('0.02')
    assert len(account.open_positions) == 1
    assert account.open_positions[0].volume_lots == Decimal('0.02')


def test_auto_sizing_rejected_when_sizer_returns_zero(monkeypatch):
    import execution.order_manager as om

    monkeypatch.setattr(om, 'calculate_position_size_lots', lambda *a, **k: Decimal('0'))
    account = create_account(10000.00)
    snap = snapshot_account(account)

    order = place_simulated_broker_order(
        **base_kwargs(account=account, starting_balance=10000.00, volume_lots=None)
    )

    assert order['status'] == 'REJECTED'
    assert order['rejection_reason'] == 'no_executable_volume'
    assert order['volume_lots'] is None
    assert order['position_id'] is None
    assert_account_unchanged(account, snap)


def test_auto_sizing_rejected_when_sizer_returns_below_minimum(monkeypatch):
    import execution.order_manager as om

    monkeypatch.setattr(om, 'calculate_position_size_lots', lambda *a, **k: Decimal('0.009'))
    account = create_account(10000.00)
    snap = snapshot_account(account)

    order = place_simulated_broker_order(
        **base_kwargs(account=account, starting_balance=10000.00, volume_lots=None)
    )

    assert order['status'] == 'REJECTED'
    assert order['rejection_reason'] == 'no_executable_volume'
    assert order['position_id'] is None
    assert_account_unchanged(account, snap)


def test_auto_sizing_invalid_sizer_exception_becomes_invalid_risk_state(monkeypatch):
    import execution.order_manager as om

    def boom(*args, **kwargs):
        raise ValueError('bad sizer')

    monkeypatch.setattr(om, 'calculate_position_size_lots', boom)
    account = create_account(10000.00)
    snap = snapshot_account(account)

    order = place_simulated_broker_order(
        **base_kwargs(account=account, starting_balance=10000.00, volume_lots=None)
    )

    assert order['status'] == 'REJECTED'
    assert order['rejection_reason'] == 'invalid_risk_state'
    assert order['volume_lots'] is None
    assert order['position_id'] is None
    assert_account_unchanged(account, snap)


def test_auto_sizing_unexpected_sizer_exception_propagates_and_restores_mode(monkeypatch):
    import execution.order_manager as om

    calls = {'open': 0}
    real_open = om.open_broker_position

    def wrapped_open(*args, **kwargs):
        calls['open'] += 1
        return real_open(*args, **kwargs)

    def boom(*args, **kwargs):
        raise RuntimeError('unexpected sizer boom')

    monkeypatch.setattr(om, 'calculate_position_size_lots', boom)
    monkeypatch.setattr(om, 'open_broker_position', wrapped_open)
    account = create_account(10000.00)
    snap = snapshot_account(account)

    with pytest.raises(RuntimeError, match='unexpected sizer boom'):
        place_simulated_broker_order(
            **base_kwargs(account=account, starting_balance=10000.00, volume_lots=None)
        )

    assert_account_unchanged(account, snap)
    assert calls['open'] == 0
    assert len(simulated_broker_orders) == 0
    assert len(account.open_positions) == 0


@pytest.mark.parametrize('bad_volume', [Decimal('200.01'), Decimal('0.015'), Decimal('NaN'), Decimal('Infinity')])
def test_auto_sizing_malformed_sizer_output_rejected_safely(monkeypatch, bad_volume):
    import execution.order_manager as om

    calls = {'open': 0}
    real_open = om.open_broker_position

    def wrapped_open(*args, **kwargs):
        calls['open'] += 1
        return real_open(*args, **kwargs)

    monkeypatch.setattr(om, 'calculate_position_size_lots', lambda *a, **k: bad_volume)
    monkeypatch.setattr(om, 'open_broker_position', wrapped_open)
    account = create_account(10000.00)
    snap = snapshot_account(account)

    order = place_simulated_broker_order(
        **base_kwargs(account=account, starting_balance=10000.00, volume_lots=None)
    )

    assert order['status'] == 'REJECTED'
    assert order['rejection_reason'] == 'no_executable_volume'
    assert order['volume_lots'] is None
    assert order['position_id'] is None
    assert_account_unchanged(account, snap)
    assert calls['open'] == 0


def test_auto_sizing_valid_but_over_budget_volume_rejected_by_shared_risk_approval(monkeypatch):
    import execution.order_manager as om

    calls = {'open': 0}
    real_open = om.open_broker_position

    def wrapped_open(*args, **kwargs):
        calls['open'] += 1
        return real_open(*args, **kwargs)

    # Valid broker-compatible volume, but far above per-trade risk budget for 1000 balance.
    monkeypatch.setattr(om, 'calculate_position_size_lots', lambda *a, **k: Decimal('1.00'))
    monkeypatch.setattr(om, 'open_broker_position', wrapped_open)
    account = create_account(1000.00)
    snap = snapshot_account(account)

    order = place_simulated_broker_order(
        **base_kwargs(account=account, starting_balance=1000.00, volume_lots=None)
    )

    assert order['status'] == 'REJECTED'
    assert order['rejection_reason'] == 'per_trade_risk_exceeded'
    assert order['volume_lots'] == Decimal('1.00')
    assert order['position_id'] is None
    assert_account_unchanged(account, snap)
    assert calls['open'] == 0


def test_auto_sizing_risk_approved_volume_opens_position_and_records(monkeypatch):
    import execution.order_manager as om
    import portfolio.account_manager as pam

    calls = {'sizer': 0, 'open': 0}
    real_open = pam.open_broker_position

    def wrapped_sizer(*args, **kwargs):
        calls['sizer'] += 1
        return Decimal('0.04')

    def wrapped_open(*args, **kwargs):
        calls['open'] += 1
        assert kwargs['volume_lots'] == Decimal('0.04')
        return real_open(*args, **kwargs)

    monkeypatch.setattr(om, 'calculate_position_size_lots', wrapped_sizer)
    monkeypatch.setattr(om, 'open_broker_position', wrapped_open)

    account = create_account(10000.00)
    order = place_simulated_broker_order(
        **base_kwargs(account=account, starting_balance=10000.00, volume_lots=None)
    )

    assert order['status'] == 'SIMULATED'
    assert order['volume_lots'] == Decimal('0.04')
    assert calls == {'sizer': 1, 'open': 1}
    assert account.open_positions[0].volume_lots == Decimal('0.04')


# --- Stage 3.3.3b.3: spread-aware broker execution plumbing ---


def test_spread_aware_buy_entry_fill_stop_occupancy_and_metadata():
    account = create_account(10000.00)
    spread = SpreadModel(Decimal("0.00020"))
    order = place_simulated_broker_order(
        **base_kwargs(
            account=account,
            action="BUY",
            price=1.08000,
            starting_balance=10000.00,
            volume_lots=Decimal("0.01"),
            spread_model=spread,
        )
    )
    assert order["status"] == "SIMULATED"
    assert order["price"] == pytest.approx(1.08020)  # ASK fill
    assert order["stop_loss"] == pytest.approx(1.07900)  # BID trigger from reference BID
    pos = account.open_positions[0]
    assert pos.entry_price == pytest.approx(1.08020)
    assert pos.reference_entry_bid == Decimal("1.08000")
    assert pos.spread_at_entry == Decimal("0.00020")
    assert pos.stop_loss_price == pytest.approx(1.07900)

    # Occupancy uses BID reference, not ASK fill.
    account2 = create_account(10000.00)
    account2.open_positions.append(pos)
    account2.next_position_id = 2
    account2.quantity_mode = QuantityMode.BROKER_LOTS_MT5
    dup = place_simulated_broker_order(
        **base_kwargs(
            account=account2,
            action="BUY",
            price=1.08000,
            starting_balance=10000.00,
            volume_lots=Decimal("0.01"),
            spread_model=spread,
        )
    )
    assert dup["status"] == "REJECTED"
    assert dup["rejection_reason"] == "occupied_level"


def test_spread_aware_sell_entry_fill_and_metadata():
    account = create_account(10000.00)
    spread = SpreadModel(Decimal("0.00030"))
    order = place_simulated_broker_order(
        **base_kwargs(
            account=account,
            action="SELL",
            price=1.08000,
            starting_balance=10000.00,
            volume_lots=Decimal("0.02"),
            spread_model=spread,
        )
    )
    assert order["status"] == "SIMULATED"
    assert order["price"] == pytest.approx(1.08000)
    assert order["stop_loss"] == pytest.approx(1.08100)
    pos = account.open_positions[0]
    assert pos.entry_price == pytest.approx(1.08000)
    assert pos.reference_entry_bid == Decimal("1.08000")
    assert pos.spread_at_entry == Decimal("0.00030")


def test_spread_aware_buy_off_tick_ask_rejected_no_mutation():
    account = create_account(10000.00)
    snap = snapshot_account(account)
    spread = SpreadModel(Decimal("0.000015"))  # 1.08000 + 0.000015 = 1.080015 off 5dp tick? 0.00001 tick OK; use 0.000005
    spread = SpreadModel(Decimal("0.000005"))
    order = place_simulated_broker_order(
        **base_kwargs(
            account=account,
            action="BUY",
            price=1.08000,
            starting_balance=10000.00,
            volume_lots=Decimal("0.01"),
            spread_model=spread,
        )
    )
    assert order["status"] == "REJECTED"
    assert order["rejection_reason"] == "off_tick_execution_price"
    assert_account_unchanged(account, snap)


def test_spread_aware_sell_off_tick_effective_stop_rejected_no_mutation():
    account = create_account(10000.00)
    snap = snapshot_account(account)
    spread = SpreadModel(Decimal("0.000005"))  # stop 1.08100 + 0.000005 off-tick
    order = place_simulated_broker_order(
        **base_kwargs(
            account=account,
            action="SELL",
            price=1.08000,
            starting_balance=10000.00,
            volume_lots=Decimal("0.01"),
            spread_model=spread,
        )
    )
    assert order["status"] == "REJECTED"
    assert order["rejection_reason"] == "off_tick_execution_price"
    assert_account_unchanged(account, snap)


def test_no_spread_behavior_unchanged():
    account = create_account(10000.00)
    order = place_simulated_broker_order(
        **base_kwargs(account=account, action="BUY", price=1.08000, starting_balance=10000.00, volume_lots=Decimal("0.01"), spread_model=None)
    )
    assert order["status"] == "SIMULATED"
    pos = account.open_positions[0]
    assert pos.reference_entry_bid is None
    assert pos.spread_at_entry is None
    assert pos.entry_price == pytest.approx(1.08000)


def test_spread_aware_auto_sizing_buy_respects_per_trade_risk_limit():
    import execution.order_manager as om_mod
    from risk.monetary import calculate_spread_aware_trade_risk_money, MonetaryContext, QuantityMode
    from risk.risk_manager import calculate_max_trade_risk

    spread = SpreadModel(Decimal("0.00020"))
    captured = {}

    real_sizer = om_mod.calculate_position_size_lots
    real_spread_risk = om_mod.calculate_spread_aware_trade_risk_money

    def spy_sizer(*args, **kwargs):
        captured['sizer_kwargs'] = kwargs
        return real_sizer(*args, **kwargs)

    def spy_spread_risk(*args, **kwargs):
        captured.setdefault('risk_calls', []).append({'args': args, 'kwargs': kwargs})
        return real_spread_risk(*args, **kwargs)

    om_mod.calculate_position_size_lots = spy_sizer
    om_mod.calculate_spread_aware_trade_risk_money = spy_spread_risk

    account = create_account(10000.00)
    try:
        order = place_simulated_broker_order(
            **base_kwargs(
                account=account,
                action="BUY",
                price=1.08000,
                starting_balance=10000.00,
                volume_lots=None,
                spread_model=spread,
            )
        )
    finally:
        om_mod.calculate_position_size_lots = real_sizer
        om_mod.calculate_spread_aware_trade_risk_money = real_spread_risk

    assert order["status"] == "SIMULATED", order
    pos = account.open_positions[0]
    assert order["price"] == pytest.approx(1.08020)
    assert pos.entry_price == pytest.approx(1.08020)
    assert pos.reference_entry_bid == Decimal("1.08000")
    assert pos.spread_at_entry == Decimal("0.00020")
    assert pos.stop_loss_price == pytest.approx(1.07900)

    assert captured['sizer_kwargs']['action'] == 'BUY'
    assert captured['sizer_kwargs']['spread_model'] == spread
    assert captured['sizer_kwargs']['entry_price'] == Decimal("1.08000")
    assert captured['sizer_kwargs']['stop_loss_price'] == Decimal("1.07900")

    ctx = MonetaryContext(mode=QuantityMode.BROKER_LOTS_MT5, broker_spec=EURUSDm_EXNESS_STANDARD_SPEC)
    risk = calculate_spread_aware_trade_risk_money(
        action="BUY",
        entry_bid=Decimal("1.08000"),
        stop_bid=Decimal("1.07900"),
        quantity=pos.volume_lots,
        ctx=ctx,
        spread_model=spread,
    )
    assert risk <= Decimal(str(calculate_max_trade_risk(10000.00)))

    approval_calls = [c for c in captured['risk_calls'] if c['kwargs'].get('quantity') == pos.volume_lots]
    assert approval_calls, "Expected spread-aware proposed-risk approval call with final volume"
    approval = approval_calls[-1]['kwargs']
    assert approval['action'] == 'BUY'
    assert approval['entry_bid'] == Decimal("1.08000")
    assert approval['stop_bid'] == Decimal("1.07900")
    assert approval['quantity'] == pos.volume_lots
    assert approval['ctx'].mode == QuantityMode.BROKER_LOTS_MT5
    assert approval['ctx'].broker_spec == EURUSDm_EXNESS_STANDARD_SPEC
    assert approval['spread_model'] == spread


def test_spread_aware_auto_sizing_sell_respects_per_trade_risk_limit():
    import execution.order_manager as om_mod
    from risk.monetary import calculate_spread_aware_trade_risk_money, MonetaryContext, QuantityMode
    from risk.risk_manager import calculate_max_trade_risk

    spread = SpreadModel(Decimal("0.00030"))
    captured = {}

    real_sizer = om_mod.calculate_position_size_lots
    real_spread_risk = om_mod.calculate_spread_aware_trade_risk_money

    def spy_sizer(*args, **kwargs):
        captured['sizer_kwargs'] = kwargs
        return real_sizer(*args, **kwargs)

    def spy_spread_risk(*args, **kwargs):
        captured.setdefault('risk_calls', []).append({'args': args, 'kwargs': kwargs})
        return real_spread_risk(*args, **kwargs)

    om_mod.calculate_position_size_lots = spy_sizer
    om_mod.calculate_spread_aware_trade_risk_money = spy_spread_risk

    account = create_account(10000.00)
    try:
        order = place_simulated_broker_order(
            **base_kwargs(
                account=account,
                action="SELL",
                price=1.08000,
                starting_balance=10000.00,
                volume_lots=None,
                spread_model=spread,
            )
        )
    finally:
        om_mod.calculate_position_size_lots = real_sizer
        om_mod.calculate_spread_aware_trade_risk_money = real_spread_risk

    assert order["status"] == "SIMULATED", order
    pos = account.open_positions[0]
    assert order["price"] == pytest.approx(1.08000)
    assert pos.entry_price == pytest.approx(1.08000)
    assert pos.reference_entry_bid == Decimal("1.08000")
    assert pos.spread_at_entry == Decimal("0.00030")
    assert pos.stop_loss_price == pytest.approx(1.08100)

    assert captured['sizer_kwargs']['action'] == 'SELL'
    assert captured['sizer_kwargs']['spread_model'] == spread
    assert captured['sizer_kwargs']['entry_price'] == Decimal("1.08000")
    assert captured['sizer_kwargs']['stop_loss_price'] == Decimal("1.08100")

    ctx = MonetaryContext(mode=QuantityMode.BROKER_LOTS_MT5, broker_spec=EURUSDm_EXNESS_STANDARD_SPEC)
    risk = calculate_spread_aware_trade_risk_money(
        action="SELL",
        entry_bid=Decimal("1.08000"),
        stop_bid=Decimal("1.08100"),
        quantity=pos.volume_lots,
        ctx=ctx,
        spread_model=spread,
    )
    assert risk <= Decimal(str(calculate_max_trade_risk(10000.00)))

    approval_calls = [c for c in captured['risk_calls'] if c['kwargs'].get('quantity') == pos.volume_lots]
    assert approval_calls, "Expected spread-aware proposed-risk approval call with final volume"
    approval = approval_calls[-1]['kwargs']
    assert approval['action'] == 'SELL'
    assert approval['entry_bid'] == Decimal("1.08000")
    assert approval['stop_bid'] == Decimal("1.08100")
    assert approval['quantity'] == pos.volume_lots
    assert approval['ctx'].mode == QuantityMode.BROKER_LOTS_MT5
    assert approval['ctx'].broker_spec == EURUSDm_EXNESS_STANDARD_SPEC
    assert approval['spread_model'] == spread


def test_spread_aware_sell_occupancy_uses_reference_bid_and_no_spread_unchanged():
    spread = SpreadModel(Decimal("0.00030"))
    # Spread-aware SELL: reference BID same as fill; occupancy should block same BID.
    account = create_account(10000.00)
    first = place_simulated_broker_order(
        **base_kwargs(account=account, action="SELL", price=1.08000, starting_balance=10000.00, volume_lots=Decimal("0.01"), spread_model=spread)
    )
    assert first["status"] == "SIMULATED"
    dup = place_simulated_broker_order(
        **base_kwargs(account=account, action="SELL", price=1.08000, starting_balance=10000.00, volume_lots=Decimal("0.01"), spread_model=spread)
    )
    assert dup["status"] == "REJECTED"
    assert dup["rejection_reason"] == "occupied_level"

    # No-spread occupancy unchanged.
    account2 = create_account(10000.00)
    n1 = place_simulated_broker_order(
        **base_kwargs(account=account2, action="BUY", price=1.08000, starting_balance=10000.00, volume_lots=Decimal("0.01"), spread_model=None)
    )
    assert n1["status"] == "SIMULATED"
    n2 = place_simulated_broker_order(
        **base_kwargs(account=account2, action="BUY", price=1.08000, starting_balance=10000.00, volume_lots=Decimal("0.01"), spread_model=None)
    )
    assert n2["status"] == "REJECTED"
    assert n2["rejection_reason"] == "occupied_level"


def test_invalid_spread_model_type_rejected_before_mutation():
    account = create_account(10000.00)
    snap = snapshot_account(account)
    order = place_simulated_broker_order(
        **base_kwargs(account=account, starting_balance=10000.00, volume_lots=Decimal("0.01"), spread_model="0.0002")
    )
    assert order["status"] == "REJECTED"
    assert order["rejection_reason"] == "invalid_spread_model"
    assert_account_unchanged(account, snap)


def test_invalid_spread_model_contents_rejected_before_mutation():
    account = create_account(10000.00)
    snap = snapshot_account(account)
    # Bypass frozen dataclass init to create invalid content; order manager must reject.
    bad = SpreadModel.__new__(SpreadModel)
    object.__setattr__(bad, "spread", "bad")
    order = place_simulated_broker_order(
        **base_kwargs(account=account, starting_balance=10000.00, volume_lots=Decimal("0.01"), spread_model=bad)
    )
    assert order["status"] == "REJECTED"
    assert order["rejection_reason"] == "invalid_spread_model"
    assert_account_unchanged(account, snap)


def test_defensive_consistency_rejects_inconsistent_buy_execution_fill_without_mutation():
    from config.spread import SpreadModel
    import execution.order_manager as om_mod

    class InconsistentBuySpread(SpreadModel):
        def __init__(self):
            object.__setattr__(self, "spread", Decimal("0.00020"))
            object.__setattr__(self, "_calls", 0)

        def bid_to_ask(self, bid):
            object.__setattr__(self, "_calls", self._calls + 1)
            # First call used for execution derivation; second for consistency check.
            if self._calls == 2:
                return Decimal(str(bid)) + self.spread + Decimal("0.00001")
            return Decimal(str(bid)) + self.spread

    account = create_account(10000.00)
    snap = snapshot_account(account)
    opened = {"count": 0}
    real_open = om_mod.open_broker_position

    def spy_open(*args, **kwargs):
        opened["count"] += 1
        return real_open(*args, **kwargs)

    om_mod.open_broker_position = spy_open
    try:
        order = place_simulated_broker_order(
            **base_kwargs(
                account=account,
                action="BUY",
                price=1.08000,
                starting_balance=10000.00,
                volume_lots=Decimal("0.01"),
                spread_model=InconsistentBuySpread(),
            )
        )
    finally:
        om_mod.open_broker_position = real_open

    assert order["status"] == "REJECTED"
    assert order["rejection_reason"] == "invalid_execution_price"
    assert opened["count"] == 0
    assert_account_unchanged(account, snap)
    assert order in om_mod.simulated_broker_orders


def test_defensive_consistency_rejects_inconsistent_sell_execution_fill_without_mutation():
    import execution.order_manager as om_mod

    class InconsistentSellSpread(SpreadModel):
        def __init__(self):
            object.__setattr__(self, "spread", Decimal("0.00020"))

        def bid_to_ask(self, bid):
            # Keep ASK tick-valid for effective stop checks.
            return Decimal(str(bid)) + self.spread

    account = create_account(10000.00)
    snap = snapshot_account(account)
    opened = {"count": 0}
    real_open = om_mod.open_broker_position
    real_norm = om_mod._normalize_price_to_tick_decimal

    norm_calls = {"n": 0}

    def fake_norm(price, instrument):
        norm_calls["n"] += 1
        v = real_norm(price, instrument)
        if norm_calls["n"] == 1:
            # Defensive consistency branch is: if execution_price_dec != expected_entry: reject.
            # Make this reference object compare unequal only at that check.
            class FlipEqDecimal(Decimal):
                def __eq__(inner_self, other):
                    import inspect
                    for frame in inspect.stack()[1:6]:
                        if frame.function == "place_simulated_broker_order":
                            src = "".join(frame.code_context or [])
                            if "execution_price_dec != expected_entry" in src:
                                return False
                    return Decimal.__eq__(inner_self, other)

                def __ne__(inner_self, other):
                    eq = inner_self.__eq__(other)
                    return NotImplemented if eq is NotImplemented else not eq

            return FlipEqDecimal(str(v))
        return v

    real_is_tick = om_mod.is_price_on_tick

    def fake_is_tick(price, instrument):
        return real_is_tick(price, instrument)

    def spy_open(*args, **kwargs):
        opened["count"] += 1
        return real_open(*args, **kwargs)

    def capturing_norm(price, instrument):
        v = fake_norm(price, instrument)
        if norm_calls["n"] == 1:
            norm_calls["ref"] = v
        return v

    om_mod._normalize_price_to_tick_decimal = capturing_norm
    om_mod.is_price_on_tick = fake_is_tick
    om_mod.open_broker_position = spy_open
    try:
        order = place_simulated_broker_order(
            **base_kwargs(
                account=account,
                action="SELL",
                price=1.08000,
                starting_balance=10000.00,
                volume_lots=Decimal("0.01"),
                spread_model=InconsistentSellSpread(),
            )
        )
    finally:
        om_mod._normalize_price_to_tick_decimal = real_norm
        om_mod.is_price_on_tick = real_is_tick
        om_mod.open_broker_position = real_open

    assert order["status"] == "REJECTED"
    assert order["rejection_reason"] == "invalid_execution_price"
    assert opened["count"] == 0
    assert_account_unchanged(account, snap)
    assert order in om_mod.simulated_broker_orders


# --- Stage 3.4.3b.1: entry commission accounting in order manager ---


from config.commission import CommissionBasis, CommissionModel


def test_place_simulated_broker_order_deducts_entry_commission_and_rolls_back_on_record_failure(monkeypatch):
    account = create_account(1000.00)
    account.account_currency = "USD"
    model = CommissionModel(rate=Decimal("1"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    snap = snapshot_account(account)

    import execution.order_manager as om

    def boom(*args, **kwargs):
        raise RuntimeError("record failed")

    monkeypatch.setattr(om, "_record_broker_order", boom)
    with pytest.raises(RuntimeError, match="record failed"):
        place_simulated_broker_order(
            **base_kwargs(
                account=account,
                volume_lots=Decimal("0.10"),
                starting_balance=1000.00,
                commission_model=model,
                account_currency="USD",
            )
        )

    assert_account_unchanged(account, snap)
    assert simulated_broker_orders == []


def test_place_simulated_broker_order_rejects_nonzero_commission_without_account_currency():
    account = create_account(1000.00)
    snap = snapshot_account(account)
    model = CommissionModel(rate=Decimal("1"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    order = place_simulated_broker_order(
        **base_kwargs(account=account, volume_lots=Decimal("0.10"), starting_balance=1000.00, commission_model=model)
    )
    assert order["status"] == "REJECTED"
    assert order["rejection_reason"] == "missing_account_currency"
    assert_account_unchanged(account, snap)


def test_place_simulated_broker_order_rejects_commission_currency_mismatch_before_mutation():
    account = create_account(1000.00)
    account.account_currency = "USD"
    snap = snapshot_account(account)
    model = CommissionModel(rate=Decimal("1"), currency="EUR", basis=CommissionBasis.PER_LOT_PER_SIDE)
    order = place_simulated_broker_order(
        **base_kwargs(
            account=account,
            volume_lots=Decimal("0.01"),
            starting_balance=1000.00,
            commission_model=model,
            account_currency="USD",
        )
    )
    assert order["status"] == "REJECTED"
    assert order["rejection_reason"] == "position_open_failed"
    assert_account_unchanged(account, snap)


def test_place_simulated_broker_order_zero_commission_preserves_behavior():
    account = create_account(1000.00)
    account.account_currency = "USD"
    model = CommissionModel(rate=Decimal("0"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    order = place_simulated_broker_order(
        **base_kwargs(
            account=account,
            volume_lots=Decimal("0.01"),
            starting_balance=1000.00,
            commission_model=model,
            account_currency="USD",
        )
    )
    assert order["status"] == "SIMULATED"
    assert account.balance == pytest.approx(1000.00)
    assert account.open_positions[0].entry_commission_money == Decimal("0")


def test_place_simulated_broker_order_rejects_invalid_commission_model_type_before_mutation():
    account = create_account(1000.00)
    account.account_currency = "USD"
    snap = snapshot_account(account)
    order = place_simulated_broker_order(
        **base_kwargs(
            account=account,
            volume_lots=Decimal("0.10"),
            starting_balance=1000.00,
            commission_model="not-a-model",
            account_currency="USD",
        )
    )
    assert order["status"] == "REJECTED"
    assert order["rejection_reason"] == "invalid_commission_model"
    assert_account_unchanged(account, snap)
    assert all(o.get("position_id") != order.get("position_id") or o["status"] != "SIMULATED" for o in simulated_broker_orders)


@pytest.mark.parametrize("bad_currency", ["US", "USDT", "U$D", "US1", "", "   ", 123])
def test_place_simulated_broker_order_rejects_invalid_account_currency_before_mutation(bad_currency):
    account = create_account(1000.00)
    snap = snapshot_account(account)
    model = CommissionModel(rate=Decimal("1"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    order = place_simulated_broker_order(
        **base_kwargs(
            account=account,
            volume_lots=Decimal("0.10"),
            starting_balance=1000.00,
            commission_model=model,
            account_currency=bad_currency,
        )
    )
    assert order["status"] == "REJECTED"
    assert order["rejection_reason"] == "invalid_account_currency"
    assert_account_unchanged(account, snap)
    assert not any(o.get("status") == "SIMULATED" and o.get("symbol") == EURUSDm_EXNESS_STANDARD_SPEC.symbol for o in simulated_broker_orders if o is order)
