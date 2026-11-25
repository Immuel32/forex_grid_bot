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
from portfolio.account_manager import Account, create_account, open_broker_position, open_position
from config.commission import calculate_entry_commission, calculate_exit_commission
from risk.monetary import MonetaryContext, QuantityMode, calculate_spread_aware_trade_risk_money, calculate_trade_risk_money
from risk.position_sizer import calculate_broker_open_risk_money
from risk.risk_manager import calculate_max_trade_risk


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
    assert order["rejection_reason"] == "commission_currency_mismatch"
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


# --- Stage 3.4.3c.2: commission-aware order manager integration ---


def _total_candidate_risk(*, action, entry_bid_dec, stop_bid_dec, volume_lots, spec, spread_model=None, commission_model=None):
    ctx = MonetaryContext(mode=QuantityMode.BROKER_LOTS_MT5, broker_spec=spec)
    if spread_model is not None:
        price_risk = calculate_spread_aware_trade_risk_money(
            action=action,
            entry_bid=entry_bid_dec,
            stop_bid=stop_bid_dec,
            quantity=volume_lots,
            ctx=ctx,
            spread_model=spread_model,
        )
    else:
        price_risk = calculate_trade_risk_money(
            entry_price=entry_bid_dec,
            stop_loss_price=stop_bid_dec,
            quantity=volume_lots,
            ctx=ctx,
        )
    if commission_model is None or commission_model.rate == 0:
        return price_risk
    return price_risk + calculate_entry_commission(volume_lots, commission_model) + calculate_exit_commission(volume_lots, commission_model)


def test_auto_sizing_no_commission_model_unchanged():
    account = create_account(10000.00)
    snap = create_account(10000.00)
    base = place_simulated_broker_order(**base_kwargs(account=snap, volume_lots=None, starting_balance=10000.00))
    order = place_simulated_broker_order(**base_kwargs(account=account, volume_lots=None, starting_balance=10000.00, commission_model=None, account_currency=None))
    assert order["status"] == base["status"] == "SIMULATED"
    assert order["volume_lots"] == base["volume_lots"]
    assert account.open_positions[0].volume_lots == snap.open_positions[0].volume_lots


@pytest.mark.parametrize("basis", [CommissionBasis.PER_LOT_PER_SIDE, CommissionBasis.PER_LOT_ROUND_TRIP])
def test_auto_sizing_zero_rate_commission_equivalent(basis):
    model = CommissionModel(rate=Decimal("0"), currency="USD", basis=basis)
    account = create_account(10000.00)
    base_account = create_account(10000.00)
    base = place_simulated_broker_order(**base_kwargs(account=base_account, volume_lots=None, starting_balance=10000.00))
    order = place_simulated_broker_order(
        **base_kwargs(account=account, volume_lots=None, starting_balance=10000.00, commission_model=model, account_currency=None)
    )
    assert order["status"] == "SIMULATED"
    assert order["volume_lots"] == base["volume_lots"]


@pytest.mark.parametrize(
    "basis,rate",
    [
        (CommissionBasis.PER_LOT_PER_SIDE, Decimal("3.5")),
        (CommissionBasis.PER_LOT_ROUND_TRIP, Decimal("7")),
    ],
)
def test_auto_sizing_commission_reduces_volume_and_fits_budgets(basis, rate):
    spec = EURUSDm_EXNESS_STANDARD_SPEC
    account = create_account(10000.00)
    base_account = create_account(10000.00)
    model = CommissionModel(rate=rate, currency="USD", basis=basis)
    base = place_simulated_broker_order(**base_kwargs(account=base_account, volume_lots=None, starting_balance=10000.00))
    order = place_simulated_broker_order(
        **base_kwargs(account=account, volume_lots=None, starting_balance=10000.00, commission_model=model, account_currency="USD")
    )
    assert base["status"] == "SIMULATED"
    assert order["status"] == "SIMULATED"
    assert order["volume_lots"] < base["volume_lots"]
    total = _total_candidate_risk(
        action="BUY",
        entry_bid_dec=Decimal("1.08000"),
        stop_bid_dec=Decimal("1.07900"),
        volume_lots=order["volume_lots"],
        spec=spec,
        commission_model=model,
    )
    assert total <= Decimal(str(calculate_max_trade_risk(10000.0)))


def test_auto_sizing_spread_aware_commission_fits_budget():
    spec = EURUSDm_EXNESS_STANDARD_SPEC
    spread = SpreadModel(Decimal("0.00020"))
    model = CommissionModel(rate=Decimal("4"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    account = create_account(10000.00)
    base_account = create_account(10000.00)
    base = place_simulated_broker_order(
        **base_kwargs(account=base_account, volume_lots=None, starting_balance=10000.00, spread_model=spread)
    )
    order = place_simulated_broker_order(
        **base_kwargs(
            account=account,
            volume_lots=None,
            starting_balance=10000.00,
            spread_model=spread,
            commission_model=model,
            account_currency="USD",
        )
    )
    assert order["status"] == "SIMULATED"
    assert order["volume_lots"] < base["volume_lots"]
    total = _total_candidate_risk(
        action="BUY",
        entry_bid_dec=Decimal("1.08000"),
        stop_bid_dec=Decimal("1.07900"),
        volume_lots=order["volume_lots"],
        spec=spec,
        spread_model=spread,
        commission_model=model,
    )
    assert total <= Decimal(str(calculate_max_trade_risk(10000.0)))


def test_explicit_volume_no_commission_unchanged():
    account = create_account(10000.00)
    base_account = create_account(10000.00)
    base = place_simulated_broker_order(**base_kwargs(account=base_account, volume_lots=Decimal("0.10"), starting_balance=10000.00))
    order = place_simulated_broker_order(
        **base_kwargs(account=account, volume_lots=Decimal("0.10"), starting_balance=10000.00, commission_model=None, account_currency=None)
    )
    assert base["status"] == order["status"] == "SIMULATED"
    assert base["volume_lots"] == order["volume_lots"]


def test_explicit_volume_rejected_when_commission_exceeds_individual_budget_without_mutation():
    # 0.5% of 800 = 4.0. Price risk = 0.001*0.04*100000 = 4.0; commission per-side @4 = 0.32; total 4.32 > 4.0.
    account = create_account(800.00)
    snap = snapshot_account(account)
    model = CommissionModel(rate=Decimal("4"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    price_only = _total_candidate_risk(
        action="BUY", entry_bid_dec=Decimal("1.08000"), stop_bid_dec=Decimal("1.07900"),
        volume_lots=Decimal("0.04"), spec=EURUSDm_EXNESS_STANDARD_SPEC, commission_model=None,
    )
    total = _total_candidate_risk(
        action="BUY", entry_bid_dec=Decimal("1.08000"), stop_bid_dec=Decimal("1.07900"),
        volume_lots=Decimal("0.04"), spec=EURUSDm_EXNESS_STANDARD_SPEC, commission_model=model,
    )
    assert price_only == Decimal("4.0000000")
    assert total == Decimal("4.3200000")
    assert price_only <= Decimal("4.0")
    assert total > Decimal("4.0")

    order = place_simulated_broker_order(
        **base_kwargs(account=account, volume_lots=Decimal("0.04"), starting_balance=800.00, commission_model=model, account_currency="USD")
    )
    assert order["status"] == "REJECTED"
    assert order["rejection_reason"] == "per_trade_risk_exceeded"
    assert_account_unchanged(account, snap)


def test_explicit_volume_rejected_when_commission_exceeds_total_open_budget_without_mutation():
    spec = EURUSDm_EXNESS_STANDARD_SPEC
    account = create_account(10000.00)
    # Open existing position consuming most of total-open budget but leaving per-trade room.
    existing = open_broker_position(
        account=account,
        action="BUY",
        entry_price=Decimal("1.09000"),
        volume_lots=Decimal("0.95"),
        stop_loss_price=1.08900,
        broker_spec=spec,
    )
    assert existing.position_id == 1
    snap = snapshot_account(account)
    model = CommissionModel(rate=Decimal("4"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    # candidate: price risk 5.0, commission 0.40, total 5.40; current open 95, total limit 100, per-trade 50.
    total = _total_candidate_risk(
        action="BUY", entry_bid_dec=Decimal("1.08000"), stop_bid_dec=Decimal("1.07900"),
        volume_lots=Decimal("0.05"), spec=spec, commission_model=model,
    )
    current_open = calculate_broker_open_risk_money(account.open_positions, MonetaryContext(mode=QuantityMode.BROKER_LOTS_MT5, broker_spec=spec))
    assert current_open == Decimal("95.0000000")
    assert total == Decimal("5.4000000")
    assert Decimal("5.0") <= Decimal("50")
    assert current_open + Decimal("5.0") <= Decimal("100")
    assert current_open + total > Decimal("100")

    order = place_simulated_broker_order(
        **base_kwargs(account=account, volume_lots=Decimal("0.05"), starting_balance=10000.00, commission_model=model, account_currency="USD")
    )
    assert order["status"] == "REJECTED"
    assert order["rejection_reason"] == "total_open_risk_exceeded"
    assert_account_unchanged(account, snap)


def test_explicit_volume_rejected_when_commission_exceeds_daily_budget_without_mutation():
    spec = EURUSDm_EXNESS_STANDARD_SPEC
    account = create_account(10000.00)
    snap = snapshot_account(account)
    model = CommissionModel(rate=Decimal("4"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    # daily loss 96, daily limit 100, candidate price risk 3, commission 0.24, total 3.24 => 99.24 <=100? no, wait
    # Use daily_loss 97: 97 + 3.24 = 100.24 > 100, but 97 + 3.0 = 100 <= 100
    total = _total_candidate_risk(
        action="BUY", entry_bid_dec=Decimal("1.08000"), stop_bid_dec=Decimal("1.07900"),
        volume_lots=Decimal("0.03"), spec=spec, commission_model=model,
    )
    assert Decimal("3.0") <= Decimal("3.0")
    assert total > Decimal("3.0")
    order = place_simulated_broker_order(
        **base_kwargs(
            account=account, volume_lots=Decimal("0.03"), starting_balance=10000.00,
            daily_loss=97.0, commission_model=model, account_currency="USD",
        )
    )
    assert order["status"] == "REJECTED"
    assert order["rejection_reason"] == "daily_loss_exceeded"
    assert_account_unchanged(account, snap)


def test_explicit_volume_spread_aware_commission_rejected_without_mutation():
    spec = EURUSDm_EXNESS_STANDARD_SPEC
    spread = SpreadModel(Decimal("0.00020"))
    model = CommissionModel(rate=Decimal("4"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    account = create_account(1000.00)
    snap = snapshot_account(account)
    # BUY spread-aware price risk for 0.03 lots, stop 0.001 below bid, spread 0.0002: (0.0012)*0.03*100000=3.6
    # commission 8/lot * 0.03 = 0.24; total 3.84 <= 4.0; use 0.04? price 4.8>4 reject by price. Need boundary.
    # 0.031 not on step 0.01, so use step-aligned case: 0.03 price 3.6, total 3.84 ok. 0.04 price 4.8.
    # choose account where per-trade is 3.7: 740 balance*0.005=3.7. price 3.6 ok, total 3.84 > 3.7
    account2 = create_account(740.00)
    snap2 = snapshot_account(account2)
    price_only = _total_candidate_risk(
        action="BUY", entry_bid_dec=Decimal("1.08000"), stop_bid_dec=Decimal("1.07900"),
        volume_lots=Decimal("0.03"), spec=spec, spread_model=spread, commission_model=None,
    )
    total = _total_candidate_risk(
        action="BUY", entry_bid_dec=Decimal("1.08000"), stop_bid_dec=Decimal("1.07900"),
        volume_lots=Decimal("0.03"), spec=spec, spread_model=spread, commission_model=model,
    )
    assert price_only == Decimal("3.6000000")
    assert total == Decimal("3.8400000")
    order = place_simulated_broker_order(
        **base_kwargs(
            account=account2, volume_lots=Decimal("0.03"), starting_balance=740.00,
            spread_model=spread, commission_model=model, account_currency="USD",
        )
    )
    assert order["status"] == "REJECTED"
    assert order["rejection_reason"] == "per_trade_risk_exceeded"
    assert_account_unchanged(account2, snap2)


@pytest.mark.parametrize("basis,rate", [(CommissionBasis.PER_LOT_PER_SIDE, Decimal("2")), (CommissionBasis.PER_LOT_ROUND_TRIP, Decimal("4"))])
def test_explicit_volume_commission_aware_both_bases_accept_when_within_budget(basis, rate):
    account = create_account(10000.00)
    model = CommissionModel(rate=rate, currency="USD", basis=basis)
    order = place_simulated_broker_order(
        **base_kwargs(account=account, volume_lots=Decimal("0.10"), starting_balance=10000.00, commission_model=model, account_currency="USD")
    )
    assert order["status"] == "SIMULATED"
    pos = account.open_positions[0]
    assert pos.entry_commission_money == calculate_entry_commission(Decimal("0.10"), model)
    # Stage 3.4.3b.1: exit commission reserved as 0 metadata at open; actual exit deducted on close.
    assert pos.exit_commission_money == Decimal("0")
    assert pos.total_commission_money == pos.entry_commission_money


def test_explicit_volume_missing_account_currency_nonzero_rejected_before_mutation():
    account = create_account(10000.00)
    snap = snapshot_account(account)
    model = CommissionModel(rate=Decimal("1"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    order = place_simulated_broker_order(
        **base_kwargs(account=account, volume_lots=Decimal("0.10"), starting_balance=10000.00, commission_model=model, account_currency=None)
    )
    assert order["status"] == "REJECTED"
    assert order["rejection_reason"] == "missing_account_currency"
    assert_account_unchanged(account, snap)


def test_explicit_volume_mismatched_currency_nonzero_rejected_before_mutation():
    account = create_account(10000.00)
    snap = snapshot_account(account)
    model = CommissionModel(rate=Decimal("1"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    order = place_simulated_broker_order(
        **base_kwargs(account=account, volume_lots=Decimal("0.10"), starting_balance=10000.00, commission_model=model, account_currency="EUR")
    )
    assert order["status"] == "REJECTED"
    assert order["rejection_reason"] == "commission_currency_mismatch"
    assert_account_unchanged(account, snap)


def test_zero_rate_missing_currency_allowed_and_no_cost():
    account = create_account(10000.00)
    model = CommissionModel(rate=Decimal("0"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    order = place_simulated_broker_order(
        **base_kwargs(account=account, volume_lots=Decimal("0.10"), starting_balance=10000.00, commission_model=model, account_currency=None)
    )
    assert order["status"] == "SIMULATED"
    assert account.balance == pytest.approx(10000.0)
    assert account.open_positions[0].entry_commission_money == Decimal("0")


def test_zero_rate_mismatched_explicit_currency_rejected_before_mutation_no_monetary_cost():
    # Zero-rate commission has zero monetary cost; mismatch must not create monetary cost.
    # Account currency metadata must remain consistent, so reject before mutation.
    account = create_account(10000.00)
    snap = snapshot_account(account)
    model = CommissionModel(rate=Decimal("0"), currency="USD", basis=CommissionBasis.PER_LOT_ROUND_TRIP)
    order = place_simulated_broker_order(
        **base_kwargs(account=account, volume_lots=Decimal("0.10"), starting_balance=10000.00, commission_model=model, account_currency="EUR")
    )
    assert order["status"] == "REJECTED"
    assert order["rejection_reason"] == "commission_currency_mismatch"
    assert_account_unchanged(account, snap)


def test_successful_order_deducts_entry_commission_exactly_once(monkeypatch):
    account = create_account(10000.00)
    model = CommissionModel(rate=Decimal("1"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    calls = {"n": 0}
    real_open = open_broker_position

    def spy_open(*args, **kwargs):
        calls["n"] += 1
        return real_open(*args, **kwargs)

    monkeypatch.setattr("execution.order_manager.open_broker_position", spy_open)
    order = place_simulated_broker_order(
        **base_kwargs(account=account, volume_lots=Decimal("0.10"), starting_balance=10000.00, commission_model=model, account_currency="USD")
    )
    assert order["status"] == "SIMULATED"
    assert calls["n"] == 1
    expected_entry = calculate_entry_commission(Decimal("0.10"), model)
    assert account.balance == pytest.approx(10000.0 - float(expected_entry))
    assert account.open_positions[0].entry_commission_money == expected_entry


def test_invalid_commission_model_type_rejected_before_mutation_for_explicit_volume():
    account = create_account(10000.00)
    snap = snapshot_account(account)
    order = place_simulated_broker_order(
        **base_kwargs(account=account, volume_lots=Decimal("0.10"), starting_balance=10000.00, commission_model=object(), account_currency="USD")
    )
    assert order["status"] == "REJECTED"
    assert order["rejection_reason"] == "invalid_commission_model"
    assert_account_unchanged(account, snap)


# ---- Stage 3.4.3d.4.1: optional remaining daily risk budget ----


def test_remaining_daily_risk_budget_none_preserves_existing_daily_loss_behavior():
    account = create_account(1000.00)
    # 0.5% of 1000 = 5 daily limit, daily loss 3, 0.02 lot * 100 price-move value = 2 risk => allowed
    order = place_simulated_broker_order(
        **base_kwargs(account=account, volume_lots=Decimal("0.02"), daily_loss=Decimal("3.0"), starting_balance=1000.00)
    )
    assert order["status"] == "SIMULATED"
    assert "rejection_reason" not in order


def test_remaining_daily_risk_budget_passed_to_automatic_sizing(monkeypatch):
    import execution.order_manager as om

    account = create_account(10000.00)
    real_sizer = om.calculate_position_size_lots
    captured = {}

    def spy(**kwargs):
        captured.update(kwargs)
        return real_sizer(**kwargs)

    monkeypatch.setattr(om, "calculate_position_size_lots", spy)
    order = place_simulated_broker_order(
        **base_kwargs(
            account=account,
            volume_lots=None,
            daily_loss=Decimal("99"),
            starting_balance=10000.00,
            remaining_daily_risk_budget=Decimal("12.5"),
        )
    )
    assert order["status"] == "SIMULATED"
    assert captured["remaining_daily_risk_budget"] == Decimal("12.5")
    assert captured["daily_loss"] == Decimal("99")


def test_remaining_daily_risk_budget_explicit_exact_boundary_accepted():
    account = create_account(10000.00)
    # price risk for 0.01 lot over 0.0010 stop distance = 1.0
    order = place_simulated_broker_order(
        **base_kwargs(
            account=account,
            volume_lots=Decimal("0.01"),
            daily_loss=Decimal("999"),
            starting_balance=10000.00,
            remaining_daily_risk_budget=Decimal("1.0"),
        )
    )
    assert order["status"] == "SIMULATED"
    assert account.open_positions[0].volume_lots == Decimal("0.01")


def test_remaining_daily_risk_budget_explicit_exceeds_rejected():
    account = create_account(10000.00)
    snap = snapshot_account(account)
    order = place_simulated_broker_order(
        **base_kwargs(
            account=account,
            volume_lots=Decimal("0.01"),
            daily_loss=Decimal("0"),
            starting_balance=10000.00,
            remaining_daily_risk_budget=Decimal("0.99"),
        )
    )
    assert order["status"] == "REJECTED"
    assert order["rejection_reason"] == "daily_loss_exceeded"
    assert_account_unchanged(account, snap)


def test_remaining_daily_risk_budget_new_path_does_not_add_daily_loss_or_open_risk_again():
    account = create_account(10000.00)
    existing = open_broker_position(
        account=account,
        action="BUY",
        entry_price=Decimal("1.20000"),
        volume_lots=Decimal("0.90"),
        stop_loss_price=1.19900,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
    )
    # Full open risk is 90 USD. Old path would fail because daily/open-risk terms overwhelm.
    # New budget is precomputed remaining daily risk; it must not be reduced again.
    # Proposed 0.01 lot risk=1.0, total-open allows 10 remaining, so it should pass.
    order = place_simulated_broker_order(
        **base_kwargs(
            account=account,
            volume_lots=Decimal("0.01"),
            daily_loss=Decimal("999"),
            starting_balance=10000.00,
            remaining_daily_risk_budget=Decimal("5.0"),
        )
    )
    assert order["status"] == "SIMULATED"
    assert existing.position_id in [p.position_id for p in account.open_positions]


def test_remaining_daily_risk_budget_individual_and_total_open_risk_still_enforced():
    account = create_account(10000.00)
    open_broker_position(
        account=account,
        action="BUY",
        entry_price=Decimal("1.20000"),
        volume_lots=Decimal("0.99"),
        stop_loss_price=1.19900,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
    )
    snap = snapshot_account(account)
    # Remaining total-open risk = 1.0 USD; proposed 0.02 lot price risk=2.0 exceeds total-open even with big daily budget.
    order = place_simulated_broker_order(
        **base_kwargs(
            account=account,
            volume_lots=Decimal("0.02"),
            daily_loss=Decimal("0"),
            starting_balance=10000.00,
            remaining_daily_risk_budget=Decimal("100"),
        )
    )
    assert order["status"] == "REJECTED"
    assert order["rejection_reason"] == "total_open_risk_exceeded"
    assert_account_unchanged(account, snap)


def test_remaining_daily_risk_budget_commission_aware_includes_entry_and_exit_once():
    account = create_account(10000.00, account_currency="USD")
    model = CommissionModel(rate=Decimal("4"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    # 0.10 lot: price risk 10, commission 0.8, total 10.8
    ok = place_simulated_broker_order(
        **base_kwargs(
            account=account,
            volume_lots=Decimal("0.10"),
            starting_balance=10000.00,
            commission_model=model,
            account_currency="USD",
            remaining_daily_risk_budget=Decimal("10.8"),
        )
    )
    assert ok["status"] == "SIMULATED"

    account2 = create_account(10000.00, account_currency="USD")
    snap = snapshot_account(account2)
    bad = place_simulated_broker_order(
        **base_kwargs(
            account=account2,
            volume_lots=Decimal("0.10"),
            starting_balance=10000.00,
            commission_model=model,
            account_currency="USD",
            remaining_daily_risk_budget=Decimal("10.79"),
        )
    )
    assert bad["status"] == "REJECTED"
    assert bad["rejection_reason"] == "daily_loss_exceeded"
    assert_account_unchanged(account2, snap)


def test_remaining_daily_risk_budget_zero_rejects_positive_risk():
    account = create_account(10000.00)
    snap = snapshot_account(account)
    order = place_simulated_broker_order(
        **base_kwargs(
            account=account,
            volume_lots=Decimal("0.01"),
            starting_balance=10000.00,
            remaining_daily_risk_budget=Decimal("0"),
        )
    )
    assert order["status"] == "REJECTED"
    assert order["rejection_reason"] == "daily_loss_exceeded"
    assert_account_unchanged(account, snap)


@pytest.mark.parametrize("bad_budget", [True, False, -1, Decimal("-0.01"), float("nan"), float("inf"), "abc", []])
def test_remaining_daily_risk_budget_invalid_rejected_before_mutation(bad_budget):
    account = create_account(10000.00)
    snap = snapshot_account(account)
    order = place_simulated_broker_order(
        **base_kwargs(
            account=account,
            volume_lots=Decimal("0.01"),
            starting_balance=10000.00,
            remaining_daily_risk_budget=bad_budget,
        )
    )
    assert order["status"] == "REJECTED"
    assert order["rejection_reason"] == "invalid_remaining_daily_risk_budget"
    assert_account_unchanged(account, snap)
