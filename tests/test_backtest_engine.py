import math
from decimal import Decimal

import pytest

from backtesting.backtest_engine import (
    calculate_exit_prices,
    check_exit_trigger,
    manage_broker_position_exit,
    manage_position_exit,
)
from config.broker_spec import EURUSDm_EXNESS_STANDARD_SPEC
from config.instrument import EURUSD_SPEC, InstrumentSpec
from config.quantity import QuantityMode
from portfolio.account_manager import (
    Account,
    Position,
    close_broker_position,
    create_account,
    open_broker_position,
    open_position,
)
from config.commission import CommissionBasis, CommissionModel
from risk.monetary import MonetaryContext

def test_calculate_buy_exit_prices():
    result = calculate_exit_prices("BUY", 1.08000, 10)

    assert result == {
        "take_profit": 1.08100,
        "stop_loss": 1.07900,
    }


def test_calculate_sell_exit_prices():
    result = calculate_exit_prices("SELL", 1.08000, 10)

    assert result == {
        "take_profit": 1.07900,
        "stop_loss": 1.08100,
    }


def test_reject_invalid_action():
    with pytest.raises(ValueError):
        calculate_exit_prices("HOLD", 1.08000, 10)


def test_reject_invalid_entry_price():
    with pytest.raises(ValueError):
        calculate_exit_prices("BUY", 0, 10)


def test_reject_invalid_grid_spacing():
    with pytest.raises(ValueError):
        calculate_exit_prices("BUY", 1.08000, 0)

def test_detect_buy_take_profit():
    result = check_exit_trigger(
        action="BUY",
        take_profit=1.08100,
        stop_loss=1.07900,
        candle_high=1.08150,
        candle_low=1.08010,
    )

    assert result == {
        "exit_price": 1.08100,
        "reason": "TAKE_PROFIT",
    }


def test_detect_sell_take_profit():
    result = check_exit_trigger(
        action="SELL",
        take_profit=1.07900,
        stop_loss=1.08100,
        candle_high=1.07990,
        candle_low=1.07850,
    )

    assert result == {
        "exit_price": 1.07900,
        "reason": "TAKE_PROFIT",
    }


def test_stop_loss_takes_priority_when_both_are_hit():
    result = check_exit_trigger(
        action="BUY",
        take_profit=1.08100,
        stop_loss=1.07900,
        candle_high=1.08150,
        candle_low=1.07850,
    )

    assert result == {
        "exit_price": 1.07900,
        "reason": "STOP_LOSS",
    }


def test_no_exit_when_neither_level_is_hit():
    result = check_exit_trigger(
        action="BUY",
        take_profit=1.08100,
        stop_loss=1.07900,
        candle_high=1.08080,
        candle_low=1.07920,
    )

    assert result is None

def test_manage_position_exit_closes_profitable_buy():
    account = create_account(10.00)

    position = open_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        quantity=1000,
    )

    result = manage_position_exit(
        account=account,
        position_id=position.position_id,
        take_profit=1.08100,
        stop_loss=1.07900,
        candle_high=1.08150,
        candle_low=1.08010,
    )

    assert result["reason"] == "TAKE_PROFIT"
    assert result["pnl"] == pytest.approx(1.00)
    assert account.balance == pytest.approx(11.00)
    assert len(account.open_positions) == 0
    assert len(account.closed_positions) == 1


def test_manage_position_exit_closes_losing_buy():
    account = create_account(10.00)

    position = open_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        quantity=1000,
    )

    result = manage_position_exit(
        account=account,
        position_id=position.position_id,
        take_profit=1.08100,
        stop_loss=1.07900,
        candle_high=1.08050,
        candle_low=1.07850,
    )

    assert result["reason"] == "STOP_LOSS"
    assert result["pnl"] == pytest.approx(-1.00)
    assert account.balance == pytest.approx(9.00)
    assert len(account.open_positions) == 0


def test_manage_position_exit_rejects_unknown_position():
    account = create_account(10.00)

    with pytest.raises(ValueError, match="Position not found"):
        manage_position_exit(
            account=account,
            position_id=999,
            take_profit=1.08100,
            stop_loss=1.07900,
            candle_high=1.08150,
            candle_low=1.08010,
        )

def make_eurusd_4dp_spec():
    return InstrumentSpec(
        symbol="EURUSD",
        pip_size=Decimal("0.0001"),
        tick_size=Decimal("0.0001"),
        price_digits=4,
    )


def test_calculate_exit_prices_default_backward_compatibility():
    result = calculate_exit_prices("BUY", 1.08000, 10)
    explicit = calculate_exit_prices("BUY", 1.08000, 10, EURUSD_SPEC)
    assert result == {"take_profit": 1.08100, "stop_loss": 1.07900}
    assert result == explicit


def test_calculate_exit_prices_explicit_five_digit_configuration():
    spec_5dp = InstrumentSpec(
        symbol="EURUSD",
        pip_size=Decimal("0.0001"),
        tick_size=Decimal("0.00001"),
        price_digits=5,
    )
    buy = calculate_exit_prices("BUY", 1.08000, 10, spec_5dp)
    sell = calculate_exit_prices("SELL", 1.08000, 10, spec_5dp)
    assert buy == {"take_profit": 1.08100, "stop_loss": 1.07900}
    assert sell == {"take_profit": 1.07900, "stop_loss": 1.08100}


def test_calculate_exit_prices_explicit_four_digit_buy_sell():
    spec_4dp = make_eurusd_4dp_spec()
    buy = calculate_exit_prices("BUY", 1.0800, 10, spec_4dp)
    sell = calculate_exit_prices("SELL", 1.0800, 10, spec_4dp)
    assert buy == {"take_profit": 1.0810, "stop_loss": 1.0790}
    assert sell == {"take_profit": 1.0790, "stop_loss": 1.0810}


def test_calculate_exit_prices_round_half_up_boundary_four_and_five_digit():
    spec_4dp = make_eurusd_4dp_spec()
    spec_5dp = InstrumentSpec(
        symbol="EURUSD",
        pip_size=Decimal("0.0001"),
        tick_size=Decimal("0.00001"),
        price_digits=5,
    )
    # 0.5 pips = 0.00005; boundary normalization must use ROUND_HALF_UP.
    buy_4dp = calculate_exit_prices("BUY", 1.0800, 0.5, spec_4dp)
    buy_5dp = calculate_exit_prices("BUY", 1.08000, 0.05, spec_5dp)
    assert buy_4dp == {"take_profit": 1.0801, "stop_loss": 1.0800}
    assert buy_5dp == {"take_profit": 1.08001, "stop_loss": 1.08000}


def test_calculate_exit_prices_pip_distance_invariant_four_and_five_digit():
    spec_4dp = make_eurusd_4dp_spec()
    spec_5dp = InstrumentSpec(
        symbol="EURUSD",
        pip_size=Decimal("0.0001"),
        tick_size=Decimal("0.00001"),
        price_digits=5,
    )
    buy_4dp = calculate_exit_prices("BUY", 1.0800, 10, spec_4dp)
    buy_5dp = calculate_exit_prices("BUY", 1.08000, 10, spec_5dp)
    assert buy_4dp["take_profit"] - buy_4dp["stop_loss"] == pytest.approx(0.0020)
    assert buy_5dp["take_profit"] - buy_5dp["stop_loss"] == pytest.approx(0.0020)
    assert (buy_4dp["take_profit"] - buy_4dp["stop_loss"]) == pytest.approx(
        buy_5dp["take_profit"] - buy_5dp["stop_loss"]
    )


def test_calculate_exit_prices_float_boundary_regression():
    spec_4dp = make_eurusd_4dp_spec()
    # float(1.08005 - 0.0001) can drift in binary; Decimal math + ROUND_HALF_UP
    # must keep TP/SL on the correct 4-digit tick boundaries.
    result = calculate_exit_prices("BUY", 1.08005, 1, spec_4dp)
    assert result == {"take_profit": 1.0802, "stop_loss": 1.0800}


@pytest.mark.parametrize(
    "invalid_entry_price",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        Decimal("NaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
    ],
)
def test_calculate_exit_prices_rejects_non_finite_entry_price(invalid_entry_price):
    with pytest.raises(ValueError, match="Entry price must be a finite number greater than zero"):
        calculate_exit_prices("BUY", invalid_entry_price, 10)


@pytest.mark.parametrize(
    "invalid_spacing",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        Decimal("NaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
    ],
)
def test_calculate_exit_prices_rejects_non_finite_grid_spacing_pips(invalid_spacing):
    with pytest.raises(ValueError, match="Grid spacing must be a finite number greater than zero"):
        calculate_exit_prices("BUY", 1.08000, invalid_spacing)


def test_calculate_exit_prices_rejects_buy_non_positive_stop_loss():
    # 10000 pips below 1.00000 produces a non-positive stop-loss.
    with pytest.raises(ValueError, match="Exit prices must be greater than zero"):
        calculate_exit_prices("BUY", 1.00000, 10000)


def test_calculate_exit_prices_rejects_sell_non_positive_take_profit():
    # 10000 pips below 1.00000 produces a non-positive take-profit for SELL.
    with pytest.raises(ValueError, match="Exit prices must be greater than zero"):
        calculate_exit_prices("SELL", 1.00000, 10000)


def test_calculate_exit_prices_rejects_non_positive_after_normalization():
    # Stop-loss normalizes to zero at 4-digit precision.
    spec_4dp = make_eurusd_4dp_spec()
    with pytest.raises(ValueError, match="Exit prices must be greater than zero"):
        calculate_exit_prices("BUY", 0.0001, 1, spec_4dp)

# --- Stage 3.2b.4.3a: broker single-position exit primitive ---

BROKER_CTX = MonetaryContext(
    mode=QuantityMode.BROKER_LOTS_MT5,
    broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
)


def broker_account_with_position(
    action="BUY",
    entry=1.08000,
    stop=1.07900,
    lots=Decimal("0.01"),
    balance=1000.0,
):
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


def snapshot_account(account):
    return {
        "balance": account.balance,
        "open_positions_obj": account.open_positions,
        "open_ids": [p.position_id for p in account.open_positions],
        "open_positions_contents": list(account.open_positions),
        "closed_positions_obj": account.closed_positions,
        "closed": list(account.closed_positions),
        "quantity_mode": account.quantity_mode,
        "next_position_id": account.next_position_id,
    }


def assert_account_snapshot(account, snap):
    assert account.balance == snap["balance"]
    assert account.open_positions is snap["open_positions_obj"]
    assert [p.position_id for p in account.open_positions] == snap["open_ids"]
    assert account.open_positions == snap["open_positions_contents"]
    assert account.closed_positions is snap["closed_positions_obj"]
    assert account.closed_positions == snap["closed"]
    assert account.quantity_mode == snap["quantity_mode"]
    assert account.next_position_id == snap["next_position_id"]


def test_manage_broker_position_exit_buy_take_profit():
    account, pos = broker_account_with_position(action="BUY", entry=1.08000, stop=1.07900)
    result = manage_broker_position_exit(
        account=account,
        position_id=pos.position_id,
        take_profit=1.08100,
        candle_high=1.08150,
        candle_low=1.08010,
        ctx=BROKER_CTX,
    )
    assert result == {
        "position_id": pos.position_id,
        "exit_price": 1.08100,
        "reason": "TAKE_PROFIT",
        "pnl_money": Decimal("1.00"),
    }
    assert isinstance(result["pnl_money"], Decimal)
    assert "pnl" not in result
    assert account.balance == pytest.approx(1001.0)
    assert account.open_positions == []
    assert len(account.closed_positions) == 1
    rec = account.closed_positions[0]
    assert rec["quantity_mode"] == "BROKER_LOTS_MT5"
    assert rec["volume_lots"] == Decimal("0.01")
    assert rec["pnl_money"] == Decimal("1.00")
    assert "quantity" not in rec
    assert "pnl" not in rec


def test_manage_broker_position_exit_buy_stop_loss():
    account, pos = broker_account_with_position(action="BUY", entry=1.08000, stop=1.07900)
    result = manage_broker_position_exit(
        account=account,
        position_id=pos.position_id,
        take_profit=1.08100,
        candle_high=1.08050,
        candle_low=1.07850,
        ctx=BROKER_CTX,
    )
    assert result["reason"] == "STOP_LOSS"
    assert result["exit_price"] == 1.07900
    assert result["pnl_money"] == Decimal("-1.00")


def test_manage_broker_position_exit_sell_take_profit_and_stop_loss():
    account, pos = broker_account_with_position(action="SELL", entry=1.08000, stop=1.08100)
    tp = manage_broker_position_exit(
        account=account,
        position_id=pos.position_id,
        take_profit=1.07900,
        candle_high=1.07990,
        candle_low=1.07850,
        ctx=BROKER_CTX,
    )
    assert tp["reason"] == "TAKE_PROFIT"
    assert tp["pnl_money"] == Decimal("1.00")

    account2, pos2 = broker_account_with_position(action="SELL", entry=1.08000, stop=1.08100)
    sl = manage_broker_position_exit(
        account=account2,
        position_id=pos2.position_id,
        take_profit=1.07900,
        candle_high=1.08150,
        candle_low=1.07950,
        ctx=BROKER_CTX,
    )
    assert sl["reason"] == "STOP_LOSS"
    assert sl["exit_price"] == 1.08100
    assert sl["pnl_money"] == Decimal("-1.00")


@pytest.mark.parametrize(
    "basis,expected_exit",
    [
        (CommissionBasis.PER_LOT_PER_SIDE, Decimal("0.35")),
        (CommissionBasis.PER_LOT_ROUND_TRIP, Decimal("0.175")),
    ],
)
def test_manage_broker_position_exit_commission_bearing_preserves_return_shape_and_accounting(
    basis, expected_exit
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
    entry_commission = Decimal("0.35") if basis is CommissionBasis.PER_LOT_PER_SIDE else Decimal("0.175")

    result = manage_broker_position_exit(
        account=account,
        position_id=pos.position_id,
        take_profit=1.08100,
        candle_high=1.08150,
        candle_low=1.08010,
        ctx=BROKER_CTX,
    )

    gross_pnl = Decimal("10.00000")
    expected_total = entry_commission + expected_exit
    expected_net = gross_pnl - expected_total
    assert result == {
        "position_id": pos.position_id,
        "exit_price": 1.08100,
        "reason": "TAKE_PROFIT",
        "pnl_money": gross_pnl,
    }
    assert set(result.keys()) == {"position_id", "exit_price", "reason", "pnl_money"}
    assert isinstance(result["pnl_money"], Decimal)

    assert account.open_positions == []
    assert len(account.closed_positions) == 1
    rec = account.closed_positions[0]
    assert rec["pnl_money"] == gross_pnl
    assert rec["entry_commission_money"] == entry_commission
    assert rec["exit_commission_money"] == expected_exit
    assert rec["total_commission_money"] == expected_total
    assert rec["net_pnl_money"] == expected_net
    assert rec["commission_currency"] == "USD"
    assert rec["commission_basis"] == basis
    assert rec["commission_rate"] == Decimal("3.5")
    assert account.balance == pytest.approx(float(Decimal(str(balance_after_open)) + gross_pnl - expected_exit))

    # Exit commission deducted once: position is gone and cannot be closed again.
    with pytest.raises(ValueError, match="Position not found"):
        manage_broker_position_exit(
            account=account,
            position_id=pos.position_id,
            take_profit=1.08100,
            candle_high=1.08150,
            candle_low=1.08010,
            ctx=BROKER_CTX,
        )


def test_manage_broker_position_exit_both_touched_prefers_stop_loss():
    account, pos = broker_account_with_position(action="BUY", entry=1.08000, stop=1.07900)
    result = manage_broker_position_exit(
        account=account,
        position_id=pos.position_id,
        take_profit=1.08100,
        candle_high=1.08150,
        candle_low=1.07850,
        ctx=BROKER_CTX,
    )
    assert result["reason"] == "STOP_LOSS"
    assert result["exit_price"] == 1.07900


def test_manage_broker_position_exit_gap_through_stop_uses_configured_level_without_candle_open():
    # Backward compatibility: without candle_open, configured trigger-level fill is preserved.
    account, pos = broker_account_with_position(action="BUY", entry=1.08000, stop=1.07900)
    result = manage_broker_position_exit(
        account=account,
        position_id=pos.position_id,
        take_profit=1.08100,
        candle_high=1.07880,
        candle_low=1.07800,
        ctx=BROKER_CTX,
    )
    assert result["reason"] == "STOP_LOSS"
    assert result["exit_price"] == 1.07900
    assert result["pnl_money"] == Decimal("-1.00")


def test_manage_broker_position_exit_no_exit_returns_none_without_mutation():
    account, pos = broker_account_with_position(action="BUY", entry=1.08000, stop=1.07900)
    snap = snapshot_account(account)
    result = manage_broker_position_exit(
        account=account,
        position_id=pos.position_id,
        take_profit=1.08100,
        candle_high=1.08080,
        candle_low=1.07920,
        ctx=BROKER_CTX,
    )
    assert result is None
    assert_account_snapshot(account, snap)


def test_manage_broker_position_exit_sl_only_and_tp_only_supported():
    account, pos = broker_account_with_position(action="BUY", entry=1.08000, stop=1.07900)
    sl = manage_broker_position_exit(
        account=account,
        position_id=pos.position_id,
        take_profit=None,
        candle_high=1.08050,
        candle_low=1.07850,
        ctx=BROKER_CTX,
    )
    assert sl["reason"] == "STOP_LOSS"

    account2 = create_account(1000.0)
    pos2 = open_broker_position(
        account=account2,
        action="BUY",
        entry_price=1.08000,
        volume_lots=Decimal("0.01"),
        stop_loss_price=None,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
    )
    tp = manage_broker_position_exit(
        account=account2,
        position_id=pos2.position_id,
        take_profit=1.08100,
        candle_high=1.08150,
        candle_low=1.08010,
        ctx=BROKER_CTX,
    )
    assert tp["reason"] == "TAKE_PROFIT"
    assert tp["pnl_money"] == Decimal("1.00")


def test_manage_broker_position_exit_rejects_both_levels_missing():
    account, pos = broker_account_with_position(action="BUY", entry=1.08000, stop=None)
    snap = snapshot_account(account)
    with pytest.raises(ValueError, match="At least one of take_profit or stop_loss"):
        manage_broker_position_exit(
            account=account,
            position_id=pos.position_id,
            take_profit=None,
            candle_high=1.08150,
            candle_low=1.08010,
            ctx=BROKER_CTX,
        )
    assert_account_snapshot(account, snap)


def test_manage_broker_position_exit_uses_stored_stop_loss_only():
    # Stored SL is 1.07900; even with a candle that would hit a different
    # hypothetical SL, only stored SL/TP are evaluated.
    account, pos = broker_account_with_position(action="BUY", entry=1.08000, stop=1.07900)
    result = manage_broker_position_exit(
        account=account,
        position_id=pos.position_id,
        take_profit=1.08100,
        candle_high=1.08050,
        candle_low=1.07920,
        ctx=BROKER_CTX,
    )
    assert result is None
    assert len(account.open_positions) == 1


def test_manage_broker_position_exit_multiple_open_positions_closes_only_target():
    account = create_account(1000.0)
    p1 = open_broker_position(account, "BUY", 1.08000, Decimal("0.01"), 1.07900, EURUSDm_EXNESS_STANDARD_SPEC)
    p2 = open_broker_position(account, "SELL", 1.08100, Decimal("0.02"), 1.08200, EURUSDm_EXNESS_STANDARD_SPEC)
    p3 = open_broker_position(account, "BUY", 1.08200, Decimal("0.03"), 1.08100, EURUSDm_EXNESS_STANDARD_SPEC)
    result = manage_broker_position_exit(
        account=account,
        position_id=p2.position_id,
        take_profit=1.08000,
        candle_high=1.08150,
        candle_low=1.07950,
        ctx=BROKER_CTX,
    )
    assert result["position_id"] == p2.position_id
    assert result["pnl_money"] == Decimal("2.00")
    assert [p.position_id for p in account.open_positions] == [p1.position_id, p3.position_id]
    assert account.open_positions[0] is p1
    assert account.open_positions[1] is p3


def test_manage_broker_position_exit_rejects_legacy_or_mixed_account_before_trigger():
    account = create_account(1000.0)
    open_position(account, "BUY", 1.08000, 1000, 1.07900)
    snap = snapshot_account(account)
    with pytest.raises(ValueError, match="BROKER_LOTS_MT5 account"):
        manage_broker_position_exit(
            account=account,
            position_id=1,
            take_profit=1.08100,
            candle_high=1.08150,
            candle_low=1.08010,
            ctx=BROKER_CTX,
        )
    assert_account_snapshot(account, snap)

    mixed = Account(
        balance=1000.0,
        open_positions=[
            Position(position_id=1, action="BUY", entry_price=1.08000, quantity=1000.0, stop_loss_price=1.07900, quantity_mode=QuantityMode.LEGACY_BASE_UNITS),
            Position(position_id=2, action="BUY", entry_price=1.08100, quantity=0.01, stop_loss_price=1.08000, quantity_mode=QuantityMode.BROKER_LOTS_MT5, volume_lots=Decimal("0.01")),
        ],
        closed_positions=[],
        next_position_id=3,
        quantity_mode=QuantityMode.BROKER_LOTS_MT5,
    )
    mixed_snap = {
        "balance": mixed.balance,
        "open_ids": [p.position_id for p in mixed.open_positions],
        "closed": list(mixed.closed_positions),
        "quantity_mode": mixed.quantity_mode,
        "next_position_id": mixed.next_position_id,
    }
    with pytest.raises(ValueError, match="mixed position quantity modes|BROKER_LOTS_MT5"):
        manage_broker_position_exit(
            account=mixed,
            position_id=2,
            take_profit=1.08200,
            candle_high=1.08250,
            candle_low=1.08110,
            ctx=BROKER_CTX,
        )
    assert mixed.balance == mixed_snap["balance"]
    assert [p.position_id for p in mixed.open_positions] == mixed_snap["open_ids"]
    assert mixed.quantity_mode == mixed_snap["quantity_mode"]


def test_manage_broker_position_exit_rejects_corrupted_broker_position_before_trigger(monkeypatch):
    account, pos = broker_account_with_position(action="BUY", entry=1.08000, stop=1.07900)
    # Bypass invariant to simulate corruption.
    object.__setattr__(pos, "volume_lots", Decimal("0.02"))
    snap = snapshot_account(account)
    with pytest.raises(ValueError, match="quantity mirror does not match volume_lots|invalid broker|malformed"):
        manage_broker_position_exit(
            account=account,
            position_id=pos.position_id,
            take_profit=1.08100,
            candle_high=1.08150,
            candle_low=1.08010,
            ctx=BROKER_CTX,
        )
    # Account state should not be mutated by exit manager; corrupted position remains as-is.
    assert account.balance == snap["balance"]
    assert [p.position_id for p in account.open_positions] == snap["open_ids"]
    assert account.quantity_mode == snap["quantity_mode"]


def test_manage_broker_position_exit_rollback_on_close_failure(monkeypatch):
    account, pos = broker_account_with_position(action="BUY", entry=1.08000, stop=1.07900)
    snap = snapshot_account(account)

    original_close = close_broker_position

    def boom(*args, **kwargs):
        raise RuntimeError("close failed")

    monkeypatch.setattr("backtesting.backtest_engine.close_broker_position", boom)
    with pytest.raises(RuntimeError, match="close failed"):
        manage_broker_position_exit(
            account=account,
            position_id=pos.position_id,
            take_profit=1.08100,
            candle_high=1.08150,
            candle_low=1.08010,
            ctx=BROKER_CTX,
        )

    # Manager did not mutate; close_broker_position is mocked so we only assert
    # manager-level non-mutation here. Real close rollback is covered in account tests.
    assert_account_snapshot(account, snap)
    assert original_close is not None


def test_manage_broker_position_exit_rejects_invalid_context_or_missing_position():
    account, pos = broker_account_with_position()
    with pytest.raises(ValueError):
        manage_broker_position_exit(
            account=account,
            position_id=pos.position_id,
            take_profit=1.08100,
            candle_high=1.08150,
            candle_low=1.08010,
            ctx=MonetaryContext(mode=QuantityMode.LEGACY_BASE_UNITS),
        )

    with pytest.raises(ValueError, match="Position not found"):
        manage_broker_position_exit(
            account=account,
            position_id=999,
            take_profit=1.08100,
            candle_high=1.08150,
            candle_low=1.08010,
            ctx=BROKER_CTX,
        )


def test_manage_broker_position_exit_rejects_unset_mode_with_valid_broker_position_no_mutation():
    pos = Position(
        position_id=1,
        action="BUY",
        entry_price=1.08000,
        quantity=0.01,
        stop_loss_price=1.07900,
        quantity_mode=QuantityMode.BROKER_LOTS_MT5,
        volume_lots=Decimal("0.01"),
    )
    account = Account(
        balance=1000.0,
        open_positions=[pos],
        closed_positions=[],
        next_position_id=2,
        quantity_mode=None,
    )
    open_positions_obj = account.open_positions
    closed_positions_obj = account.closed_positions
    snap = {
        "balance": account.balance,
        "open_positions_obj": open_positions_obj,
        "open_ids": [p.position_id for p in account.open_positions],
        "closed_positions_obj": closed_positions_obj,
        "closed_contents": list(account.closed_positions),
        "quantity_mode": account.quantity_mode,
        "next_position_id": account.next_position_id,
    }

    # Would trigger TP.
    with pytest.raises(ValueError, match="BROKER_LOTS_MT5 account"):
        manage_broker_position_exit(
            account=account,
            position_id=1,
            take_profit=1.08100,
            candle_high=1.08150,
            candle_low=1.08010,
            ctx=BROKER_CTX,
        )
    assert account.balance == snap["balance"]
    assert account.open_positions is snap["open_positions_obj"]
    assert [p.position_id for p in account.open_positions] == snap["open_ids"]
    assert account.open_positions[0] is pos
    assert account.closed_positions is snap["closed_positions_obj"]
    assert account.closed_positions == snap["closed_contents"]
    assert account.quantity_mode is None
    assert account.next_position_id == snap["next_position_id"]

    # Would be no-exit.
    with pytest.raises(ValueError, match="BROKER_LOTS_MT5 account"):
        manage_broker_position_exit(
            account=account,
            position_id=1,
            take_profit=1.08100,
            candle_high=1.08080,
            candle_low=1.07920,
            ctx=BROKER_CTX,
        )
    assert account.balance == snap["balance"]
    assert account.open_positions is snap["open_positions_obj"]
    assert [p.position_id for p in account.open_positions] == snap["open_ids"]
    assert account.open_positions[0] is pos
    assert account.closed_positions is snap["closed_positions_obj"]
    assert account.closed_positions == snap["closed_contents"]
    assert account.quantity_mode is None
    assert account.next_position_id == snap["next_position_id"]


def test_manage_broker_position_exit_exact_boundaries_buy_and_sell():
    account, pos = broker_account_with_position(action="BUY", entry=1.08000, stop=1.07900)
    tp = manage_broker_position_exit(
        account=account,
        position_id=pos.position_id,
        take_profit=1.08100,
        candle_high=1.08100,
        candle_low=1.08010,
        ctx=BROKER_CTX,
    )
    assert tp["reason"] == "TAKE_PROFIT"
    assert tp["exit_price"] == 1.08100

    account, pos = broker_account_with_position(action="BUY", entry=1.08000, stop=1.07900)
    sl = manage_broker_position_exit(
        account=account,
        position_id=pos.position_id,
        take_profit=1.08100,
        candle_high=1.08050,
        candle_low=1.07900,
        ctx=BROKER_CTX,
    )
    assert sl["reason"] == "STOP_LOSS"
    assert sl["exit_price"] == 1.07900

    account, pos = broker_account_with_position(action="SELL", entry=1.08000, stop=1.08100)
    tp = manage_broker_position_exit(
        account=account,
        position_id=pos.position_id,
        take_profit=1.07900,
        candle_high=1.07990,
        candle_low=1.07900,
        ctx=BROKER_CTX,
    )
    assert tp["reason"] == "TAKE_PROFIT"
    assert tp["exit_price"] == 1.07900

    account, pos = broker_account_with_position(action="SELL", entry=1.08000, stop=1.08100)
    sl = manage_broker_position_exit(
        account=account,
        position_id=pos.position_id,
        take_profit=1.07900,
        candle_high=1.08100,
        candle_low=1.07950,
        ctx=BROKER_CTX,
    )
    assert sl["reason"] == "STOP_LOSS"
    assert sl["exit_price"] == 1.08100


def test_manage_broker_position_exit_sell_gap_through_stop_uses_configured_level_without_candle_open():
    # Backward compatibility: without candle_open, configured trigger-level fill is preserved.
    account, pos = broker_account_with_position(action="SELL", entry=1.08000, stop=1.08100)
    result = manage_broker_position_exit(
        account=account,
        position_id=pos.position_id,
        take_profit=1.07900,
        candle_high=1.08200,
        candle_low=1.08120,
        ctx=BROKER_CTX,
    )
    assert result["reason"] == "STOP_LOSS"
    assert result["exit_price"] == 1.08100
    assert result["pnl_money"] == Decimal("-1.00")


def test_check_exit_trigger_legacy_invalid_price_message_preserved():
    with pytest.raises(ValueError, match="Prices must be greater than zero"):
        check_exit_trigger("BUY", 1.08100, 0.0, 1.08150, 1.08010)


# --- Stage 3.2b.4.3b: targeted broker exit validation hardening ---


@pytest.mark.parametrize(
    "invalid_take_profit",
    [0, -1.0, True, float("nan"), float("inf"), float("-inf"), "1.08100"],
)
def test_manage_broker_position_exit_rejects_invalid_take_profit_without_mutation(invalid_take_profit):
    account, pos = broker_account_with_position(action="BUY", entry=1.08000, stop=1.07900)
    snap = snapshot_account(account)
    with pytest.raises(ValueError):
        manage_broker_position_exit(
            account=account,
            position_id=pos.position_id,
            take_profit=invalid_take_profit,
            candle_high=1.08150,
            candle_low=1.08010,
            ctx=BROKER_CTX,
        )
    assert_account_snapshot(account, snap)


@pytest.mark.parametrize(
    "candle_high,candle_low",
    [
        (0, 1.08010),
        (-1.0, 1.08010),
        (True, 1.08010),
        (float("nan"), 1.08010),
        (float("inf"), 1.08010),
        ("1.08150", 1.08010),
        (1.08150, 0),
        (1.08150, -1.0),
        (1.08150, False),
        (1.08150, float("nan")),
        (1.08150, float("-inf")),
        (1.08150, "1.08010"),
        (1.08000, 1.08010),  # candle_high < candle_low
    ],
)
def test_manage_broker_position_exit_rejects_invalid_candles_without_mutation(candle_high, candle_low):
    account, pos = broker_account_with_position(action="BUY", entry=1.08000, stop=1.07900)
    snap = snapshot_account(account)
    with pytest.raises(ValueError):
        manage_broker_position_exit(
            account=account,
            position_id=pos.position_id,
            take_profit=1.08100,
            candle_high=candle_high,
            candle_low=candle_low,
            ctx=BROKER_CTX,
        )
    assert_account_snapshot(account, snap)


@pytest.mark.parametrize("bad_stop_loss", [0.0, float("nan"), "bad"])
def test_manage_broker_position_exit_rejects_corrupted_stored_stop_loss_without_mutation(bad_stop_loss):
    account, pos = broker_account_with_position(action="BUY", entry=1.08000, stop=1.07900)
    object.__setattr__(pos, "stop_loss_price", bad_stop_loss)
    snap = snapshot_account(account)
    with pytest.raises(ValueError):
        manage_broker_position_exit(
            account=account,
            position_id=pos.position_id,
            take_profit=1.08100,
            candle_high=1.08150,  # TP-only trigger candle
            candle_low=1.08010,
            ctx=BROKER_CTX,
        )
    assert_account_snapshot(account, snap)
    if isinstance(bad_stop_loss, float) and math.isnan(bad_stop_loss):
        assert math.isnan(pos.stop_loss_price)
    else:
        assert pos.stop_loss_price == bad_stop_loss


# --- Stage 3.4.2: broker-aware gap-aware exit fills ---


def test_manage_broker_position_exit_buy_sl_adverse_gap_uses_candle_open():
    account, pos = broker_account_with_position(action="BUY", entry=1.08000, stop=1.07900)
    snap_balance = account.balance
    result = manage_broker_position_exit(
        account=account,
        position_id=pos.position_id,
        take_profit=1.08100,
        candle_high=1.07880,
        candle_low=1.07800,
        ctx=BROKER_CTX,
        candle_open=1.07850,
    )
    assert result["reason"] == "STOP_LOSS"
    assert result["exit_price"] == 1.07850
    assert result["pnl_money"] == Decimal("-1.50")
    assert account.balance == pytest.approx(snap_balance - 1.5)
    rec = account.closed_positions[0]
    assert rec["exit_price"] == 1.07850
    assert rec["pnl_money"] == Decimal("-1.50")
    assert rec["quantity_mode"] == "BROKER_LOTS_MT5"
    assert rec["volume_lots"] == Decimal("0.01")


def test_manage_broker_position_exit_sell_sl_adverse_gap_spread_aware_uses_bid_open():
    account = create_account(1000.0)
    pos = open_broker_position(
        account=account,
        action="SELL",
        entry_price=Decimal("1.08000"),
        volume_lots=Decimal("0.01"),
        stop_loss_price=1.08100,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
        reference_entry_bid=Decimal("1.08000"),
        spread_at_entry=Decimal("0.00020"),
    )
    result = manage_broker_position_exit(
        account=account,
        position_id=pos.position_id,
        take_profit=1.07900,
        candle_high=1.08200,
        candle_low=1.08120,
        ctx=BROKER_CTX,
        candle_open=1.08150,
    )
    assert result["reason"] == "STOP_LOSS"
    assert result["exit_price"] == 1.08150
    expected_pnl = (Decimal("1.08000") - Decimal("1.08170")) * Decimal("0.01") * Decimal("100000")
    assert result["pnl_money"] == expected_pnl
    assert result["pnl_money"] == Decimal("-1.70")
    assert account.balance == pytest.approx(998.30)
    rec = account.closed_positions[0]
    assert rec["exit_price"] == 1.08150
    assert rec["pnl_money"] == Decimal("-1.70")


def test_manage_broker_position_exit_buy_tp_favorable_gap_spread_aware():
    account = create_account(1000.0)
    pos = open_broker_position(
        account=account,
        action="BUY",
        entry_price=Decimal("1.08020"),
        volume_lots=Decimal("0.01"),
        stop_loss_price=1.07900,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
        reference_entry_bid=Decimal("1.08000"),
        spread_at_entry=Decimal("0.00020"),
    )
    result = manage_broker_position_exit(
        account=account,
        position_id=pos.position_id,
        take_profit=1.08100,
        candle_high=1.08160,
        candle_low=1.08120,
        ctx=BROKER_CTX,
        candle_open=1.08150,
    )
    assert result["reason"] == "TAKE_PROFIT"
    assert result["exit_price"] == 1.08150
    expected_pnl = (Decimal("1.08150") - Decimal("1.08020")) * Decimal("0.01") * Decimal("100000")
    assert result["pnl_money"] == expected_pnl
    assert result["pnl_money"] == Decimal("1.30")
    assert account.balance == pytest.approx(1001.30)


def test_manage_broker_position_exit_sell_tp_favorable_gap_spread_aware():
    account = create_account(1000.0)
    pos = open_broker_position(
        account=account,
        action="SELL",
        entry_price=Decimal("1.08100"),
        volume_lots=Decimal("0.01"),
        stop_loss_price=1.08200,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
        reference_entry_bid=Decimal("1.08100"),
        spread_at_entry=Decimal("0.00020"),
    )
    result = manage_broker_position_exit(
        account=account,
        position_id=pos.position_id,
        take_profit=1.08000,
        candle_high=1.07980,
        candle_low=1.07940,
        ctx=BROKER_CTX,
        candle_open=1.07950,
    )
    assert result["reason"] == "TAKE_PROFIT"
    assert result["exit_price"] == 1.07950
    expected_pnl = (Decimal("1.08100") - Decimal("1.07970")) * Decimal("0.01") * Decimal("100000")
    assert result["pnl_money"] == expected_pnl
    assert result["pnl_money"] == Decimal("1.30")
    assert account.balance == pytest.approx(1001.30)


@pytest.mark.parametrize(
    "action,entry,stop,tp,high,low,open_price,expected_reason,expected_price,expected_pnl",
    [
        ("BUY", 1.08000, 1.07900, 1.08100, 1.08050, 1.07890, 1.07950, "STOP_LOSS", 1.07900, Decimal("-1.00")),
        ("SELL", 1.08000, 1.08100, 1.07900, 1.08110, 1.07950, 1.08050, "STOP_LOSS", 1.08100, Decimal("-1.00")),
        ("BUY", 1.08000, 1.07900, 1.08100, 1.08110, 1.08010, 1.08050, "TAKE_PROFIT", 1.08100, Decimal("1.00")),
        ("SELL", 1.08000, 1.08100, 1.07900, 1.07990, 1.07890, 1.08050, "TAKE_PROFIT", 1.07900, Decimal("1.00")),
    ],
)
def test_manage_broker_position_exit_no_gap_with_candle_open_unchanged(
    action, entry, stop, tp, high, low, open_price, expected_reason, expected_price, expected_pnl
):
    account, pos = broker_account_with_position(action=action, entry=entry, stop=stop)
    result = manage_broker_position_exit(
        account=account,
        position_id=pos.position_id,
        take_profit=tp,
        candle_high=high,
        candle_low=low,
        ctx=BROKER_CTX,
        candle_open=open_price,
    )
    assert result["reason"] == expected_reason
    assert result["exit_price"] == expected_price
    assert result["pnl_money"] == expected_pnl


@pytest.mark.parametrize(
    "action,entry,stop,tp,high,low,open_price,reason,expected",
    [
        ("BUY", 1.08000, 1.07900, 1.08100, 1.08050, 1.07850, 1.07900, "STOP_LOSS", 1.07900),
        ("SELL", 1.08000, 1.08100, 1.07900, 1.08150, 1.08050, 1.08100, "STOP_LOSS", 1.08100),
        ("BUY", 1.08000, 1.07900, 1.08100, 1.08150, 1.08050, 1.08100, "TAKE_PROFIT", 1.08100),
        ("SELL", 1.08000, 1.08100, 1.07900, 1.07950, 1.07850, 1.07900, "TAKE_PROFIT", 1.07900),
    ],
)
def test_manage_broker_position_exit_exact_open_at_trigger_boundary(
    action, entry, stop, tp, high, low, open_price, reason, expected
):
    account, pos = broker_account_with_position(action=action, entry=entry, stop=stop)
    result = manage_broker_position_exit(
        account=account,
        position_id=pos.position_id,
        take_profit=tp,
        candle_high=high,
        candle_low=low,
        ctx=BROKER_CTX,
        candle_open=open_price,
    )
    assert result["reason"] == reason
    assert result["exit_price"] == expected


def test_manage_broker_position_exit_both_touched_sl_first_then_gap_fill():
    account, pos = broker_account_with_position(action="BUY", entry=1.08000, stop=1.07900)
    result = manage_broker_position_exit(
        account=account,
        position_id=pos.position_id,
        take_profit=1.08100,
        candle_high=1.08150,
        candle_low=1.07850,
        ctx=BROKER_CTX,
        candle_open=1.07880,  # gapped below SL, above low; TP also touched
    )
    assert result["reason"] == "STOP_LOSS"
    assert result["exit_price"] == 1.07880
    assert result["pnl_money"] == Decimal("-1.20")


def test_manage_broker_position_exit_sell_sl_gap_no_double_spread_counting():
    account = create_account(1000.0)
    pos = open_broker_position(
        account=account,
        action="SELL",
        entry_price=Decimal("1.08000"),
        volume_lots=Decimal("0.01"),
        stop_loss_price=1.08100,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
        reference_entry_bid=Decimal("1.08000"),
        spread_at_entry=Decimal("0.00020"),
    )
    result = manage_broker_position_exit(
        account=account,
        position_id=pos.position_id,
        take_profit=1.07900,
        candle_high=1.08200,
        candle_low=1.08120,
        ctx=BROKER_CTX,
        candle_open=1.08150,
    )
    # Effective exit ASK = 1.08150 + 0.00020 = 1.08170 (once)
    assert result["pnl_money"] == Decimal("-1.70")
    # Would be -1.90 if spread were double-counted at exit.
    assert result["pnl_money"] != Decimal("-1.90")


def test_manage_broker_position_exit_no_spread_gap_fill_uses_no_spread_path():
    account, pos = broker_account_with_position(action="BUY", entry=1.08000, stop=1.07900)
    # no spread metadata on position created by broker_account_with_position
    assert pos.reference_entry_bid is None and pos.spread_at_entry is None
    result = manage_broker_position_exit(
        account=account,
        position_id=pos.position_id,
        take_profit=1.08100,
        candle_high=1.07880,
        candle_low=1.07800,
        ctx=BROKER_CTX,
        candle_open=1.07850,
    )
    assert result["exit_price"] == 1.07850
    assert result["pnl_money"] == Decimal("-1.50")


@pytest.mark.parametrize("bad_open", [0, -1.0, True, float("nan"), float("inf"), float("-inf"), "1.07850"])
def test_manage_broker_position_exit_rejects_invalid_candle_open_without_mutation(bad_open):
    account, pos = broker_account_with_position(action="BUY", entry=1.08000, stop=1.07900)
    snap = snapshot_account(account)
    with pytest.raises(ValueError, match="Candle open must be a finite number greater than zero"):
        manage_broker_position_exit(
            account=account,
            position_id=pos.position_id,
            take_profit=1.08100,
            candle_high=1.07880,
            candle_low=1.07800,
            ctx=BROKER_CTX,
            candle_open=bad_open,
        )
    assert_account_snapshot(account, snap)


def test_manage_broker_position_exit_preserves_exact_decimal_candle_open():
    account, pos = broker_account_with_position(action="BUY", entry=1.08000, stop=1.07900)
    open_dec = Decimal("1.0785000000000000001")
    result = manage_broker_position_exit(
        account=account,
        position_id=pos.position_id,
        take_profit=1.08100,
        candle_high=1.07880,
        candle_low=1.07800,
        ctx=BROKER_CTX,
        candle_open=open_dec,
    )
    assert result["reason"] == "STOP_LOSS"
    assert result["exit_price"] == open_dec
    assert isinstance(result["exit_price"], Decimal)
    rec = account.closed_positions[0]
    assert rec["exit_price"] == open_dec
    expected_pnl = (open_dec - Decimal("1.08000")) * Decimal("0.01") * Decimal("100000")
    assert result["pnl_money"] == expected_pnl


def test_check_exit_trigger_gap_aware_additive_optional_param():
    # Without candle_open, unchanged.
    assert check_exit_trigger("BUY", 1.08100, 1.07900, 1.07880, 1.07800) == {
        "exit_price": 1.07900, "reason": "STOP_LOSS"
    }
    # With candle_open, gap-aware fill applies.
    assert check_exit_trigger("BUY", 1.08100, 1.07900, 1.07880, 1.07800, candle_open=1.07850) == {
        "exit_price": 1.07850, "reason": "STOP_LOSS"
    }


def test_manage_position_exit_gap_aware_additive_optional_param():
    account = create_account(10.00)
    position = open_position(account=account, action="BUY", entry_price=1.08000, quantity=1000, stop_loss_price=1.07900)
    result = manage_position_exit(
        account=account,
        position_id=position.position_id,
        take_profit=1.08100,
        stop_loss=1.07900,
        candle_high=1.07880,
        candle_low=1.07800,
        candle_open=1.07850,
    )
    assert result["reason"] == "STOP_LOSS"
    assert result["exit_price"] == 1.07850
    assert result["pnl"] == pytest.approx(-1.5)
