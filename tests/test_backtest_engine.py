from decimal import Decimal

import pytest

from backtesting.backtest_engine import (
    calculate_exit_prices,
    check_exit_trigger,
    manage_position_exit,
)
from config.instrument import EURUSD_SPEC, InstrumentSpec
from portfolio.account_manager import create_account, open_position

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
