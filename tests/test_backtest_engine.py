import pytest

from backtesting.backtest_engine import (
    calculate_exit_prices,
    check_exit_trigger,
    manage_position_exit,
)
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