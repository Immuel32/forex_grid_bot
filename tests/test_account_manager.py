import pytest

from portfolio.account_manager import (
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


def test_reject_closing_unknown_position():
    account = create_account(10.00)

    with pytest.raises(ValueError):
        close_position(account, 999, 1.08000)