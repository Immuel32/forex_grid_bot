import pytest

from risk.risk_manager import (
    calculate_max_daily_loss,
    calculate_max_trade_risk,
    calculate_trade_risk,
    calculate_open_risk,
    can_open_trade,
)

from portfolio.account_manager import create_account, open_position


def test_calculate_max_daily_loss():
    assert calculate_max_daily_loss() == pytest.approx(0.10)


def test_calculate_max_trade_risk():
    assert calculate_max_trade_risk() == pytest.approx(0.05)


def test_calculate_trade_risk():
    # A 10-pip movement on 1,000 EUR represents approximately $1.
    assert calculate_trade_risk(1.08000, 1.07900, 1000) == pytest.approx(1.00)


def test_allow_trade_within_limits():
    # A 0.00005 price movement on 1,000 EUR risks approximately $0.05.
    assert can_open_trade(
        daily_loss=0.02,
        entry_price=1.08000,
        stop_loss_price=1.07995,
        quantity=1000,
    ) is True


def test_reject_trade_when_daily_limit_reached():
    assert can_open_trade(
        daily_loss=0.10,
        entry_price=1.08000,
        stop_loss_price=1.07995,
        quantity=1000,
    ) is False


def test_reject_trade_when_risk_exceeds_limit():
    assert can_open_trade(
        daily_loss=0.02,
        entry_price=1.08000,
        stop_loss_price=1.07900,
        quantity=1000,
    ) is False


def test_reject_negative_daily_loss():
    with pytest.raises(ValueError):
        can_open_trade(
            daily_loss=-0.01,
            entry_price=1.08000,
            stop_loss_price=1.07995,
            quantity=1000,
        )


@pytest.mark.parametrize(
    "entry_price, stop_loss_price, quantity",
    [
        (0, 1.07900, 1000),
        (1.08000, 0, 1000),
        (1.08000, 1.07900, 0),
        (1.08000, 1.07900, -1000),
    ],
)
def test_reject_invalid_trade_details(
    entry_price,
    stop_loss_price,
    quantity,
):
    with pytest.raises(ValueError):
        calculate_trade_risk(entry_price, stop_loss_price, quantity)


def test_reject_zero_starting_balance():
    with pytest.raises(ValueError):
        calculate_max_daily_loss(0)


def test_reject_zero_account_balance():
    with pytest.raises(ValueError):
        calculate_max_trade_risk(0)
def test_calculate_open_risk():
    account = create_account()

    # First position risks $0.02.
    open_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        quantity=20,
        stop_loss_price=1.07900,
    )

    # Second position risks $0.03.
    open_position(
        account=account,
        action="SELL",
        entry_price=1.08000,
        quantity=30,
        stop_loss_price=1.08100,
    )

    # Combined open risk should be $0.05.
    assert calculate_open_risk(account.open_positions) == pytest.approx(0.05)


def test_calculate_open_risk_rejects_missing_stop_loss():
    account = create_account()

    # A position without a recorded stop-loss has unknown risk.
    open_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        quantity=20,
    )

    with pytest.raises(ValueError, match="no recorded stop-loss"):
        calculate_open_risk(account.open_positions)


def test_allow_trade_when_combined_risk_is_within_limit():
    account = create_account()

    # Existing position risks $0.04.
    open_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        quantity=40,
        stop_loss_price=1.07900,
    )

    # Proposed trade risks $0.04, making total risk $0.08.
    assert can_open_trade(
        daily_loss=0.02,
        entry_price=1.08000,
        stop_loss_price=1.07900,
        quantity=40,
        account_balance=account.balance,
        open_positions=account.open_positions,
    ) is True


def test_reject_trade_when_combined_risk_exceeds_limit():
    account = create_account()

    # Existing position risks $0.08.
    open_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        quantity=80,
        stop_loss_price=1.07900,
    )

    # Proposed trade risks $0.03. Combined risk would be $0.11.
    # This exceeds the account's $0.10 combined-risk limit.
    assert can_open_trade(
        daily_loss=0.02,
        entry_price=1.08000,
        stop_loss_price=1.07900,
        quantity=30,
        account_balance=account.balance,
        open_positions=account.open_positions,
    ) is False
