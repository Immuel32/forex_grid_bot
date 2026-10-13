import pytest

from execution.order_manager import (
    place_simulated_order,
    simulated_orders,
)
from portfolio.account_manager import create_account


@pytest.fixture(autouse=True)
def clear_simulated_orders():
    """Keep each test independent of previous orders."""
    simulated_orders.clear()


def test_accept_valid_buy_order():
    account = create_account(10.00)

    order = place_simulated_order(
        action="BUY",
        price=1.07900,
        quantity=1000,
        daily_loss=0.02,
        estimated_trade_risk=0.03,
        account=account,
    )

    assert order["action"] == "BUY"
    assert order["status"] == "SIMULATED"
    assert order["position_id"] == 1
    assert len(account.open_positions) == 1
    assert account.open_positions[0].action == "BUY"


def test_accept_valid_sell_order():
    account = create_account(10.00)

    order = place_simulated_order(
        action="SELL",
        price=1.08000,
        quantity=1000,
        daily_loss=0.02,
        estimated_trade_risk=0.03,
        account=account,
    )

    assert order["action"] == "SELL"
    assert order["status"] == "SIMULATED"
    assert account.open_positions[0].action == "SELL"


def test_reject_order_when_daily_loss_limit_reached():
    account = create_account(10.00)

    order = place_simulated_order(
        action="BUY",
        price=1.07900,
        quantity=1000,
        daily_loss=0.10,
        estimated_trade_risk=0.02,
        account=account,
    )

    assert order["status"] == "REJECTED"
    assert order["position_id"] is None
    assert account.open_positions == []


def test_reject_order_when_trade_risk_is_too_high():
    account = create_account(10.00)

    order = place_simulated_order(
        action="BUY",
        price=1.07900,
        quantity=1000,
        daily_loss=0.02,
        estimated_trade_risk=0.06,
        account=account,
    )

    assert order["status"] == "REJECTED"
    assert account.open_positions == []


def test_reject_invalid_action():
    account = create_account(10.00)

    with pytest.raises(ValueError):
        place_simulated_order(
            action="HOLD",
            price=1.07900,
            quantity=1000,
            daily_loss=0.02,
            estimated_trade_risk=0.03,
            account=account,
        )


def test_reject_invalid_price():
    account = create_account(10.00)

    with pytest.raises(ValueError):
        place_simulated_order(
            action="BUY",
            price=0,
            quantity=1000,
            daily_loss=0.02,
            estimated_trade_risk=0.03,
            account=account,
        )


def test_reject_invalid_quantity():
    account = create_account(10.00)

    with pytest.raises(ValueError):
        place_simulated_order(
            action="BUY",
            price=1.07900,
            quantity=0,
            daily_loss=0.02,
            estimated_trade_risk=0.03,
            account=account,
        )


def test_record_order_timestamp():
    account = create_account(10.00)

    order = place_simulated_order(
        action="BUY",
        price=1.07900,
        quantity=1000,
        daily_loss=0.02,
        estimated_trade_risk=0.03,
        account=account,
    )

    assert order["timestamp"].endswith("+00:00")