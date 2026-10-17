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
        quantity=50,
        daily_loss=0.02,
        account=account,
    )

    assert order["action"] == "BUY"
    assert order["status"] == "SIMULATED"
    assert order["position_id"] == 1
    assert order["stop_loss"] == pytest.approx(1.07800)
    assert len(account.open_positions) == 1
    assert account.open_positions[0].action == "BUY"


def test_accept_valid_sell_order():
    account = create_account(10.00)

    order = place_simulated_order(
        action="SELL",
        price=1.08000,
        quantity=50,
        daily_loss=0.02,
        account=account,
    )

    assert order["action"] == "SELL"
    assert order["status"] == "SIMULATED"
    assert order["stop_loss"] == pytest.approx(1.08100)
    assert account.open_positions[0].action == "SELL"


def test_reject_order_when_daily_loss_limit_reached():
    account = create_account(10.00)

    order = place_simulated_order(
        action="BUY",
        price=1.07900,
        quantity=50,
        daily_loss=0.10,
        account=account,
    )

    assert order["status"] == "REJECTED"
    assert order["position_id"] is None
    assert account.open_positions == []


def test_reject_order_when_trade_risk_is_too_high():
    account = create_account(10.00)

    # A 1,000 EUR position risks approximately $1 with a 10-pip stop.
    order = place_simulated_order(
        action="BUY",
        price=1.07900,
        quantity=1000,
        daily_loss=0.02,
        account=account,
    )

    assert order["status"] == "REJECTED"
    assert order["position_id"] is None
    assert account.open_positions == []


def test_reject_invalid_action():
    account = create_account(10.00)

    with pytest.raises(ValueError):
        place_simulated_order(
            action="HOLD",
            price=1.07900,
            quantity=50,
            daily_loss=0.02,
            account=account,
        )


def test_reject_invalid_price():
    account = create_account(10.00)

    with pytest.raises(ValueError):
        place_simulated_order(
            action="BUY",
            price=0,
            quantity=50,
            daily_loss=0.02,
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
            account=account,
        )


def test_record_order_timestamp():
    account = create_account(10.00)

    order = place_simulated_order(
        action="BUY",
        price=1.07900,
        quantity=50,
        daily_loss=0.02,
        account=account,
    )

    assert order["timestamp"].endswith("+00:00")

def test_reject_order_when_combined_risk_exceeds_limit():
    account = create_account(10.00)

    # Open an existing position with $0.08 planned risk.
    from portfolio.account_manager import open_position

    open_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        quantity=80,
        stop_loss_price=1.07900,
    )

    # The new order risks $0.03, making combined risk $0.11.
    order = place_simulated_order(
        action="BUY",
        price=1.08000,
        quantity=30,
        daily_loss=0.02,
        account=account,
    )

    # The $0.10 combined-risk limit must prevent this order.
    assert order["status"] == "REJECTED"
    assert order["position_id"] is None

    # The rejected order must not create another position.
    assert len(account.open_positions) == 1


def test_accept_order_when_combined_risk_stays_within_limit():
    account = create_account(10.00)

    from portfolio.account_manager import open_position

    # Existing position risks $0.04.
    open_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        quantity=40,
        stop_loss_price=1.07900,
    )

    # New order risks $0.04. Combined risk is $0.08.
    order = place_simulated_order(
        action="BUY",
        price=1.08000,
        quantity=40,
        daily_loss=0.02,
        account=account,
    )

    assert order["status"] == "SIMULATED"
    assert order["position_id"] is not None
    assert len(account.open_positions) == 2