import pytest

from execution.order_manager import (
    place_simulated_order,
    simulated_orders,
)


@pytest.fixture(autouse=True)
def clear_simulated_orders():
    """Keep each test independent of previously recorded orders."""
    simulated_orders.clear()


def test_accept_valid_buy_order():
    order = place_simulated_order(
        action="BUY",
        price=1.07900,
        daily_loss=0.02,
        estimated_trade_risk=0.03,
    )

    assert order["action"] == "BUY"
    assert order["status"] == "SIMULATED"
    assert order["price"] == 1.07900
    assert len(simulated_orders) == 1


def test_accept_valid_sell_order():
    order = place_simulated_order(
        action="SELL",
        price=1.08000,
        daily_loss=0.02,
        estimated_trade_risk=0.03,
    )

    assert order["action"] == "SELL"
    assert order["status"] == "SIMULATED"


def test_reject_order_when_daily_loss_limit_reached():
    order = place_simulated_order(
        action="BUY",
        price=1.07900,
        daily_loss=0.10,
        estimated_trade_risk=0.02,
    )

    assert order["status"] == "REJECTED"


def test_reject_order_when_trade_risk_is_too_high():
    order = place_simulated_order(
        action="BUY",
        price=1.07900,
        daily_loss=0.02,
        estimated_trade_risk=0.06,
    )

    assert order["status"] == "REJECTED"


def test_reject_invalid_action():
    with pytest.raises(ValueError):
        place_simulated_order(
            action="HOLD",
            price=1.07900,
            daily_loss=0.02,
            estimated_trade_risk=0.03,
        )


def test_reject_invalid_price():
    with pytest.raises(ValueError):
        place_simulated_order(
            action="BUY",
            price=0,
            daily_loss=0.02,
            estimated_trade_risk=0.03,
        )


def test_record_order_timestamp():
    order = place_simulated_order(
        action="BUY",
        price=1.07900,
        daily_loss=0.02,
        estimated_trade_risk=0.03,
    )

    assert order["timestamp"].endswith("+00:00")