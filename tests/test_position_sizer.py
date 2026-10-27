import pytest
import math

from portfolio.account_manager import Position
from risk.position_sizer import calculate_position_size


def test_calculates_quantity_from_individual_trade_risk():
    # A $10 balance permits $0.05 risk per trade at the configured 0.5%.
    quantity = calculate_position_size(
        entry_price=1.0800,
        stop_loss_price=1.0790,
        account_balance=10.00,
    )

    # $0.05 permitted risk / 0.0010 stop distance = 50 units.
    assert quantity == pytest.approx(50.0)


def test_respects_remaining_total_open_risk():
    # This existing position has $0.07 of planned risk.
    existing_position = Position(
        position_id=1,
        action="BUY",
        entry_price=1.0800,
        quantity=70,
        stop_loss_price=1.0790,
    )

    quantity = calculate_position_size(
        entry_price=1.0800,
        stop_loss_price=1.0790,
        account_balance=10.00,
        open_positions=[existing_position],
    )

    # The total open-risk limit is $0.10.
    # Only $0.03 remains, allowing a maximum quantity of 30.
    assert quantity == pytest.approx(30.0)


def test_returns_zero_when_no_total_open_risk_budget_remains():
    existing_position = Position(
        position_id=1,
        action="BUY",
        entry_price=1.0800,
        quantity=100,
        stop_loss_price=1.0790,
    )

    quantity = calculate_position_size(
        entry_price=1.0800,
        stop_loss_price=1.0790,
        account_balance=10.00,
        open_positions=[existing_position],
    )

    assert quantity == 0.0


@pytest.mark.parametrize(
    ("entry_price", "stop_loss_price", "account_balance"),
    [
        (0, 1.0790, 10.00),
        (1.0800, 0, 10.00),
        (1.0800, 1.0800, 10.00),
        (1.0800, 1.0790, 0),
        (1.0800, 1.0790, -10.00),
    ],
)
def test_rejects_invalid_inputs(
    entry_price,
    stop_loss_price,
    account_balance,
):
    with pytest.raises(ValueError):
        calculate_position_size(
            entry_price=entry_price,
            stop_loss_price=stop_loss_price,
            account_balance=account_balance,
        )


def test_rejects_existing_position_without_stop_loss():
    existing_position = Position(
        position_id=1,
        action="BUY",
        entry_price=1.0800,
        quantity=10,
        stop_loss_price=None,
    )

    with pytest.raises(ValueError, match="no recorded stop-loss"):
        calculate_position_size(
            entry_price=1.0800,
            stop_loss_price=1.0790,
            account_balance=10.00,
            open_positions=[existing_position],
        )

@pytest.mark.parametrize(
    "invalid_value",
    [
        math.nan,
        math.inf,
        -math.inf,
    ],
)
@pytest.mark.parametrize(
    "parameter",
    [
        "entry_price",
        "stop_loss_price",
        "account_balance",
    ],
)
def test_rejects_non_finite_inputs(invalid_value, parameter):
    # Start with valid inputs, then replace one value with an invalid one.
    inputs = {
        "entry_price": 1.0800,
        "stop_loss_price": 1.0790,
        "account_balance": 10.00,
    }
    inputs[parameter] = invalid_value

    with pytest.raises(ValueError):
        calculate_position_size(**inputs)
