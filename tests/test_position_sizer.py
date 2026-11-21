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


def test_size_constrained_by_remaining_daily_risk_allowance():
    # Per-trade and total-open-risk allow 50 units ($0.05 at 10-pip stop),
    # but remaining daily budget is only $0.03.
    quantity = calculate_position_size(
        entry_price=1.0800,
        stop_loss_price=1.0790,
        account_balance=10.00,
        open_positions=[],
        daily_loss=0.07,
        starting_balance=10.00,
    )

    assert quantity == pytest.approx(30.0)


def test_size_constrained_by_minimum_of_all_allowances():
    existing_position = Position(
        position_id=1,
        action="BUY",
        entry_price=1.0800,
        quantity=40,
        stop_loss_price=1.0790,  # $0.04 open risk
    )

    # Per-trade allows $0.05, total-open-risk remaining $0.06, daily remaining
    # $0.10 - 0.01 - 0.04 = $0.05 -> constrained by per-trade/total/daily interplay.
    quantity = calculate_position_size(
        entry_price=1.0810,
        stop_loss_price=1.0800,
        account_balance=10.00,
        open_positions=[existing_position],
        daily_loss=0.01,
        starting_balance=10.00,
    )

    assert quantity == pytest.approx(50.0)


def test_returns_zero_when_remaining_daily_budget_exhausted():
    quantity = calculate_position_size(
        entry_price=1.0800,
        stop_loss_price=1.0790,
        account_balance=10.00,
        open_positions=[],
        daily_loss=0.10,
        starting_balance=10.00,
    )

    assert quantity == 0.0


def test_returns_zero_when_daily_budget_cannot_support_positive_quantity():
    existing_position = Position(
        position_id=1,
        action="BUY",
        entry_price=1.0800,
        quantity=80,
        stop_loss_price=1.0790,  # $0.08 open risk
    )

    # Remaining daily budget = 0.10 - 0.02 - 0.08 = 0.00
    quantity = calculate_position_size(
        entry_price=1.0810,
        stop_loss_price=1.0800,
        account_balance=10.00,
        open_positions=[existing_position],
        daily_loss=0.02,
        starting_balance=10.00,
    )

    assert quantity == 0.0


def test_existing_sizing_preserved_when_daily_allowance_sufficient():
    # Ample daily allowance should not change existing sizing behavior.
    quantity = calculate_position_size(
        entry_price=1.0800,
        stop_loss_price=1.0790,
        account_balance=10.00,
        open_positions=[],
        daily_loss=0.0,
        starting_balance=10.00,
    )

    assert quantity == pytest.approx(50.0)


@pytest.mark.parametrize(
    "invalid_value",
    [float("nan"), float("inf"), float("-inf"), -1],
)
def test_rejects_non_finite_or_negative_daily_loss(invalid_value):
    with pytest.raises(ValueError):
        calculate_position_size(
            entry_price=1.0800,
            stop_loss_price=1.0790,
            account_balance=10.00,
            open_positions=[],
            daily_loss=invalid_value,
            starting_balance=10.00,
        )


@pytest.mark.parametrize(
    "invalid_value",
    [float("nan"), float("inf"), float("-inf"), 0, -1],
)
def test_rejects_invalid_starting_balance(invalid_value):
    with pytest.raises(ValueError):
        calculate_position_size(
            entry_price=1.0800,
            stop_loss_price=1.0790,
            account_balance=10.00,
            open_positions=[],
            daily_loss=0.0,
            starting_balance=invalid_value,
        )


def test_calculated_size_cannot_exceed_permitted_monetary_risk_budget():
    # Case prone to floating-point division rounding: quantity*stop_distance must
    # not exceed nominal permitted risk (min of per-trade, total-open, daily).
    entry_price = 1.0
    stop_loss_price = 0.7  # stop distance 0.3
    # per-trade 0.5% of $10 = $0.05, total-open $0.10, daily remaining $0.10
    quantity = calculate_position_size(
        entry_price=entry_price,
        stop_loss_price=stop_loss_price,
        account_balance=10.00,
        open_positions=[],
        daily_loss=0.0,
        starting_balance=10.00,
    )

    permitted_risk = 0.05
    assert abs(entry_price - stop_loss_price) * quantity <= permitted_risk + 0.0


def test_calculated_size_respects_remaining_daily_budget_without_rounding_overshoot():
    account_positions = [
        Position(
            position_id=1,
            action="BUY",
            entry_price=1.0800,
            quantity=30,
            stop_loss_price=1.0790,  # $0.03 open risk
        )
    ]
    entry_price = 1.0
    stop_loss_price = 0.7  # stop distance 0.3
    # remaining daily = 0.10 - 0.02 - 0.03 = 0.05 (also equals per-trade here)
    quantity = calculate_position_size(
        entry_price=entry_price,
        stop_loss_price=stop_loss_price,
        account_balance=20.00,  # per-trade/open caps ample
        open_positions=account_positions,
        daily_loss=0.02,
        starting_balance=10.00,
    )

    permitted_risk = 0.05
    assert abs(entry_price - stop_loss_price) * quantity <= permitted_risk + 0.0


def test_risk_bases_documented_daily_vs_account_balance():
    # Daily budget derived from starting_balance can be the binding constraint even
    # when account_balance-based per-trade/open-risk limits are larger.
    quantity = calculate_position_size(
        entry_price=1.0800,
        stop_loss_price=1.0790,
        account_balance=50.00,   # per-trade $0.25, total-open $0.50
        open_positions=[],
        daily_loss=0.04,
        starting_balance=5.00,   # daily max $0.05, remaining $0.01
    )

    assert quantity == pytest.approx(10.0)
    assert abs(1.0800 - 1.0790) * quantity <= 0.01 + 0.0


# --- Stage 3.2b.2.1b: quantity-mode boundary guards ---

from decimal import Decimal

from config.quantity import QuantityMode
from portfolio.account_manager import Position as PositionModel


def make_legacy_position(**overrides):
    data = dict(
        position_id=1,
        action="BUY",
        entry_price=1.08000,
        quantity=20.0,
        stop_loss_price=1.07900,
        quantity_mode=QuantityMode.LEGACY_BASE_UNITS,
        volume_lots=None,
    )
    data.update(overrides)
    return PositionModel(**data)


def make_broker_position(**overrides):
    data = dict(
        position_id=1,
        action="BUY",
        entry_price=1.08000,
        quantity=float(Decimal("0.01")),
        stop_loss_price=1.07900,
        quantity_mode=QuantityMode.BROKER_LOTS_MT5,
        volume_lots=Decimal("0.01"),
    )
    data.update(overrides)
    return PositionModel(**data)


def test_legacy_sizing_rejects_broker_mode_position():
    broker_pos = make_broker_position()
    with pytest.raises(ValueError, match="LEGACY_BASE_UNITS"):
        calculate_position_size(
            entry_price=1.0810,
            stop_loss_price=1.0800,
            account_balance=10.00,
            open_positions=[broker_pos],
            daily_loss=0.0,
            starting_balance=10.00,
        )


def test_legacy_sizing_rejects_malformed_broker_position_corrupted_by_setattr():
    pos = make_legacy_position()
    # Corrupt into an impossible mixed state after construction.
    object.__setattr__(pos, "quantity_mode", QuantityMode.BROKER_LOTS_MT5)
    with pytest.raises(ValueError):
        calculate_position_size(
            entry_price=1.0810,
            stop_loss_price=1.0800,
            account_balance=10.00,
            open_positions=[pos],
            daily_loss=0.0,
            starting_balance=10.00,
        )


# --- Stage 3.2b.2.1d: mixed-mode list coverage ---


def test_legacy_sizing_rejects_mixed_modes_regardless_of_order():
    legacy = make_legacy_position(position_id=1)
    broker = make_broker_position(position_id=2)
    with pytest.raises(ValueError, match="LEGACY_BASE_UNITS"):
        calculate_position_size(1.0810, 1.0800, 10.0, [legacy, broker], 0.0, 10.0)
    with pytest.raises(ValueError, match="LEGACY_BASE_UNITS"):
        calculate_position_size(1.0810, 1.0800, 10.0, [broker, legacy], 0.0, 10.0)
