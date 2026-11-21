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
    "invalid_value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_calculate_trade_risk_rejects_non_finite_entry_price(invalid_value):
    with pytest.raises(ValueError):
        calculate_trade_risk(invalid_value, 1.07900, 1000)


@pytest.mark.parametrize(
    "invalid_value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_calculate_trade_risk_rejects_non_finite_stop_loss_price(invalid_value):
    with pytest.raises(ValueError):
        calculate_trade_risk(1.08000, invalid_value, 1000)


@pytest.mark.parametrize(
    "invalid_value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_calculate_trade_risk_rejects_non_finite_quantity(invalid_value):
    with pytest.raises(ValueError):
        calculate_trade_risk(1.08000, 1.07900, invalid_value)


@pytest.mark.parametrize(
    "invalid_value",
    [float("nan"), float("inf"), float("-inf")],
)
@pytest.mark.parametrize(
    "field",
    ["entry_price", "stop_loss_price", "quantity"],
)
def test_can_open_trade_fails_safely_for_invalid_trade_risk_inputs(
    invalid_value, field
):
    kwargs = {
        "daily_loss": 0.02,
        "entry_price": 1.08000,
        "stop_loss_price": 1.07995,
        "quantity": 1000,
    }
    kwargs[field] = invalid_value
    with pytest.raises(ValueError):
        can_open_trade(**kwargs)


@pytest.mark.parametrize(
    "invalid_value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_can_open_trade_rejects_non_finite_daily_loss(invalid_value):
    with pytest.raises(ValueError):
        can_open_trade(
            daily_loss=invalid_value,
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


def test_calculate_remaining_daily_budget_normal_conditions():
    from risk.risk_manager import calculate_remaining_daily_budget

    account = create_account()
    open_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        quantity=30,
        stop_loss_price=1.07900,  # $0.03 open risk
    )

    # max daily $0.10 - realized $0.02 - open risk $0.03 = $0.05
    assert calculate_remaining_daily_budget(
        realized_daily_loss=0.02,
        open_positions=account.open_positions,
        starting_balance=10.00,
    ) == pytest.approx(0.05)


def test_calculate_remaining_daily_budget_at_maximum():
    from risk.risk_manager import calculate_remaining_daily_budget

    assert calculate_remaining_daily_budget(
        realized_daily_loss=0.10,
        open_positions=[],
        starting_balance=10.00,
    ) == pytest.approx(0.0)


def test_calculate_remaining_daily_budget_exceeds_maximum():
    from risk.risk_manager import calculate_remaining_daily_budget

    assert calculate_remaining_daily_budget(
        realized_daily_loss=0.12,
        open_positions=[],
        starting_balance=10.00,
    ) == pytest.approx(0.0)


def test_calculate_remaining_daily_budget_reduced_by_open_position_risk():
    from risk.risk_manager import calculate_remaining_daily_budget

    account = create_account()
    open_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        quantity=80,
        stop_loss_price=1.07900,  # $0.08 open risk
    )

    assert calculate_remaining_daily_budget(
        realized_daily_loss=0.01,
        open_positions=account.open_positions,
        starting_balance=10.00,
    ) == pytest.approx(0.01)


def test_reject_trade_when_exceeds_remaining_daily_budget():
    account = create_account()
    open_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        quantity=40,
        stop_loss_price=1.07900,  # $0.04 open risk
    )

    # Remaining daily budget = 0.10 - 0.02 - 0.04 = 0.04, proposed trade risk $0.05.
    # Per-trade ($0.05 limit) and total open-risk ($0.09) are within limits.
    assert can_open_trade(
        daily_loss=0.02,
        entry_price=1.08100,
        stop_loss_price=1.08000,
        quantity=50,
        starting_balance=10.00,
        account_balance=account.balance,
        open_positions=account.open_positions,
    ) is False


def test_accept_trade_at_exact_remaining_daily_budget_boundary():
    account = create_account()
    open_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        quantity=40,
        stop_loss_price=1.07900,  # $0.04 open risk
    )

    # Remaining daily budget = 0.10 - 0.02 - 0.04 = 0.04, proposed trade risk $0.04.
    assert can_open_trade(
        daily_loss=0.02,
        entry_price=1.08100,
        stop_loss_price=1.08000,
        quantity=40,
        starting_balance=10.00,
        account_balance=account.balance,
        open_positions=account.open_positions,
    ) is True


def test_realized_profits_restore_daily_allowance():
    account = create_account()
    open_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        quantity=50,
        stop_loss_price=1.07900,  # $0.05 open risk
    )

    # Realized daily loss reduced by profits to 0.00 => remaining = 0.10 - 0 - 0.05.
    assert can_open_trade(
        daily_loss=0.00,
        entry_price=1.08100,
        stop_loss_price=1.08000,
        quantity=50,
        starting_balance=10.00,
        account_balance=account.balance,
        open_positions=account.open_positions,
    ) is True


def test_closed_positions_do_not_contribute_to_open_position_risk():
    account = create_account()
    position = open_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        quantity=80,
        stop_loss_price=1.07900,
    )

    # Close the position (realized P&L accounted separately via daily loss input).
    from portfolio.account_manager import close_position

    close_position(account, position.position_id, 1.07900)

    # No open-position risk remains; closed position must not reduce budget.
    assert can_open_trade(
        daily_loss=0.08,
        entry_price=1.08100,
        stop_loss_price=1.08000,
        quantity=20,
        starting_balance=10.00,
        account_balance=account.balance,
        open_positions=account.open_positions,
    ) is True
    assert calculate_open_risk(account.open_positions) == pytest.approx(0.0)


@pytest.mark.parametrize(
    "invalid_value",
    [float("nan"), float("inf"), float("-inf"), 0, -1],
)
def test_calculate_max_daily_loss_rejects_invalid_starting_balance(invalid_value):
    with pytest.raises(ValueError):
        calculate_max_daily_loss(invalid_value)


@pytest.mark.parametrize(
    "invalid_value",
    [float("nan"), float("inf"), float("-inf"), 0, -1],
)
def test_calculate_remaining_daily_budget_rejects_invalid_starting_balance(invalid_value):
    from risk.risk_manager import calculate_remaining_daily_budget

    with pytest.raises(ValueError):
        calculate_remaining_daily_budget(
            realized_daily_loss=0.02,
            open_positions=[],
            starting_balance=invalid_value,
        )


@pytest.mark.parametrize(
    "invalid_value",
    [float("nan"), float("inf"), float("-inf"), 0, -1],
)
def test_can_open_trade_rejects_invalid_starting_balance(invalid_value):
    with pytest.raises(ValueError):
        can_open_trade(
            daily_loss=0.0,
            entry_price=1.08000,
            stop_loss_price=1.07900,
            quantity=10,
            starting_balance=invalid_value,
            account_balance=10.00,
            open_positions=[],
        )


def test_daily_loss_budget_uses_starting_balance_not_account_balance():
    # Same account balance but smaller starting balance => smaller daily cap.
    # Daily max is 1% of starting_balance: $0.05 here, so realized 0.04 + trade 0.02 exceeds.
    assert can_open_trade(
        daily_loss=0.04,
        entry_price=1.08000,
        stop_loss_price=1.07900,
        quantity=20,  # $0.02 risk
        starting_balance=5.00,   # max daily $0.05
        account_balance=20.00,   # large enough for per-trade/open-risk limits
        open_positions=[],
    ) is False

    # Larger starting balance allows same trade (daily max $0.20).
    assert can_open_trade(
        daily_loss=0.04,
        entry_price=1.08000,
        stop_loss_price=1.07900,
        quantity=20,
        starting_balance=20.00,
        account_balance=20.00,
        open_positions=[],
    ) is True


def test_per_trade_and_total_open_risk_limits_use_account_balance_not_starting_balance():
    # Daily budget based on starting_balance is ample ($0.20), but account_balance is small:
    # per-trade max 0.5% of $10 => $0.05, so $0.06 trade risk must be rejected.
    assert can_open_trade(
        daily_loss=0.0,
        entry_price=1.08000,
        stop_loss_price=1.07900,
        quantity=60,  # $0.06 risk
        starting_balance=20.00,
        account_balance=10.00,
        open_positions=[],
    ) is False

    # With higher account_balance, per-trade limit allows it ($0.10 max).
    assert can_open_trade(
        daily_loss=0.0,
        entry_price=1.08000,
        stop_loss_price=1.07900,
        quantity=60,
        starting_balance=20.00,
        account_balance=20.00,
        open_positions=[],
    ) is True

    # Total open-risk also uses account_balance: 1% of $10 => $0.10 cap.
    account = create_account(10.00)
    open_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        quantity=80,
        stop_loss_price=1.07900,  # $0.08 open risk
    )
    assert can_open_trade(
        daily_loss=0.0,
        entry_price=1.08100,
        stop_loss_price=1.08000,
        quantity=30,  # $0.03, projected $0.11 > $0.10 (1% of account_balance)
        starting_balance=20.00,   # daily cap ample
        account_balance=10.00,
        open_positions=account.open_positions,
    ) is False


def test_can_open_trade_rejects_when_trade_risk_exceeds_nominal_remaining_budget():
    # Exact boundary is allowed; any quantity implying risk above nominal remaining
    # daily budget must be rejected (no floating-point over-approval).
    account = create_account(10.00)
    open_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        quantity=40,
        stop_loss_price=1.07900,  # $0.04 open risk
    )

    # Remaining daily budget = 0.10 - 0.02 - 0.04 = 0.04.
    assert can_open_trade(
        daily_loss=0.02,
        entry_price=1.08100,
        stop_loss_price=1.08000,
        quantity=40,
        starting_balance=10.00,
        account_balance=10.00,
        open_positions=account.open_positions,
    ) is True

    assert can_open_trade(
        daily_loss=0.02,
        entry_price=1.08100,
        stop_loss_price=1.08000,
        quantity=40.0000001,
        starting_balance=10.00,
        account_balance=10.00,
        open_positions=account.open_positions,
    ) is False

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


def test_calculate_open_risk_rejects_broker_mode_position():
    # Safety invariant: broker lots must never be interpreted as legacy base units.
    pos = make_broker_position()
    with pytest.raises(ValueError, match="LEGACY_BASE_UNITS"):
        calculate_open_risk([pos])


def test_can_open_trade_rejects_broker_mode_open_position():
    pos = make_broker_position()
    with pytest.raises(ValueError, match="LEGACY_BASE_UNITS"):
        can_open_trade(
            daily_loss=0.0,
            entry_price=1.08100,
            stop_loss_price=1.08000,
            quantity=10,
            starting_balance=10.00,
            account_balance=10.00,
            open_positions=[pos],
        )


def test_calculate_remaining_daily_budget_rejects_broker_mode_position():
    from risk.risk_manager import calculate_remaining_daily_budget

    pos = make_broker_position()
    with pytest.raises(ValueError, match="LEGACY_BASE_UNITS"):
        calculate_remaining_daily_budget(
            realized_daily_loss=0.0,
            open_positions=[pos],
            starting_balance=10.00,
        )


def test_legacy_risk_rejects_malformed_legacy_quantity_state():
    pos = make_legacy_position()
    # Simulate corrupted state that bypasses normal setters.
    object.__setattr__(pos, "quantity", -1.0)
    with pytest.raises(ValueError, match="invalid legacy quantity"):
        calculate_open_risk([pos])


def test_legacy_risk_rejects_malformed_legacy_volume_lots_state():
    pos = make_legacy_position()
    object.__setattr__(pos, "volume_lots", Decimal("0.01"))
    with pytest.raises(ValueError, match="volume_lots must be None"):
        calculate_open_risk([pos])


def test_legacy_risk_rejects_object_setattr_corrupted_mode():
    pos = make_legacy_position()
    object.__setattr__(pos, "quantity_mode", "LEGACY_BASE_UNITS")
    with pytest.raises(ValueError, match="invalid quantity_mode"):
        calculate_open_risk([pos])


# --- Stage 3.2b.2.1d: mixed-mode list coverage ---


def test_calculate_open_risk_rejects_mixed_modes_regardless_of_order():
    legacy = make_legacy_position(position_id=1)
    broker = make_broker_position(position_id=2)
    with pytest.raises(ValueError, match="LEGACY_BASE_UNITS"):
        calculate_open_risk([legacy, broker])
    with pytest.raises(ValueError, match="LEGACY_BASE_UNITS"):
        calculate_open_risk([broker, legacy])


def test_can_open_trade_rejects_mixed_modes_regardless_of_order():
    legacy = make_legacy_position(position_id=1)
    broker = make_broker_position(position_id=2)
    with pytest.raises(ValueError, match="LEGACY_BASE_UNITS"):
        can_open_trade(0.0, 1.08100, 1.08000, 10, 10.0, 10.0, [legacy, broker])
    with pytest.raises(ValueError, match="LEGACY_BASE_UNITS"):
        can_open_trade(0.0, 1.08100, 1.08000, 10, 10.0, 10.0, [broker, legacy])


def test_remaining_daily_budget_rejects_mixed_modes_regardless_of_order():
    from risk.risk_manager import calculate_remaining_daily_budget

    legacy = make_legacy_position(position_id=1)
    broker = make_broker_position(position_id=2)
    with pytest.raises(ValueError, match="LEGACY_BASE_UNITS"):
        calculate_remaining_daily_budget(0.0, [legacy, broker], 10.0)
    with pytest.raises(ValueError, match="LEGACY_BASE_UNITS"):
        calculate_remaining_daily_budget(0.0, [broker, legacy])
