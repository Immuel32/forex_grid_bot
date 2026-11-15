from decimal import Decimal

import pytest

from config.instrument import EURUSD_SPEC, InstrumentSpec
from execution.order_manager import (
    GRID_SPACING_PIPS,
    place_simulated_order,
    simulated_orders,
)
from portfolio.account_manager import create_account, open_position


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

    # New order targets a different, unoccupied grid level: per-trade risk is
    # $0.03 (within $0.05 limit) but projected combined open risk is $0.11,
    # exceeding the $0.10 total open-risk limit.
    assert not any(
        p.entry_price == pytest.approx(1.08100)
        for p in account.open_positions
    )
    order = place_simulated_order(
        action="BUY",
        price=1.08100,
        quantity=30,
        daily_loss=0.02,
        account=account,
    )

    # Rejected by combined open-risk (not level occupancy): level was free and
    # the individual trade risk is within the per-trade limit.
    assert order["status"] == "REJECTED"
    assert order["position_id"] is None

    # The rejected order must not create another position.
    assert len(account.open_positions) == 1


def test_accept_order_when_combined_risk_stays_within_limit():
    account = create_account(10.00)

    from portfolio.account_manager import open_position

    # Existing position risks $0.04 at a different grid level.
    open_position(
        account=account,
        action="BUY",
        entry_price=1.08100,
        quantity=40,
        stop_loss_price=1.08000,
    )

    # New order risks $0.04 at another unoccupied level. Combined risk is $0.08.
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

def make_eurusd_4dp_spec():
    return InstrumentSpec(
        symbol="EURUSD",
        pip_size=Decimal("0.0001"),
        tick_size=Decimal("0.0001"),
        price_digits=4,
    )


def test_default_call_backward_compatible_stop_loss_unchanged():
    account = create_account(10.00)

    order = place_simulated_order(
        action="BUY",
        price=1.07900,
        quantity=50,
        daily_loss=0.02,
        account=account,
    )

    assert order["status"] == "SIMULATED"
    assert order["stop_loss"] == pytest.approx(1.07800)
    assert account.open_positions[0].stop_loss_price == pytest.approx(1.07800)


def test_explicit_default_instrument_and_spacing_matches_default():
    account_default = create_account(10.00)
    account_explicit = create_account(10.00)

    order_default = place_simulated_order(
        action="SELL",
        price=1.08000,
        quantity=50,
        daily_loss=0.02,
        account=account_default,
    )
    order_explicit = place_simulated_order(
        action="SELL",
        price=1.08000,
        quantity=50,
        daily_loss=0.02,
        account=account_explicit,
        instrument=EURUSD_SPEC,
        grid_spacing_pips=GRID_SPACING_PIPS,
    )

    assert order_explicit["status"] == order_default["status"]
    assert order_explicit["stop_loss"] == pytest.approx(order_default["stop_loss"])
    assert account_explicit.open_positions[0].stop_loss_price == pytest.approx(
        account_default.open_positions[0].stop_loss_price
    )


def test_explicit_five_digit_instrument_buy_sell_10_pip():
    spec_5dp = EURUSD_SPEC

    buy_account = create_account(10.00)
    buy_order = place_simulated_order(
        action="BUY",
        price=1.08000,
        quantity=50,
        daily_loss=0.02,
        account=buy_account,
        instrument=spec_5dp,
        grid_spacing_pips=10,
    )
    assert buy_order["stop_loss"] == pytest.approx(1.07900)

    sell_account = create_account(10.00)
    sell_order = place_simulated_order(
        action="SELL",
        price=1.08000,
        quantity=50,
        daily_loss=0.02,
        account=sell_account,
        instrument=spec_5dp,
        grid_spacing_pips=10,
    )
    assert sell_order["stop_loss"] == pytest.approx(1.08100)


def test_explicit_four_digit_instrument_buy_sell_10_pip_distance():
    spec_4dp = make_eurusd_4dp_spec()

    buy_account = create_account(10.00)
    buy_order = place_simulated_order(
        action="BUY",
        price=1.0800,
        quantity=50,
        daily_loss=0.02,
        account=buy_account,
        instrument=spec_4dp,
        grid_spacing_pips=10,
    )
    # 10 pips = 0.0010 even for 4-digit quotes.
    assert buy_order["stop_loss"] == pytest.approx(1.0790)

    sell_account = create_account(10.00)
    sell_order = place_simulated_order(
        action="SELL",
        price=1.0800,
        quantity=50,
        daily_loss=0.02,
        account=sell_account,
        instrument=spec_4dp,
        grid_spacing_pips=10,
    )
    assert sell_order["stop_loss"] == pytest.approx(1.0810)


def test_custom_grid_spacing_20_pips_default_and_four_digit():
    default_account = create_account(10.00)
    default_order = place_simulated_order(
        action="BUY",
        price=1.08000,
        quantity=25,
        daily_loss=0.02,
        account=default_account,
        instrument=EURUSD_SPEC,
        grid_spacing_pips=20,
    )
    assert default_order["stop_loss"] == pytest.approx(1.07800)

    spec_4dp = make_eurusd_4dp_spec()
    account_4dp = create_account(10.00)
    order_4dp = place_simulated_order(
        action="SELL",
        price=1.0800,
        quantity=25,
        daily_loss=0.02,
        account=account_4dp,
        instrument=spec_4dp,
        grid_spacing_pips=20,
    )
    assert order_4dp["stop_loss"] == pytest.approx(1.0820)


def test_round_half_up_stop_loss_boundaries_four_and_five_digit():
    spec_4dp = make_eurusd_4dp_spec()
    spec_5dp = EURUSD_SPEC

    # 4-dp: 0.5 pips = 0.00005; BUY SL 1.08005 - 0.00005 -> 1.0800 (half-up boundary)
    account_4dp = create_account(10.00)
    order_4dp = place_simulated_order(
        action="BUY",
        price=1.08005,
        quantity=50,
        daily_loss=0.02,
        account=account_4dp,
        instrument=spec_4dp,
        grid_spacing_pips=0.5,
    )
    assert order_4dp["stop_loss"] == pytest.approx(1.0800)

    # 5-dp: 0.05 pips = 0.000005; BUY SL 1.080005 - 0.000005 -> 1.08000
    account_5dp = create_account(10.00)
    order_5dp = place_simulated_order(
        action="BUY",
        price=1.080005,
        quantity=50,
        daily_loss=0.02,
        account=account_5dp,
        instrument=spec_5dp,
        grid_spacing_pips=0.05,
    )
    assert order_5dp["stop_loss"] == pytest.approx(1.08000)


def test_normalized_stop_loss_consistent_for_risk_position_and_order_approved():
    spec_4dp = make_eurusd_4dp_spec()
    account = create_account(10.00)

    # Boundary input that normalizes; normalized SL must drive approval, position, order.
    order = place_simulated_order(
        action="BUY",
        price=1.08005,
        quantity=50,
        daily_loss=0.02,
        account=account,
        instrument=spec_4dp,
        grid_spacing_pips=0.5,
    )

    assert order["status"] == "SIMULATED"
    assert order["position_id"] is not None
    assert order["stop_loss"] == pytest.approx(1.0800)
    assert len(account.open_positions) == 1
    assert account.open_positions[0].stop_loss_price == pytest.approx(order["stop_loss"])


def test_normalized_stop_loss_used_in_risk_validation_rejected():
    spec_4dp = make_eurusd_4dp_spec()
    account = create_account(10.00)

    # Existing open risk $0.08 (80 * 0.0010).
    open_position(
        account=account,
        action="BUY",
        entry_price=1.0800,
        quantity=80,
        stop_loss_price=1.0790,
    )

    # 20 pips spacing with 4-dp spec -> SL 1.0780, trade risk 0.0020*20 = $0.04,
    # combined $0.12 > $0.10 limit; must be rejected with no new position.
    order = place_simulated_order(
        action="BUY",
        price=1.0800,
        quantity=20,
        daily_loss=0.02,
        account=account,
        instrument=spec_4dp,
        grid_spacing_pips=20,
    )

    assert order["status"] == "REJECTED"
    assert order["position_id"] is None
    assert order["stop_loss"] == pytest.approx(1.0780)
    assert len(account.open_positions) == 1


@pytest.mark.parametrize("invalid_spacing", [0, -1, float("nan"), float("inf"), float("-inf")])
def test_reject_invalid_or_non_finite_grid_spacing(invalid_spacing):
    account = create_account(10.00)

    with pytest.raises(ValueError):
        place_simulated_order(
            action="BUY",
            price=1.08000,
            quantity=50,
            daily_loss=0.02,
            account=account,
            instrument=EURUSD_SPEC,
            grid_spacing_pips=invalid_spacing,
        )


def test_reject_non_positive_normalized_stop_loss_safely():
    account = create_account(10.00)

    # BUY stop-loss would normalize to 0.0000 at 4-dp precision.
    spec_4dp = make_eurusd_4dp_spec()
    with pytest.raises(ValueError):
        place_simulated_order(
            action="BUY",
            price=0.0001,
            quantity=50,
            daily_loss=0.02,
            account=account,
            instrument=spec_4dp,
            grid_spacing_pips=1,
        )
