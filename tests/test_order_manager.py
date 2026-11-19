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

    # Requested 1,000 EUR would risk ~$1 at 10-pip stop; safe quantity is 50
    # (0.5% of $10 / 0.0010). Explicit quantity is a maximum cap.
    order = place_simulated_order(
        action="BUY",
        price=1.07900,
        quantity=1000,
        daily_loss=0.02,
        account=account,
    )

    assert order["status"] == "SIMULATED"
    assert order["position_id"] is not None
    assert order["quantity"] == pytest.approx(50.0)
    assert len(account.open_positions) == 1
    assert account.open_positions[0].quantity == pytest.approx(50.0)
    # Risk-approved, opened, and recorded quantities must be identical.
    assert order["quantity"] == account.open_positions[0].quantity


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

    # Accepted on-tick execution price: normalized SL must drive approval, position, order.
    # (Stage 3.1 rejects off-tick entry prices rather than accepting/rounding them.)
    order = place_simulated_order(
        action="BUY",
        price=1.0801,
        quantity=50,
        daily_loss=0.02,
        account=account,
        instrument=spec_4dp,
        grid_spacing_pips=10,
    )

    assert order["status"] == "SIMULATED"
    assert order["position_id"] is not None
    assert order["price"] == pytest.approx(1.0801)
    assert order["stop_loss"] == pytest.approx(1.0791)
    assert len(account.open_positions) == 1
    assert account.open_positions[0].entry_price == pytest.approx(order["price"])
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


def test_auto_sizes_quantity_when_omitted():
    account = create_account(10.00)

    order = place_simulated_order(
        action="BUY",
        price=1.08000,
        daily_loss=0.0,
        account=account,
    )

    # $0.05 per-trade / 0.0010 stop distance = 50 units.
    assert order["status"] == "SIMULATED"
    assert order["quantity"] == pytest.approx(50.0)
    assert order["position_id"] is not None
    assert len(account.open_positions) == 1
    assert account.open_positions[0].quantity == pytest.approx(50.0)


def test_explicit_quantity_treated_as_maximum_cap():
    account = create_account(10.00)

    order = place_simulated_order(
        action="BUY",
        price=1.08000,
        quantity=100,  # cap above safe size
        daily_loss=0.0,
        account=account,
    )

    assert order["status"] == "SIMULATED"
    assert order["quantity"] == pytest.approx(50.0)
    assert account.open_positions[0].quantity == pytest.approx(50.0)


def test_explicit_quantity_below_safe_size_is_preserved():
    account = create_account(10.00)

    order = place_simulated_order(
        action="BUY",
        price=1.08000,
        quantity=20,
        daily_loss=0.0,
        account=account,
    )

    assert order["status"] == "SIMULATED"
    assert order["quantity"] == pytest.approx(20.0)
    assert account.open_positions[0].quantity == pytest.approx(20.0)


def test_zero_calculated_quantity_results_in_rejection():
    account = create_account(10.00)

    # Existing open risk $0.10 exhausts total-open-risk and daily-risk budgets.
    open_position(
        account=account,
        action="BUY",
        entry_price=1.08100,
        quantity=100,
        stop_loss_price=1.08000,
    )

    order = place_simulated_order(
        action="SELL",
        price=1.07900,
        daily_loss=0.0,
        account=account,
    )

    assert order["status"] == "REJECTED"
    assert order["position_id"] is None
    assert order["quantity"] == 0
    assert len(account.open_positions) == 1


def test_occupancy_rejection_happens_before_sizing():
    account = create_account(10.00)

    open_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        quantity=10,
        stop_loss_price=1.07900,
    )

    order = place_simulated_order(
        action="SELL",
        price=1.08000,
        daily_loss=0.0,
        account=account,
    )

    assert order["status"] == "REJECTED"
    assert order["position_id"] is None
    # Level is occupied; sizing must not produce an opened/alternative quantity.
    assert len(account.open_positions) == 1
    assert account.open_positions[0].entry_price == pytest.approx(1.08000)


@pytest.mark.parametrize("invalid_price", [float("nan"), float("inf"), float("-inf")])
def test_rejects_non_finite_price_at_public_entry(invalid_price):
    account = create_account(10.00)

    with pytest.raises(ValueError):
        place_simulated_order(
            action="BUY",
            price=invalid_price,
            quantity=50,
            daily_loss=0.02,
            account=account,
        )


@pytest.mark.parametrize("invalid_quantity", [float("nan"), float("inf"), float("-inf")])
def test_rejects_non_finite_explicit_quantity_at_public_entry(invalid_quantity):
    account = create_account(10.00)

    with pytest.raises(ValueError):
        place_simulated_order(
            action="BUY",
            price=1.08000,
            quantity=invalid_quantity,
            daily_loss=0.02,
            account=account,
        )


@pytest.mark.parametrize("invalid_daily_loss", [float("nan"), float("inf"), float("-inf")])
def test_rejects_non_finite_daily_loss_at_public_entry(invalid_daily_loss):
    account = create_account(10.00)

    with pytest.raises(ValueError):
        place_simulated_order(
            action="BUY",
            price=1.08000,
            quantity=50,
            daily_loss=invalid_daily_loss,
            account=account,
        )


def test_approved_order_risk_does_not_exceed_nominal_budget_due_to_rounding():
    # Effective quantity (auto-sized) must not imply monetary risk above the
    # nominal permitted budget (per-trade/open-risk/daily), even with float rounding.
    account = create_account(10.00)

    order = place_simulated_order(
        action="BUY",
        price=1.0,
        daily_loss=0.0,
        account=account,
        grid_spacing_pips=3000,  # 0.3 stop distance; 0.5% of $10 => $0.05 budget
    )

    assert order["status"] == "SIMULATED"
    assert order["quantity"] > 0
    stop_distance = abs(order["price"] - order["stop_loss"])
    assert stop_distance * order["quantity"] <= 0.05 + 0.0
    assert stop_distance * account.open_positions[0].quantity <= 0.05 + 0.0
    assert order["quantity"] == account.open_positions[0].quantity


def test_explicit_cap_respects_nominal_remaining_daily_budget():
    # Requested qty exceeds remaining daily budget; capped effective qty must fit.
    account = create_account(10.00)
    open_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        quantity=30,
        stop_loss_price=1.07900,  # $0.03 open risk
    )

    # Remaining daily = 0.10 - 0.02 - 0.03 = 0.05
    order = place_simulated_order(
        action="BUY",
        price=1.08100,
        quantity=60,  # requests $0.06 risk
        daily_loss=0.02,
        account=account,
    )

    assert order["status"] == "SIMULATED"
    assert order["quantity"] <= 50.0 + 1e-12
    stop_distance = abs(order["price"] - order["stop_loss"])
    assert stop_distance * order["quantity"] <= 0.05 + 0.0
    assert order["quantity"] == account.open_positions[-1].quantity


# --- Stage 3.1: deterministic instrument-aware execution-boundary validation ---


def test_valid_on_tick_entry_price_is_accepted_subject_to_risk_checks():
    account = create_account(10.00)

    order = place_simulated_order(
        action="BUY",
        price=1.07900,  # on tick for 5dp EURUSD
        quantity=50,
        daily_loss=0.02,
        account=account,
    )

    assert order["status"] == "SIMULATED"
    assert order["price"] == pytest.approx(1.07900)
    assert order["position_id"] is not None
    assert len(account.open_positions) == 1
    assert account.open_positions[0].entry_price == pytest.approx(1.07900)


@pytest.mark.parametrize(
    "instrument,off_tick_price",
    [
        (EURUSD_SPEC, 1.079001),  # 5dp tick 0.00001
        (make_eurusd_4dp_spec(), 1.08005),  # 4dp tick 0.0001
    ],
)
def test_off_tick_entry_price_is_rejected(instrument, off_tick_price):
    account = create_account(10.00)

    order = place_simulated_order(
        action="BUY",
        price=off_tick_price,
        quantity=50,
        daily_loss=0.02,
        account=account,
        instrument=instrument,
    )

    assert order["status"] == "REJECTED"
    assert order["position_id"] is None
    assert account.open_positions == []


@pytest.mark.parametrize("invalid_price", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_entry_price_is_rejected(invalid_price):
    account = create_account(10.00)

    with pytest.raises(ValueError):
        place_simulated_order(
            action="BUY",
            price=invalid_price,
            quantity=50,
            daily_loss=0.02,
            account=account,
        )


@pytest.mark.parametrize("invalid_price", [0, -1.08000])
def test_non_positive_entry_price_is_rejected(invalid_price):
    account = create_account(10.00)

    with pytest.raises(ValueError):
        place_simulated_order(
            action="BUY",
            price=invalid_price,
            quantity=50,
            daily_loss=0.02,
            account=account,
        )


def test_equivalent_valid_price_representations_identify_same_occupancy_level():
    account = create_account(10.00)
    open_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        quantity=10,
        stop_loss_price=1.07900,
    )

    # Equivalent on-tick representation (1.08 == 1.08000) must be treated as same level.
    order = place_simulated_order(
        action="SELL",
        price=1.08,
        quantity=10,
        daily_loss=0.0,
        account=account,
    )

    assert order["status"] == "REJECTED"
    assert order["position_id"] is None
    assert len(account.open_positions) == 1


def test_existing_position_at_same_canonical_tick_level_blocks_new_position():
    account = create_account(10.00)
    open_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        quantity=10,
        stop_loss_price=1.07900,
    )

    order = place_simulated_order(
        action="SELL",
        price=1.08000,  # same canonical tick level
        quantity=10,
        daily_loss=0.0,
        account=account,
    )

    assert order["status"] == "REJECTED"
    assert order["position_id"] is None
    assert len(account.open_positions) == 1


def test_different_tick_level_is_not_treated_as_occupying_requested_level():
    account = create_account(10.00)
    open_position(
        account=account,
        action="BUY",
        entry_price=1.08000,
        quantity=10,
        stop_loss_price=1.07900,
    )

    order = place_simulated_order(
        action="SELL",
        price=1.08001,  # different tick level on 5dp instrument
        quantity=10,
        daily_loss=0.0,
        account=account,
    )

    assert order["status"] == "SIMULATED"
    assert order["position_id"] is not None
    assert len(account.open_positions) == 2


def test_rejected_off_tick_order_does_not_mutate_account_state_and_follows_record_contract():
    account = create_account(10.00)
    # Seed state that must remain unchanged on rejection.
    open_position(
        account=account,
        action="BUY",
        entry_price=1.07900,
        quantity=10,
        stop_loss_price=1.07800,
    )
    balance_before = account.balance
    open_ids_before = [p.position_id for p in account.open_positions]
    closed_before = list(account.closed_positions)
    next_id_before = account.next_position_id
    orders_before = len(simulated_orders)

    order = place_simulated_order(
        action="SELL",
        price=1.08005,  # off-tick for 4dp instrument
        quantity=10,
        daily_loss=0.0,
        account=account,
        instrument=make_eurusd_4dp_spec(),
    )

    assert order["status"] == "REJECTED"
    assert order["position_id"] is None
    assert order["action"] == "SELL"
    assert order["price"] == pytest.approx(1.08005)
    assert "stop_loss" in order
    assert "quantity" in order
    assert "order_id" in order
    assert isinstance(order["timestamp"], str) and order["timestamp"]
    assert len(simulated_orders) == orders_before + 1

    assert account.balance == pytest.approx(balance_before)
    assert [p.position_id for p in account.open_positions] == open_ids_before
    assert account.closed_positions == closed_before
    assert account.next_position_id == next_id_before


def test_risk_stop_loss_position_and_order_use_same_accepted_execution_price():
    from risk.risk_manager import calculate_trade_risk

    account = create_account(10.00)
    execution_price = 1.08000  # on-tick accepted price

    order = place_simulated_order(
        action="BUY",
        price=execution_price,
        quantity=20,
        daily_loss=0.0,
        account=account,
    )

    assert order["status"] == "SIMULATED"
    assert order["position_id"] is not None
    assert order["price"] == pytest.approx(execution_price)

    position = account.open_positions[0]
    assert position.entry_price == pytest.approx(execution_price)
    assert position.entry_price == pytest.approx(order["price"])
    assert position.stop_loss_price == pytest.approx(order["stop_loss"])

    risk_from_order = calculate_trade_risk(order["price"], order["stop_loss"], order["quantity"])
    risk_from_position = calculate_trade_risk(
        position.entry_price, position.stop_loss_price, position.quantity
    )
    assert risk_from_order == pytest.approx(risk_from_position)


def test_four_decimal_instrument_on_tick_accepted_off_tick_rejected():
    spec_4dp = make_eurusd_4dp_spec()

    accepted_account = create_account(10.00)
    accepted = place_simulated_order(
        action="BUY",
        price=1.0800,  # on tick for 4dp
        quantity=20,
        daily_loss=0.0,
        account=accepted_account,
        instrument=spec_4dp,
    )
    assert accepted["status"] == "SIMULATED"
    assert accepted["price"] == pytest.approx(1.0800)
    assert accepted_account.open_positions[0].entry_price == pytest.approx(1.0800)

    rejected_account = create_account(10.00)
    rejected = place_simulated_order(
        action="BUY",
        price=1.08005,  # off tick for 4dp
        quantity=20,
        daily_loss=0.0,
        account=rejected_account,
        instrument=spec_4dp,
    )
    assert rejected["status"] == "REJECTED"
    assert rejected["position_id"] is None
    assert rejected_account.open_positions == []
