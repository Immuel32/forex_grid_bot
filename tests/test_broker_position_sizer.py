from decimal import Decimal, ROUND_HALF_EVEN, getcontext, localcontext

import pytest

from config.broker_spec import EURUSDm_EXNESS_STANDARD_SPEC, BrokerSymbolSpec
from config.commission import CommissionBasis, CommissionModel, calculate_entry_commission, calculate_exit_commission
from config.spread import SpreadModel
from portfolio.account_manager import Position
from risk.monetary import MonetaryContext, QuantityMode, calculate_spread_aware_trade_risk_money, calculate_trade_risk_money
from risk.position_sizer import (
    calculate_broker_open_risk_money,
    calculate_broker_position_remaining_stop_exposure_money,
    calculate_broker_remaining_stop_exposure_money,
    calculate_position_size,
    calculate_position_size_lots,
)
from risk.risk_manager import calculate_max_daily_loss, calculate_max_total_open_risk, calculate_max_trade_risk


def make_spec(**overrides):
    data = {
        "symbol": "TESTPAIR",
        "contract_size": Decimal("100000"),
        "volume_min": Decimal("0.01"),
        "volume_max": Decimal("200.00"),
        "volume_step": Decimal("0.01"),
        "base_currency": "AAA",
        "quote_currency": "USD",
        "profit_currency": "USD",
    }
    data.update(overrides)
    return BrokerSymbolSpec(**data)


BROKER_CTX = MonetaryContext(
    mode=QuantityMode.BROKER_LOTS_MT5,
    broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
)


def test_raw_volume_exactly_on_step():
    # account 10000 => per-trade 50 USD; stop distance 0.0010; contract 100000
    # risk per lot = 100 USD, raw lots = 0.5 exactly on 0.01 step.
    lots = calculate_position_size_lots(
        entry_price=1.10000,
        stop_loss_price=1.09900,
        account_balance=10000.00,
        starting_balance=10000.00,
        broker_spec=make_spec(),
    )
    assert lots == Decimal("0.50")


def test_raw_volume_between_steps_floors_down():
    # raw lots 0.5066... should floor to 0.50, never up to 0.51.
    lots = calculate_position_size_lots(
        entry_price=1.10000,
        stop_loss_price=1.09900,
        account_balance=10133.00,  # per-trade risk 50.665
        starting_balance=100000.00,
        broker_spec=make_spec(),
    )
    assert lots == Decimal("0.50")


def test_flooring_never_rounds_upward():
    lots = calculate_position_size_lots(
        entry_price=1.10000,
        stop_loss_price=1.09900,
        account_balance=10199.99,  # raw just below next step
        starting_balance=100000.00,
        broker_spec=make_spec(),
    )
    assert lots == Decimal("0.50")
    # Ensure risk with next step would exceed budget.
    # Next step 0.51 * 100 USD/lot = 51 USD risk > 50.99995 budget.


def test_volume_capped_at_maximum():
    spec = make_spec(volume_max=Decimal("1.00"))
    lots = calculate_position_size_lots(
        entry_price=1.10000,
        stop_loss_price=1.09900,
        account_balance=100000.00,  # per-trade risk 500 USD => raw 5 lots
        starting_balance=1000000.00,
        broker_spec=spec,
    )
    assert lots == Decimal("1.00")


def test_below_minimum_rejected_no_round_up():
    spec = make_spec(volume_min=Decimal("0.10"), volume_step=Decimal("0.01"))
    lots = calculate_position_size_lots(
        entry_price=1.10000,
        stop_loss_price=1.09900,
        account_balance=1000.00,  # per-trade 5 USD => raw 0.05 lots
        broker_spec=spec,
    )
    assert lots == Decimal("0")


def test_zero_volume_rejected():
    spec = make_spec()
    lots = calculate_position_size_lots(
        entry_price=1.10000,
        stop_loss_price=1.09900,
        account_balance=10.00,
        daily_loss=0.10,  # exhaust daily budget
        starting_balance=10.00,
        broker_spec=spec,
    )
    assert lots == Decimal("0")


def test_monetary_risk_after_flooring_stays_within_budget():
    spec = make_spec()
    account_balance = 10133.00
    lots = calculate_position_size_lots(
        entry_price=1.10000,
        stop_loss_price=1.09900,
        account_balance=account_balance,
        broker_spec=spec,
    )
    # per-trade limit is 0.5% of account
    permitted = Decimal(str(account_balance)) * Decimal("0.5") / Decimal("100")
    risk_per_lot = Decimal("0.0010") * spec.contract_size
    assert lots * risk_per_lot <= permitted


def test_per_trade_risk_limit_binding():
    spec = make_spec()
    lots = calculate_position_size_lots(
        entry_price=1.10000,
        stop_loss_price=1.09900,
        account_balance=10000.00,  # per-trade 50
        starting_balance=100000.00,  # daily ample
        broker_spec=spec,
    )
    assert lots == Decimal("0.50")


def test_remaining_total_open_risk_limit_binding():
    spec = make_spec()
    # Existing open risk: 0.01 lots * 0.0010 * 100000 = 1 USD
    open_pos = Position(
        position_id=1,
        action="BUY",
        entry_price=1.10000,
        quantity=float(Decimal("0.01")),
        stop_loss_price=1.09900,
        quantity_mode=QuantityMode.BROKER_LOTS_MT5,
        volume_lots=Decimal("0.01"),
    )
    lots = calculate_position_size_lots(
        entry_price=1.10100,
        stop_loss_price=1.10000,
        account_balance=1000.00,  # total open limit 10 USD, per-trade 5 USD
        open_positions=[open_pos],
        starting_balance=10000.00,
        broker_spec=spec,
    )
    # remaining open = 10-1=9, per-trade=5 => binding 5 USD / 100 = 0.05 lots
    assert lots == Decimal("0.05")


def test_remaining_daily_loss_limit_binding():
    spec = make_spec()
    lots = calculate_position_size_lots(
        entry_price=1.10000,
        stop_loss_price=1.09900,
        account_balance=10000.00,  # per-trade 50
        daily_loss=0.07,
        starting_balance=10.00,  # daily max 0.10, remaining 0.03
        broker_spec=spec,
    )
    # 0.03 USD budget / 100 USD per lot => 0.0003 raw -> below min
    assert lots == Decimal("0")


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_invalid_non_finite_inputs_rejected(bad):
    spec = make_spec()
    with pytest.raises(ValueError):
        calculate_position_size_lots(bad, 1.0, 10000.0, broker_spec=spec)
    with pytest.raises(ValueError):
        calculate_position_size_lots(1.1, bad, 10000.0, broker_spec=spec)
    with pytest.raises(ValueError):
        calculate_position_size_lots(1.1, 1.0, bad, broker_spec=spec)
    with pytest.raises(ValueError):
        calculate_position_size_lots(1.1, 1.0, 10000.0, daily_loss=bad, broker_spec=spec)


def test_decimal_determinism():
    spec = make_spec()
    lots1 = calculate_position_size_lots(
        entry_price=0.1 + 0.2,
        stop_loss_price=0.2990,
        account_balance=10000.00,
        broker_spec=spec,
    )
    lots2 = calculate_position_size_lots(
        entry_price=Decimal(str(0.1 + 0.2)),
        stop_loss_price=Decimal("0.2990"),
        account_balance=Decimal("10000.00"),
        broker_spec=spec,
    )
    assert lots1 == lots2
    assert isinstance(lots1, Decimal)


def test_legacy_sizing_behavior_unchanged():
    # Same representative case as legacy tests.
    qty = calculate_position_size(
        entry_price=1.0800,
        stop_loss_price=1.0790,
        account_balance=10.00,
    )
    assert qty == pytest.approx(50.0)


def test_existing_public_api_compatibility():
    # Legacy signature/call style still works.
    qty = calculate_position_size(1.0800, 1.0790, 10.00, [], 0.0, 10.00)
    assert isinstance(qty, float)
    assert qty == pytest.approx(50.0)


def test_boolean_inputs_rejected_broker_sizing():
    spec = make_spec()
    with pytest.raises(ValueError, match="finite number"):
        calculate_position_size_lots(True, 1.0, 10000.0, broker_spec=spec)
    with pytest.raises(ValueError, match="finite number"):
        calculate_position_size_lots(1.1, False, 10000.0, broker_spec=spec)
    with pytest.raises(ValueError, match="finite number"):
        calculate_position_size_lots(1.1, 1.0, True, broker_spec=spec)
    with pytest.raises(ValueError, match="finite number"):
        calculate_position_size_lots(1.1, 1.0, 10000.0, daily_loss=False, broker_spec=spec)


def test_non_numeric_inputs_rejected_broker_sizing():
    spec = make_spec()
    with pytest.raises(ValueError):
        calculate_position_size_lots("abc", 1.0, 10000.0, broker_spec=spec)
    with pytest.raises(ValueError):
        calculate_position_size_lots(1.1, None, 10000.0, broker_spec=spec)
    with pytest.raises(ValueError):
        calculate_position_size_lots(1.1, 1.0, [10000.0], broker_spec=spec)


def test_invalid_or_missing_context_rejected():
    with pytest.raises(ValueError):
        calculate_position_size_lots(1.1, 1.0, 10000.0)
    bad_ctx = MonetaryContext(mode=QuantityMode.LEGACY_BASE_UNITS, broker_spec=make_spec())
    with pytest.raises(ValueError, match="BROKER_LOTS_MT5"):
        calculate_position_size_lots(1.1, 1.0, 10000.0, monetary_context=bad_ctx)


def test_decimal_context_not_modified():
    spec = make_spec()
    original_prec = getcontext().prec
    original_rounding = getcontext().rounding
    with localcontext() as ctx:
        ctx.prec = 9
        ctx.rounding = ROUND_HALF_EVEN
        lots = calculate_position_size_lots(1.1, 1.099, 10000.0, starting_balance=10000.0, broker_spec=spec)
        assert lots == Decimal("0.50")
        assert getcontext().prec == 9
        assert getcontext().rounding == ROUND_HALF_EVEN
    assert getcontext().prec == original_prec
    assert getcontext().rounding == original_rounding


# --- Stage 3.2b.2.1b: quantity-mode boundary guards ---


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
    return Position(**data)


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
    return Position(**data)


def test_broker_sizing_rejects_legacy_mode_position():
    legacy_pos = make_legacy_position()
    with pytest.raises(ValueError, match="BROKER_LOTS_MT5"):
        calculate_position_size_lots(
            entry_price=1.10000,
            stop_loss_price=1.09900,
            account_balance=10000.00,
            open_positions=[legacy_pos],
            broker_spec=make_spec(),
        )


def test_broker_sizing_uses_volume_lots_not_quantity_mirror():
    # Position has canonical volume_lots=0.01 (1 USD risk per 10-pip/100k contract)
    # but corrupted quantity mirror made larger. Sizing must reject the malformed
    # state rather than using either the mirror or silently accepting it.
    pos = make_broker_position(volume_lots=Decimal("0.01"))
    object.__setattr__(pos, "quantity", 999999.0)
    with pytest.raises(ValueError, match="mirror"):
        calculate_position_size_lots(
            entry_price=1.10000,
            stop_loss_price=1.09900,
            account_balance=10000.00,
            open_positions=[pos],
            broker_spec=make_spec(),
        )


def test_broker_sizing_uses_canonical_volume_lots_for_open_risk():
    # Two valid broker positions with same canonical lots but different object
    # construction paths should produce same result; canonical volume_lots drives risk.
    pos = make_broker_position(position_id=1, volume_lots=Decimal("0.40"))
    lots = calculate_position_size_lots(
        entry_price=1.10100,
        stop_loss_price=1.10000,
        account_balance=10000.00,  # total open limit 100, per-trade 50
        open_positions=[pos],
        starting_balance=100000.00,
        broker_spec=make_spec(),
    )
    # open risk = 0.40 * 0.001 * 100000 = 40 USD, remaining open = 60, per-trade 50 => 0.50 lots
    assert lots == Decimal("0.50")


def test_broker_sizing_rejects_malformed_broker_missing_volume_lots():
    pos = make_broker_position()
    object.__setattr__(pos, "volume_lots", None)
    with pytest.raises(ValueError, match="volume_lots"):
        calculate_position_size_lots(
            entry_price=1.10000,
            stop_loss_price=1.09900,
            account_balance=10000.00,
            open_positions=[pos],
            broker_spec=make_spec(),
        )


def test_broker_sizing_rejects_malformed_broker_non_decimal_volume_lots():
    pos = make_broker_position()
    object.__setattr__(pos, "volume_lots", 0.01)  # float, not canonical Decimal
    with pytest.raises(ValueError, match="volume_lots"):
        calculate_position_size_lots(
            entry_price=1.10000,
            stop_loss_price=1.09900,
            account_balance=10000.00,
            open_positions=[pos],
            broker_spec=make_spec(),
        )


def test_broker_sizing_rejects_corrupted_mode_via_object_setattr():
    pos = make_broker_position()
    object.__setattr__(pos, "quantity_mode", QuantityMode.LEGACY_BASE_UNITS)
    with pytest.raises(ValueError, match="BROKER_LOTS_MT5"):
        calculate_position_size_lots(
            entry_price=1.10000,
            stop_loss_price=1.09900,
            account_balance=10000.00,
            open_positions=[pos],
            broker_spec=make_spec(),
        )


# --- Stage 3.2b.2.1d: mixed-mode list coverage ---


def test_broker_sizing_rejects_mixed_modes_regardless_of_order():
    spec = make_spec()
    legacy = make_legacy_position(position_id=1)
    broker = make_broker_position(position_id=2, volume_lots=Decimal("0.01"))
    with pytest.raises(ValueError, match="BROKER_LOTS_MT5"):
        calculate_position_size_lots(1.101, 1.100, 10000.0, [legacy, broker], 0.0, 10000.0, broker_spec=spec)
    with pytest.raises(ValueError, match="BROKER_LOTS_MT5"):
        calculate_position_size_lots(1.101, 1.100, 10000.0, [broker, legacy], 0.0, 10000.0, broker_spec=spec)


def test_public_broker_open_risk_helper_valid_positions():
    spec = make_spec()
    ctx = MonetaryContext(mode=QuantityMode.BROKER_LOTS_MT5, broker_spec=spec)
    positions = [
        make_broker_position(position_id=1, entry_price=1.10000, stop_loss_price=1.09900, volume_lots=Decimal("0.01")),
        make_broker_position(position_id=2, entry_price=1.10100, stop_loss_price=1.10000, volume_lots=Decimal("0.02")),
    ]
    from risk.position_sizer import calculate_broker_open_risk_money

    risk = calculate_broker_open_risk_money(positions, ctx)
    # 0.01*0.001*100000 + 0.02*0.001*100000 = 1 + 2
    assert risk == Decimal("3.00")


def _make_broker_position_with_spread(
    *,
    position_id: int,
    action: str,
    reference_entry_bid,
    spread_at_entry,
    stop_loss_price,
    volume_lots,
):
    return Position(
        position_id=position_id,
        action=action,
        entry_price=reference_entry_bid if action == "SELL" else reference_entry_bid + spread_at_entry,
        stop_loss_price=stop_loss_price,
        quantity=float(volume_lots),
        quantity_mode=QuantityMode.BROKER_LOTS_MT5,
        volume_lots=Decimal(str(volume_lots)),
        reference_entry_bid=Decimal(str(reference_entry_bid)),
        spread_at_entry=Decimal(str(spread_at_entry)),
    )


def test_public_broker_open_risk_helper_uses_spread_metadata_buy():
    spec = make_spec()
    ctx = MonetaryContext(mode=QuantityMode.BROKER_LOTS_MT5, broker_spec=spec)
    pos = _make_broker_position_with_spread(
        position_id=1,
        action="BUY",
        reference_entry_bid=Decimal("1.10000"),
        spread_at_entry=Decimal("0.00020"),
        stop_loss_price=Decimal("1.09900"),
        volume_lots=Decimal("0.01"),
    )
    from risk.position_sizer import calculate_broker_open_risk_money

    # BUY risk = (entry_ask - stop_bid) * lots * contract = (1.10020 - 1.09900) * 0.01 * 100000 = 1.20
    assert calculate_broker_open_risk_money([pos], ctx) == Decimal("1.20")


def test_public_broker_open_risk_helper_uses_spread_metadata_sell():
    spec = make_spec()
    ctx = MonetaryContext(mode=QuantityMode.BROKER_LOTS_MT5, broker_spec=spec)
    pos = _make_broker_position_with_spread(
        position_id=1,
        action="SELL",
        reference_entry_bid=Decimal("1.10000"),
        spread_at_entry=Decimal("0.00030"),
        stop_loss_price=Decimal("1.10100"),
        volume_lots=Decimal("0.02"),
    )
    from risk.position_sizer import calculate_broker_open_risk_money

    # SELL risk = (stop_ask - entry_bid) * lots * contract = (1.10130 - 1.10000) * 0.02 * 100000 = 2.60
    assert calculate_broker_open_risk_money([pos], ctx) == Decimal("2.60")


def test_public_broker_open_risk_helper_mixed_metadata_and_per_position_spreads():
    spec = make_spec()
    ctx = MonetaryContext(mode=QuantityMode.BROKER_LOTS_MT5, broker_spec=spec)
    spread_buy = _make_broker_position_with_spread(
        position_id=1,
        action="BUY",
        reference_entry_bid=Decimal("1.10000"),
        spread_at_entry=Decimal("0.00020"),
        stop_loss_price=Decimal("1.09900"),
        volume_lots=Decimal("0.01"),
    )  # 1.20
    spread_sell = _make_broker_position_with_spread(
        position_id=2,
        action="SELL",
        reference_entry_bid=Decimal("1.20000"),
        spread_at_entry=Decimal("0.00050"),
        stop_loss_price=Decimal("1.20100"),
        volume_lots=Decimal("0.01"),
    )  # (1.20150-1.20000)*0.01*100000 = 1.50
    no_spread = make_broker_position(
        position_id=3,
        entry_price=1.30000,
        stop_loss_price=1.29900,
        volume_lots=Decimal("0.01"),
    )  # 1.00
    from risk.position_sizer import calculate_broker_open_risk_money

    assert calculate_broker_open_risk_money([spread_buy, spread_sell, no_spread], ctx) == Decimal("3.70")


def test_public_broker_open_risk_helper_spread_metadata_wrong_side_stop_rejected():
    spec = make_spec()
    ctx = MonetaryContext(mode=QuantityMode.BROKER_LOTS_MT5, broker_spec=spec)
    pos = _make_broker_position_with_spread(
        position_id=1,
        action="BUY",
        reference_entry_bid=Decimal("1.10000"),
        spread_at_entry=Decimal("0.00020"),
        stop_loss_price=Decimal("1.10020"),  # equal to effective entry ask
        volume_lots=Decimal("0.01"),
    )
    from risk.position_sizer import calculate_broker_open_risk_money

    with pytest.raises(ValueError, match="stop_bid must be below effective entry ask|Stop-loss"):
        calculate_broker_open_risk_money([pos], ctx)


def test_public_broker_open_risk_helper_rejects_missing_stop_loss():
    spec = make_spec()
    ctx = MonetaryContext(mode=QuantityMode.BROKER_LOTS_MT5, broker_spec=spec)
    pos = make_broker_position(stop_loss_price=None)
    from risk.position_sizer import calculate_broker_open_risk_money

    with pytest.raises(ValueError, match="no recorded stop-loss"):
        calculate_broker_open_risk_money([pos], ctx)


def test_public_broker_open_risk_helper_rejects_legacy_mixed_corrupted():
    from risk.position_sizer import calculate_broker_open_risk_money

    spec = make_spec()
    ctx = MonetaryContext(mode=QuantityMode.BROKER_LOTS_MT5, broker_spec=spec)
    legacy = make_legacy_position()
    broker = make_broker_position()

    with pytest.raises(ValueError, match="BROKER_LOTS_MT5"):
        calculate_broker_open_risk_money([legacy], ctx)
    with pytest.raises(ValueError, match="BROKER_LOTS_MT5"):
        calculate_broker_open_risk_money([broker, legacy], ctx)

    corrupted = make_broker_position()
    object.__setattr__(corrupted, "volume_lots", Decimal("-1"))
    with pytest.raises(ValueError):
        calculate_broker_open_risk_money([corrupted], ctx)


def test_public_broker_open_risk_helper_rejects_corrupted_spread_metadata():
    from risk.position_sizer import calculate_broker_open_risk_money

    spec = make_spec()
    ctx = MonetaryContext(mode=QuantityMode.BROKER_LOTS_MT5, broker_spec=spec)
    pos = _make_broker_position_with_spread(
        position_id=1,
        action="BUY",
        reference_entry_bid=Decimal("1.10000"),
        spread_at_entry=Decimal("0.00020"),
        stop_loss_price=Decimal("1.09900"),
        volume_lots=Decimal("0.01"),
    )
    object.__setattr__(pos, "spread_at_entry", None)
    with pytest.raises(ValueError, match="spread metadata"):
        calculate_broker_open_risk_money([pos], ctx)


def test_public_broker_open_risk_helper_requires_broker_context():
    from risk.position_sizer import calculate_broker_open_risk_money

    with pytest.raises(ValueError, match="BROKER_LOTS_MT5"):
        calculate_broker_open_risk_money([], MonetaryContext(mode=QuantityMode.LEGACY_BASE_UNITS))


def test_broker_sizing_account_risk_limit_integration_with_spread_metadata():
    spec = make_spec()
    spread_pos = _make_broker_position_with_spread(
        position_id=1,
        action="SELL",
        reference_entry_bid=Decimal("1.10000"),
        spread_at_entry=Decimal("0.00100"),
        stop_loss_price=Decimal("1.10100"),
        volume_lots=Decimal("0.20"),
    )
    from risk.position_sizer import calculate_broker_open_risk_money
    from risk.risk_manager import calculate_max_daily_loss, calculate_max_total_open_risk, calculate_max_trade_risk
    from config.broker_spec import floor_volume_to_step

    ctx = MonetaryContext(mode=QuantityMode.BROKER_LOTS_MT5, broker_spec=spec)
    open_risk = calculate_broker_open_risk_money([spread_pos], ctx)
    assert open_risk == Decimal("40.0000000")

    account_balance = Decimal("10000.00")
    starting_balance = Decimal("10000.00")
    lots = calculate_position_size_lots(
        entry_price=Decimal("1.20000"),
        stop_loss_price=Decimal("1.19900"),
        account_balance=account_balance,
        open_positions=[spread_pos],
        daily_loss=Decimal("0.00"),
        starting_balance=starting_balance,
        broker_spec=spec,
    )

    individual = Decimal(str(calculate_max_trade_risk(float(account_balance))))
    total = Decimal(str(calculate_max_total_open_risk(float(account_balance))))
    daily = Decimal(str(calculate_max_daily_loss(float(starting_balance))))
    permitted = min(individual, total - open_risk, daily - open_risk)
    risk_per_lot = Decimal("0.001") * spec.contract_size
    expected = floor_volume_to_step(permitted / risk_per_lot, spec)
    assert lots == expected
    assert lots == Decimal("0.50")


def test_broker_sizing_account_risk_limit_blocks_when_spread_uses_budget():
    spec = make_spec()
    spread_pos = _make_broker_position_with_spread(
        position_id=1,
        action="SELL",
        reference_entry_bid=Decimal("1.10000"),
        spread_at_entry=Decimal("0.00100"),
        stop_loss_price=Decimal("1.10300"),
        volume_lots=Decimal("1.90"),
    )
    # SELL risk = (1.10400-1.10000)*1.90*100000 = 760.00, but total limit is 600 so this alone exceeds; constructor allows, aggregator computes.
    # Use smaller that exactly consumes budget: 1.50 lots => (0.004)*1.5*100000=600
    spread_pos = _make_broker_position_with_spread(
        position_id=1,
        action="SELL",
        reference_entry_bid=Decimal("1.10000"),
        spread_at_entry=Decimal("0.00100"),
        stop_loss_price=Decimal("1.10300"),
        volume_lots=Decimal("1.50"),
    )
    lots = calculate_position_size_lots(
        entry_price=Decimal("1.20000"),
        stop_loss_price=Decimal("1.19900"),
        account_balance=Decimal("10000.00"),
        open_positions=[spread_pos],
        daily_loss=Decimal("0.00"),
        starting_balance=Decimal("10000.00"),
        broker_spec=spec,
    )
    assert lots == Decimal("0")


# ---- Stage 3.4.3c.1: commission-aware broker sizing ----


def _permitted_risk(account_balance, starting_balance, daily_loss, current_open_risk):
    individual = Decimal(str(calculate_max_trade_risk(float(account_balance))))
    total = Decimal(str(calculate_max_total_open_risk(float(account_balance))))
    daily = Decimal(str(calculate_max_daily_loss(float(starting_balance))))
    return min(individual, total - Decimal(str(current_open_risk)), daily - Decimal(str(daily_loss)) - Decimal(str(current_open_risk)))


def _assert_commission_aware_candidate_within_budgets(
    *,
    lots,
    entry_price,
    stop_loss_price,
    account_balance,
    open_positions,
    daily_loss,
    starting_balance,
    spec,
    commission_model,
    action=None,
    spread_model=None,
):
    ctx = MonetaryContext(mode=QuantityMode.BROKER_LOTS_MT5, broker_spec=spec)
    current_open = calculate_broker_open_risk_money(open_positions or [], ctx)
    if spread_model is not None:
        price_risk = calculate_spread_aware_trade_risk_money(
            action=action,
            entry_bid=Decimal(str(entry_price)),
            stop_bid=Decimal(str(stop_loss_price)),
            quantity=lots,
            ctx=ctx,
            spread_model=spread_model,
        )
    else:
        price_risk = calculate_trade_risk_money(
            entry_price=Decimal(str(entry_price)),
            stop_loss_price=Decimal(str(stop_loss_price)),
            quantity=lots,
            ctx=ctx,
        )
    entry_comm = calculate_entry_commission(lots, commission_model)
    exit_comm = calculate_exit_commission(lots, commission_model)
    total = price_risk + entry_comm + exit_comm
    permitted = _permitted_risk(account_balance, starting_balance, daily_loss, current_open)
    assert total <= permitted
    assert total <= Decimal(str(calculate_max_trade_risk(float(account_balance))))
    assert current_open + total <= Decimal(str(calculate_max_total_open_risk(float(account_balance))))
    assert Decimal(str(daily_loss)) + current_open + total <= Decimal(str(calculate_max_daily_loss(float(starting_balance))))
    return total


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(entry_price=1.10000, stop_loss_price=1.09900, account_balance=10000.0, starting_balance=10000.0),
        dict(entry_price=Decimal("1.23456"), stop_loss_price=Decimal("1.23356"), account_balance=Decimal("5000"), daily_loss=Decimal("10"), starting_balance=Decimal("5000")),
    ],
)
def test_commission_aware_no_model_preserves_existing_behavior(kwargs):
    spec = make_spec()
    base = calculate_position_size_lots(broker_spec=spec, **kwargs)
    with_none = calculate_position_size_lots(broker_spec=spec, commission_model=None, account_currency=None, **kwargs)
    with_none_usd = calculate_position_size_lots(broker_spec=spec, commission_model=None, account_currency="USD", **kwargs)
    assert with_none == base
    assert with_none_usd == base


@pytest.mark.parametrize("basis", [CommissionBasis.PER_LOT_PER_SIDE, CommissionBasis.PER_LOT_ROUND_TRIP])
def test_commission_aware_zero_rate_equivalent_to_no_commission(basis):
    spec = make_spec()
    kwargs = dict(
        entry_price=Decimal("1.10000"),
        stop_loss_price=Decimal("1.09900"),
        account_balance=Decimal("10000"),
        starting_balance=Decimal("10000"),
        broker_spec=spec,
    )
    base = calculate_position_size_lots(**kwargs)
    zero_model = CommissionModel(rate=Decimal("0"), currency="USD", basis=basis)
    with_zero = calculate_position_size_lots(**kwargs, commission_model=zero_model)
    with_zero_missing_currency = calculate_position_size_lots(**kwargs, commission_model=zero_model, account_currency=None)
    assert with_zero == base
    assert with_zero_missing_currency == base


@pytest.mark.parametrize(
    "basis,rate,expected_lots",
    [
        (CommissionBasis.PER_LOT_PER_SIDE, Decimal("3.5"), Decimal("0.93")),
        (CommissionBasis.PER_LOT_ROUND_TRIP, Decimal("7"), Decimal("0.93")),
    ],
)
def test_commission_aware_both_bases_include_entry_and_exit_commission(basis, rate, expected_lots):
    spec = make_spec()
    model = CommissionModel(rate=rate, currency="USD", basis=basis)
    kwargs = dict(
        entry_price=Decimal("1.10000"),
        stop_loss_price=Decimal("1.09900"),
        account_balance=Decimal("10000"),
        starting_balance=Decimal("10000"),
        broker_spec=spec,
    )
    base = calculate_position_size_lots(**kwargs)
    lots = calculate_position_size_lots(**kwargs, commission_model=model, account_currency="USD")
    # 0.5% of 10000 = 50 permitted; price risk per lot = 0.001*100000=100 => base 0.50 lots.
    # Commission per lot = 7 (both cases), total per lot = 107, raw 0.467..., floored 0.46.
    assert base == Decimal("0.50")
    assert lots == Decimal("0.46")
    assert lots < base
    _assert_commission_aware_candidate_within_budgets(
        lots=lots,
        entry_price=kwargs["entry_price"],
        stop_loss_price=kwargs["stop_loss_price"],
        account_balance=kwargs["account_balance"],
        open_positions=[],
        daily_loss=Decimal("0"),
        starting_balance=kwargs["starting_balance"],
        spec=spec,
        commission_model=model,
    )


def test_commission_aware_spread_aware_includes_price_risk_and_commission():
    spec = make_spec()
    model = CommissionModel(rate=Decimal("4"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    spread = SpreadModel(Decimal("0.00020"))
    kwargs = dict(
        entry_price=Decimal("1.10000"),
        stop_loss_price=Decimal("1.09900"),
        account_balance=Decimal("10000"),
        starting_balance=Decimal("10000"),
        broker_spec=spec,
        action="BUY",
        spread_model=spread,
    )
    base = calculate_position_size_lots(**kwargs)
    lots = calculate_position_size_lots(**kwargs, commission_model=model, account_currency="USD")
    assert lots < base
    assert lots > 0
    _assert_commission_aware_candidate_within_budgets(
        lots=lots,
        commission_model=model,
        open_positions=[],
        daily_loss=Decimal("0"),
        entry_price=kwargs["entry_price"],
        stop_loss_price=kwargs["stop_loss_price"],
        account_balance=kwargs["account_balance"],
        starting_balance=kwargs["starting_balance"],
        spec=spec,
        action="BUY",
        spread_model=spread,
    )


def test_commission_aware_flooring_and_step_down_respects_budget():
    spec = make_spec()
    # Permitted 5.0 (0.5% of 1000). price risk/lot=100, commission/lot=8, total/lot=108.
    # Raw 0.046..., floored 0.04; candidate cost 4.32 <= 5.0.
    model = CommissionModel(rate=Decimal("4"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    lots = calculate_position_size_lots(
        entry_price=Decimal("1.10000"),
        stop_loss_price=Decimal("1.09900"),
        account_balance=Decimal("1000"),  # max trade risk 5
        starting_balance=Decimal("1000"),
        broker_spec=spec,
        commission_model=model,
        account_currency="USD",
    )
    assert lots == Decimal("0.04")
    _assert_commission_aware_candidate_within_budgets(
        lots=lots,
        entry_price=Decimal("1.10000"),
        stop_loss_price=Decimal("1.09900"),
        account_balance=Decimal("1000"),
        open_positions=[],
        daily_loss=Decimal("0"),
        starting_balance=Decimal("1000"),
        spec=spec,
        commission_model=model,
    )

    # Permitted 10.0 (0.5% of 2000). total/lot 108 => 0.09 lots costs 9.72, 0.10 costs 10.8>10.
    lots2 = calculate_position_size_lots(
        entry_price=Decimal("1.10000"),
        stop_loss_price=Decimal("1.09900"),
        account_balance=Decimal("2000"),
        starting_balance=Decimal("2000"),
        broker_spec=spec,
        commission_model=model,
        account_currency="USD",
    )
    assert lots2 == Decimal("0.09")
    _assert_commission_aware_candidate_within_budgets(
        lots=lots2,
        entry_price=Decimal("1.10000"),
        stop_loss_price=Decimal("1.09900"),
        account_balance=Decimal("2000"),
        open_positions=[],
        daily_loss=Decimal("0"),
        starting_balance=Decimal("2000"),
        spec=spec,
        commission_model=model,
    )


def test_commission_aware_below_minimum_returns_zero():
    spec = make_spec(volume_min=Decimal("0.10"), volume_step=Decimal("0.01"))
    model = CommissionModel(rate=Decimal("4"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    lots = calculate_position_size_lots(
        entry_price=Decimal("1.10000"),
        stop_loss_price=Decimal("1.09900"),
        account_balance=Decimal("1200"),
        starting_balance=Decimal("1200"),
        broker_spec=spec,
        commission_model=model,
        account_currency="USD",
    )
    assert lots == Decimal("0")


def test_commission_aware_max_volume_respected():
    spec = make_spec(volume_max=Decimal("0.50"))
    model = CommissionModel(rate=Decimal("0.1"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    lots = calculate_position_size_lots(
        entry_price=Decimal("1.10000"),
        stop_loss_price=Decimal("1.09950"),
        account_balance=Decimal("100000"),
        starting_balance=Decimal("100000"),
        broker_spec=spec,
        commission_model=model,
        account_currency="USD",
    )
    assert lots == Decimal("0.50")
    _assert_commission_aware_candidate_within_budgets(
        lots=lots,
        entry_price=Decimal("1.10000"),
        stop_loss_price=Decimal("1.09950"),
        account_balance=Decimal("100000"),
        open_positions=[],
        daily_loss=Decimal("0"),
        starting_balance=Decimal("100000"),
        spec=spec,
        commission_model=model,
    )


@pytest.mark.parametrize("account_currency", [None, "", "US", "USDT", "USD1", "1USD", "U$D"])
def test_commission_aware_missing_or_invalid_account_currency_rejected_for_non_zero(account_currency):
    spec = make_spec()
    model = CommissionModel(rate=Decimal("1"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    with pytest.raises(ValueError, match="account_currency"):
        calculate_position_size_lots(
            entry_price=Decimal("1.10000"),
            stop_loss_price=Decimal("1.09900"),
            account_balance=Decimal("10000"),
            starting_balance=Decimal("10000"),
            broker_spec=spec,
            commission_model=model,
            account_currency=account_currency,
        )


def test_commission_aware_currency_mismatch_rejected():
    spec = make_spec()
    model = CommissionModel(rate=Decimal("1"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    with pytest.raises(ValueError, match="commission currency must match account currency"):
        calculate_position_size_lots(
            entry_price=Decimal("1.10000"),
            stop_loss_price=Decimal("1.09900"),
            account_balance=Decimal("10000"),
            starting_balance=Decimal("10000"),
            broker_spec=spec,
            commission_model=model,
            account_currency="EUR",
        )


def test_commission_aware_zero_rate_missing_currency_allowed():
    spec = make_spec()
    model = CommissionModel(rate=Decimal("0"), currency="USD", basis=CommissionBasis.PER_LOT_ROUND_TRIP)
    lots = calculate_position_size_lots(
        entry_price=Decimal("1.10000"),
        stop_loss_price=Decimal("1.09900"),
        account_balance=Decimal("10000"),
        starting_balance=Decimal("10000"),
        broker_spec=spec,
        commission_model=model,
        account_currency=None,
    )
    assert lots == Decimal("0.50")


def test_commission_aware_decimal_precision_exact_boundary():
    spec = make_spec(volume_step=Decimal("0.01"), volume_min=Decimal("0.01"))
    # price risk/lot=100, commission/lot per-side=1, total/lot=101.
    # account 2020 => max trade risk 10.1, raw 0.1 exactly.
    model = CommissionModel(rate=Decimal("0.5"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    lots = calculate_position_size_lots(
        entry_price=Decimal("1.10000"),
        stop_loss_price=Decimal("1.09900"),
        account_balance=Decimal("2020"),
        starting_balance=Decimal("2020"),
        broker_spec=spec,
        commission_model=model,
        account_currency="USD",
    )
    assert lots == Decimal("0.10")
    _assert_commission_aware_candidate_within_budgets(
        lots=lots,
        entry_price=Decimal("1.10000"),
        stop_loss_price=Decimal("1.09900"),
        account_balance=Decimal("2020"),
        open_positions=[],
        daily_loss=Decimal("0"),
        starting_balance=Decimal("2020"),
        spec=spec,
        commission_model=model,
    )

    # Slightly below boundary should step down to 0.09.
    lots2 = calculate_position_size_lots(
        entry_price=Decimal("1.10000"),
        stop_loss_price=Decimal("1.09900"),
        account_balance=Decimal("2019"),
        starting_balance=Decimal("2019"),
        broker_spec=spec,
        commission_model=model,
        account_currency="USD",
    )
    assert lots2 == Decimal("0.09")
    _assert_commission_aware_candidate_within_budgets(
        lots=lots2,
        entry_price=Decimal("1.10000"),
        stop_loss_price=Decimal("1.09900"),
        account_balance=Decimal("2019"),
        open_positions=[],
        daily_loss=Decimal("0"),
        starting_balance=Decimal("2019"),
        spec=spec,
        commission_model=model,
    )


def test_commission_aware_with_existing_open_risk_and_daily_loss():
    spec = make_spec()
    model = CommissionModel(rate=Decimal("4"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    existing = make_broker_position(
        position_id=1,
        entry_price=1.20000,
        stop_loss_price=1.19900,
        volume_lots=Decimal("0.20"),
    )  # open risk 20.0
    lots = calculate_position_size_lots(
        entry_price=Decimal("1.10000"),
        stop_loss_price=Decimal("1.09900"),
        account_balance=Decimal("10000"),  # total-open limit 100
        open_positions=[existing],
        daily_loss=Decimal("70.0"),  # remaining daily 30, remaining open 80, individual 50
        starting_balance=Decimal("10000"),
        broker_spec=spec,
        commission_model=model,
        account_currency="USD",
    )
    assert lots > 0
    _assert_commission_aware_candidate_within_budgets(
        lots=lots,
        entry_price=Decimal("1.10000"),
        stop_loss_price=Decimal("1.09900"),
        account_balance=Decimal("10000"),
        open_positions=[existing],
        daily_loss=Decimal("70.0"),
        starting_balance=Decimal("10000"),
        spec=spec,
        commission_model=model,
    )


def test_commission_aware_invalid_commission_model_type_rejected():
    spec = make_spec()
    with pytest.raises(ValueError, match="commission_model must be a CommissionModel"):
        calculate_position_size_lots(
            entry_price=Decimal("1.10000"),
            stop_loss_price=Decimal("1.09900"),
            account_balance=Decimal("10000"),
            starting_balance=Decimal("10000"),
            broker_spec=spec,
            commission_model=object(),
            account_currency="USD",
        )


def test_commission_aware_zero_rate_mismatched_currency_allowed_no_cost():
    spec = make_spec()
    model = CommissionModel(rate=Decimal("0"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    base = calculate_position_size_lots(
        entry_price=Decimal("1.10000"),
        stop_loss_price=Decimal("1.09900"),
        account_balance=Decimal("10000"),
        starting_balance=Decimal("10000"),
        broker_spec=spec,
    )
    lots = calculate_position_size_lots(
        entry_price=Decimal("1.10000"),
        stop_loss_price=Decimal("1.09900"),
        account_balance=Decimal("10000"),
        starting_balance=Decimal("10000"),
        broker_spec=spec,
        commission_model=model,
        account_currency="EUR",
    )
    assert lots == base


# ---- Stage 3.4.3d.2: remaining stop-exposure helpers ----


def _make_remaining_position(
    *,
    position_id=1,
    action="BUY",
    entry_price=Decimal("1.08000"),
    stop_loss_price=Decimal("1.07900"),
    volume_lots=Decimal("0.10"),
    reference_entry_bid=None,
    spread_at_entry=None,
    commission_model=None,
):
    kwargs = dict(
        position_id=position_id,
        action=action,
        entry_price=Decimal(str(entry_price)),
        stop_loss_price=Decimal(str(stop_loss_price)) if stop_loss_price is not None else None,
        quantity=float(Decimal(str(volume_lots))),
        quantity_mode=QuantityMode.BROKER_LOTS_MT5,
        volume_lots=Decimal(str(volume_lots)),
    )
    if reference_entry_bid is not None or spread_at_entry is not None:
        kwargs["reference_entry_bid"] = Decimal(str(reference_entry_bid))
        kwargs["spread_at_entry"] = Decimal(str(spread_at_entry))
    if commission_model is not None:
        entry_comm = calculate_entry_commission(Decimal(str(volume_lots)), commission_model)
        kwargs["entry_commission_money"] = entry_comm
        kwargs["exit_commission_money"] = Decimal("0")
        kwargs["total_commission_money"] = entry_comm
        kwargs["commission_currency"] = commission_model.currency
        kwargs["commission_basis"] = commission_model.basis
        kwargs["commission_rate"] = commission_model.rate
    return Position(**kwargs)


@pytest.mark.parametrize(
    "action,entry,stop,mark,expected",
    [
        ("BUY", "1.08000", "1.07900", "1.08000", "10.00000"),   # at entry = full risk
        ("BUY", "1.08000", "1.07900", "1.07950", "5.00000"),    # between
        ("BUY", "1.08000", "1.07900", "1.07900", "0"),          # exact stop
        ("BUY", "1.08000", "1.07900", "1.07850", "0"),          # beyond stop clamp
        ("BUY", "1.08000", "1.07900", "1.08100", "20.00000"),   # favorable > initial risk
        ("SELL", "1.08000", "1.08100", "1.08000", "10.00000"),
        ("SELL", "1.08000", "1.08100", "1.08050", "5.00000"),
        ("SELL", "1.08000", "1.08100", "1.08100", "0"),
        ("SELL", "1.08000", "1.08100", "1.08150", "0"),
        ("SELL", "1.08000", "1.08100", "1.07900", "20.00000"),
    ],
)
def test_remaining_stop_exposure_no_spread_buy_sell(action, entry, stop, mark, expected):
    pos = _make_remaining_position(action=action, entry_price=entry, stop_loss_price=stop, volume_lots=Decimal("0.10"))
    got = calculate_broker_position_remaining_stop_exposure_money(pos, Decimal(mark), BROKER_CTX)
    assert got == Decimal(expected)
    assert got >= 0


@pytest.mark.parametrize(
    "action,ref_bid,spread,stop_bid,mark_bid,expected",
    [
        # BUY: effective entry ask=1.08020, stop bid=1.07900, full risk=(0.00120)*0.10*100000=12
        # Mark is BID reference price. At mark==ref_bid (1.08000): gross=-2, stop gross=-12, remaining=10.
        ("BUY", "1.08000", "0.00020", "1.07900", "1.08000", "10.0000000"),
        ("BUY", "1.08000", "0.00020", "1.07900", "1.07960", "6.0000000"),
        ("BUY", "1.08000", "0.00020", "1.07900", "1.07900", "0"),
        ("BUY", "1.08000", "0.00020", "1.07900", "1.07880", "0"),
        ("BUY", "1.08000", "0.00020", "1.07900", "1.08100", "20.0000000"),
        # SELL: effective entry bid=1.08000, stop ask=1.08120, full risk=12
        ("SELL", "1.08000", "0.00020", "1.08100", "1.08000", "10.0000000"),
        ("SELL", "1.08000", "0.00020", "1.08100", "1.08060", "4.0000000"),
        ("SELL", "1.08000", "0.00020", "1.08100", "1.08100", "0"),
        ("SELL", "1.08000", "0.00020", "1.08100", "1.08120", "0"),
        ("SELL", "1.08000", "0.00020", "1.08100", "1.07900", "20.0000000"),
    ],
)
def test_remaining_stop_exposure_spread_aware_buy_sell(action, ref_bid, spread, stop_bid, mark_bid, expected):
    pos = _make_remaining_position(
        action=action,
        entry_price=Decimal(ref_bid) + (Decimal(spread) if action == "BUY" else Decimal("0")),
        stop_loss_price=stop_bid,
        volume_lots=Decimal("0.10"),
        reference_entry_bid=ref_bid,
        spread_at_entry=spread,
    )
    got = calculate_broker_position_remaining_stop_exposure_money(pos, Decimal(mark_bid), BROKER_CTX)
    assert got == Decimal(expected)
    assert got >= 0


def test_remaining_stop_exposure_favorable_mark_can_exceed_initial_risk_no_spread():
    pos = _make_remaining_position(action="BUY", entry_price="1.08000", stop_loss_price="1.07900", volume_lots=Decimal("0.10"))
    initial = calculate_broker_position_remaining_stop_exposure_money(pos, Decimal("1.08000"), BROKER_CTX)
    favorable = calculate_broker_position_remaining_stop_exposure_money(pos, Decimal("1.08200"), BROKER_CTX)
    assert initial == Decimal("10.00000")
    assert favorable == Decimal("30.00000")
    assert favorable > initial


def test_remaining_stop_exposure_stop_direction_validation_no_spread():
    bad_buy = _make_remaining_position(action="BUY", entry_price="1.08000", stop_loss_price="1.08100")
    bad_sell = _make_remaining_position(action="SELL", entry_price="1.08000", stop_loss_price="1.07900")
    with pytest.raises(ValueError):
        calculate_broker_position_remaining_stop_exposure_money(bad_buy, Decimal("1.08000"), BROKER_CTX)
    with pytest.raises(ValueError):
        calculate_broker_position_remaining_stop_exposure_money(bad_sell, Decimal("1.08000"), BROKER_CTX)


def test_remaining_stop_exposure_stop_direction_validation_spread_aware():
        # BUY stop bid at/equal effective entry ask is invalid
        bad_buy = _make_remaining_position(
            action="BUY",
            entry_price="1.08020",
            stop_loss_price="1.08020",
            reference_entry_bid="1.08000",
            spread_at_entry="0.00020",
        )
        # SELL stop ask = stop_bid + spread = 1.07990, not above entry bid 1.08000
        bad_sell = _make_remaining_position(
            action="SELL",
            entry_price="1.08000",
            stop_loss_price="1.07970",
            reference_entry_bid="1.08000",
            spread_at_entry="0.00020",
        )
        with pytest.raises(ValueError, match="stop_bid must be below effective entry ask|Stop-loss"):
            calculate_broker_position_remaining_stop_exposure_money(bad_buy, Decimal("1.08000"), BROKER_CTX)
        with pytest.raises(ValueError, match="stop ask must be above effective entry bid|Stop-loss"):
            calculate_broker_position_remaining_stop_exposure_money(bad_sell, Decimal("1.08000"), BROKER_CTX)


@pytest.mark.parametrize("basis", [CommissionBasis.PER_LOT_PER_SIDE, CommissionBasis.PER_LOT_ROUND_TRIP])
def test_remaining_stop_exposure_commission_bearing_unchanged(basis):
    model = CommissionModel(rate=Decimal("3.5"), currency="USD", basis=basis)
    no_comm = _make_remaining_position(action="BUY", entry_price="1.08000", stop_loss_price="1.07900", volume_lots=Decimal("0.10"))
    with_comm = _make_remaining_position(
        action="BUY", entry_price="1.08000", stop_loss_price="1.07900", volume_lots=Decimal("0.10"), commission_model=model
    )
    for mark in ["1.08000", "1.07950", "1.07900", "1.07850", "1.08100"]:
        a = calculate_broker_position_remaining_stop_exposure_money(no_comm, Decimal(mark), BROKER_CTX)
        b = calculate_broker_position_remaining_stop_exposure_money(with_comm, Decimal(mark), BROKER_CTX)
        assert a == b


def test_remaining_stop_exposure_zero_rate_commission_unchanged():
    model = CommissionModel(rate=Decimal("0"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    pos = _make_remaining_position(action="SELL", entry_price="1.08000", stop_loss_price="1.08100", volume_lots=Decimal("0.10"), commission_model=model)
    assert calculate_broker_position_remaining_stop_exposure_money(pos, Decimal("1.08050"), BROKER_CTX) == Decimal("5.00000")


@pytest.mark.parametrize("bad_price", [0, -1, Decimal("0"), Decimal("-1"), float("nan"), float("inf"), True, "abc", None, []])
def test_remaining_stop_exposure_invalid_current_price_rejected(bad_price):
    pos = _make_remaining_position()
    with pytest.raises((ValueError, TypeError)):
        calculate_broker_position_remaining_stop_exposure_money(pos, bad_price, BROKER_CTX)


def test_remaining_stop_exposure_invalid_context_rejected():
    pos = _make_remaining_position()
    with pytest.raises(ValueError):
        calculate_broker_position_remaining_stop_exposure_money(pos, Decimal("1.08000"), MonetaryContext(mode=QuantityMode.LEGACY_BASE_UNITS))
    with pytest.raises(ValueError):
        calculate_broker_remaining_stop_exposure_money([pos], Decimal("1.08000"), MonetaryContext(mode=QuantityMode.LEGACY_BASE_UNITS))


def test_remaining_stop_exposure_missing_stop_loss_rejected():
    pos = _make_remaining_position(stop_loss_price=None)
    object.__setattr__(pos, "stop_loss_price", None)
    with pytest.raises(ValueError, match="no recorded stop-loss"):
        calculate_broker_position_remaining_stop_exposure_money(pos, Decimal("1.08000"), BROKER_CTX)


def test_remaining_stop_exposure_invalid_position_state_rejected():
    legacy = make_legacy_position()
    with pytest.raises(ValueError):
        calculate_broker_position_remaining_stop_exposure_money(legacy, Decimal("1.08000"), BROKER_CTX)
    corrupted = _make_remaining_position()
    object.__setattr__(corrupted, "volume_lots", Decimal("-1"))
    with pytest.raises(ValueError):
        calculate_broker_position_remaining_stop_exposure_money(corrupted, Decimal("1.08000"), BROKER_CTX)


def test_remaining_stop_exposure_aggregate_empty_and_multiple():
    assert calculate_broker_remaining_stop_exposure_money([], Decimal("1.08000"), BROKER_CTX) == Decimal("0")
    p1 = _make_remaining_position(position_id=1, action="BUY", entry_price="1.08000", stop_loss_price="1.07900", volume_lots=Decimal("0.10"))
    p2 = _make_remaining_position(position_id=2, action="SELL", entry_price="1.08000", stop_loss_price="1.08100", volume_lots=Decimal("0.10"))
    beyond = _make_remaining_position(position_id=3, action="BUY", entry_price="1.08000", stop_loss_price="1.07900", volume_lots=Decimal("0.10"))
    # mark 1.07950: p1 between => 5, p2 favorable => 15. Use separate beyond check.
    total = calculate_broker_remaining_stop_exposure_money([p1, p2], Decimal("1.07950"), BROKER_CTX)
    assert total == Decimal("20.00000")
    # beyond-stop position contributes zero and must not reduce aggregate.
    total_with_beyond = calculate_broker_remaining_stop_exposure_money([p1, p2, beyond], Decimal("1.07850"), BROKER_CTX)
    # at 1.07850: p1 beyond =>0, p2 very favorable =>25, beyond beyond =>0
    assert total_with_beyond == Decimal("25.00000")


def test_remaining_stop_exposure_beyond_stop_does_not_reduce_aggregate():
    normal = _make_remaining_position(position_id=1, action="BUY", entry_price="1.08000", stop_loss_price="1.07900", volume_lots=Decimal("0.10"))
    beyond = _make_remaining_position(position_id=2, action="BUY", entry_price="1.08000", stop_loss_price="1.07900", volume_lots=Decimal("0.10"))
    at_stop = calculate_broker_remaining_stop_exposure_money([normal], Decimal("1.07900"), BROKER_CTX)
    with_beyond = calculate_broker_remaining_stop_exposure_money([normal, beyond], Decimal("1.07800"), BROKER_CTX)
    # normal beyond stop =>0, beyond also 0
    assert at_stop == Decimal("0")
    assert with_beyond == Decimal("0")
    # mixed: one between, one beyond stop at mark 1.07850
    between = _make_remaining_position(position_id=3, action="BUY", entry_price="1.08000", stop_loss_price="1.07900", volume_lots=Decimal("0.10"))
    mixed = calculate_broker_remaining_stop_exposure_money(
        [between, beyond], Decimal("1.07850"), BROKER_CTX
    )
    only_between = calculate_broker_remaining_stop_exposure_money(
        [between], Decimal("1.07850"), BROKER_CTX
    )
    assert only_between == Decimal("0")  # beyond stop itself clamps
    assert mixed == Decimal("0")


def test_remaining_stop_exposure_read_only_and_no_mutation():
    pos = _make_remaining_position()
    snap = (
        pos.position_id, pos.action, pos.entry_price, pos.stop_loss_price, pos.quantity,
        pos.quantity_mode, pos.volume_lots, pos.reference_entry_bid, pos.spread_at_entry,
        pos.entry_commission_money, pos.exit_commission_money, pos.total_commission_money,
        pos.commission_currency, pos.commission_basis, pos.commission_rate,
    )
    _ = calculate_broker_position_remaining_stop_exposure_money(pos, Decimal("1.07950"), BROKER_CTX)
    _ = calculate_broker_remaining_stop_exposure_money([pos], Decimal("1.07950"), BROKER_CTX)
    snap2 = (
        pos.position_id, pos.action, pos.entry_price, pos.stop_loss_price, pos.quantity,
        pos.quantity_mode, pos.volume_lots, pos.reference_entry_bid, pos.spread_at_entry,
        pos.entry_commission_money, pos.exit_commission_money, pos.total_commission_money,
        pos.commission_currency, pos.commission_basis, pos.commission_rate,
    )
    assert snap == snap2


def test_remaining_stop_exposure_existing_full_open_risk_unchanged():
    pos = _make_remaining_position(action="BUY", entry_price="1.08000", stop_loss_price="1.07900", volume_lots=Decimal("0.10"))
    before = calculate_broker_open_risk_money([pos], BROKER_CTX)
    _ = calculate_broker_position_remaining_stop_exposure_money(pos, Decimal("1.07950"), BROKER_CTX)
    _ = calculate_broker_remaining_stop_exposure_money([pos], Decimal("1.07950"), BROKER_CTX)
    after = calculate_broker_open_risk_money([pos], BROKER_CTX)
    assert before == after == Decimal("10.00000")


# ---- Stage 3.4.3d.4.1: optional remaining daily risk budget ----


def test_remaining_daily_risk_budget_none_preserves_existing_behavior():
    spec = make_spec()
    kwargs = dict(
        entry_price=Decimal("1.10000"),
        stop_loss_price=Decimal("1.09900"),
        account_balance=Decimal("10000"),
        open_positions=[],
        daily_loss=Decimal("30"),
        starting_balance=Decimal("10000"),
        broker_spec=spec,
    )
    base = calculate_position_size_lots(**kwargs)
    with_none = calculate_position_size_lots(**kwargs, remaining_daily_risk_budget=None)
    assert with_none == base


def test_remaining_daily_risk_budget_limits_automatic_sizing():
    spec = make_spec()
    kwargs = dict(
        entry_price=Decimal("1.10000"),
        stop_loss_price=Decimal("1.09900"),
        account_balance=Decimal("10000"),  # individual 50, total 100, daily 100
        open_positions=[],
        daily_loss=Decimal("0"),
        starting_balance=Decimal("10000"),
        broker_spec=spec,
    )
    base = calculate_position_size_lots(**kwargs)
    limited = calculate_position_size_lots(**kwargs, remaining_daily_risk_budget=Decimal("20"))
    assert base == Decimal("0.50")
    assert limited == Decimal("0.20")


def test_remaining_daily_risk_budget_not_reduced_by_daily_loss_or_full_open_risk_again():
    spec = make_spec()
    existing = make_broker_position(
        position_id=1,
        entry_price=1.20000,
        stop_loss_price=1.19900,
        volume_lots=Decimal("0.50"),
    )  # full open risk = 50 USD
    kwargs = dict(
        entry_price=Decimal("1.10000"),
        stop_loss_price=Decimal("1.09900"),
        account_balance=Decimal("10000"),  # individual 50, total 100, legacy daily remaining 20
        open_positions=[existing],
        daily_loss=Decimal("30"),
        starting_balance=Decimal("10000"),
        broker_spec=spec,
    )
    legacy = calculate_position_size_lots(**kwargs)
    # Supplied budget is already remaining daily risk; do not subtract daily_loss or open risk again.
    with_budget = calculate_position_size_lots(**kwargs, remaining_daily_risk_budget=Decimal("40"))
    assert legacy == Decimal("0.20")
    assert with_budget == Decimal("0.40")


def test_remaining_daily_risk_budget_still_enforces_individual_and_total_open_risk():
    spec = make_spec()
    existing = make_broker_position(
        position_id=1,
        entry_price=1.20000,
        stop_loss_price=1.19900,
        volume_lots=Decimal("0.90"),
    )  # open risk 90, remaining total-open 10
    limited_by_total = calculate_position_size_lots(
        entry_price=Decimal("1.10000"),
        stop_loss_price=Decimal("1.09900"),
        account_balance=Decimal("10000"),
        open_positions=[existing],
        daily_loss=Decimal("0"),
        starting_balance=Decimal("10000"),
        broker_spec=spec,
        remaining_daily_risk_budget=Decimal("50"),
    )
    assert limited_by_total == Decimal("0.10")

    limited_by_individual = calculate_position_size_lots(
        entry_price=Decimal("1.10000"),
        stop_loss_price=Decimal("1.09900"),
        account_balance=Decimal("10000"),
        open_positions=[],
        daily_loss=Decimal("0"),
        starting_balance=Decimal("10000"),
        broker_spec=spec,
        remaining_daily_risk_budget=Decimal("80"),
    )
    assert limited_by_individual == Decimal("0.50")


def test_remaining_daily_risk_budget_commission_aware_includes_entry_and_exit_once():
    spec = make_spec()
    model = CommissionModel(rate=Decimal("4"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    lots = calculate_position_size_lots(
        entry_price=Decimal("1.10000"),
        stop_loss_price=Decimal("1.09900"),
        account_balance=Decimal("10000"),
        open_positions=[],
        daily_loss=Decimal("0"),
        starting_balance=Decimal("10000"),
        broker_spec=spec,
        commission_model=model,
        account_currency="USD",
        remaining_daily_risk_budget=Decimal("10.8"),
    )
    # price risk/lot=100, commission/lot=8, total/lot=108. 0.10 lots costs 10.8 exactly.
    assert lots == Decimal("0.10")
    _assert_commission_aware_candidate_within_budgets(
        lots=lots,
        entry_price=Decimal("1.10000"),
        stop_loss_price=Decimal("1.09900"),
        account_balance=Decimal("10000"),
        open_positions=[],
        daily_loss=Decimal("0"),
        starting_balance=Decimal("10000"),
        spec=spec,
        commission_model=model,
    )


@pytest.mark.parametrize("budget", [Decimal("0"), 0, 0.0])
def test_remaining_daily_risk_budget_zero_rejects_positive_sizing(budget):
    spec = make_spec()
    lots = calculate_position_size_lots(
        entry_price=Decimal("1.10000"),
        stop_loss_price=Decimal("1.09900"),
        account_balance=Decimal("10000"),
        open_positions=[],
        daily_loss=Decimal("0"),
        starting_balance=Decimal("10000"),
        broker_spec=spec,
        remaining_daily_risk_budget=budget,
    )
    assert lots == Decimal("0")


def test_remaining_daily_risk_budget_exact_boundary_accepted_and_below_rejected():
    spec = make_spec()
    exact = calculate_position_size_lots(
        entry_price=Decimal("1.10000"),
        stop_loss_price=Decimal("1.09900"),
        account_balance=Decimal("10000"),
        open_positions=[],
        daily_loss=Decimal("0"),
        starting_balance=Decimal("10000"),
        broker_spec=spec,
        remaining_daily_risk_budget=Decimal("10"),
    )
    below = calculate_position_size_lots(
        entry_price=Decimal("1.10000"),
        stop_loss_price=Decimal("1.09900"),
        account_balance=Decimal("10000"),
        open_positions=[],
        daily_loss=Decimal("0"),
        starting_balance=Decimal("10000"),
        broker_spec=spec,
        remaining_daily_risk_budget=Decimal("9.99"),
    )
    assert exact == Decimal("0.10")
    assert below == Decimal("0.09")


@pytest.mark.parametrize("bad_budget", [True, False, -1, Decimal("-0.01"), float("nan"), float("inf"), float("-inf"), "abc", [], {}])
def test_remaining_daily_risk_budget_invalid_values_rejected(bad_budget):
    spec = make_spec()
    with pytest.raises(ValueError):
        calculate_position_size_lots(
            entry_price=Decimal("1.10000"),
            stop_loss_price=Decimal("1.09900"),
            account_balance=Decimal("10000"),
            open_positions=[],
            daily_loss=Decimal("0"),
            starting_balance=Decimal("10000"),
            broker_spec=spec,
            remaining_daily_risk_budget=bad_budget,
        )
