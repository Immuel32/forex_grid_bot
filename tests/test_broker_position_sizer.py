from decimal import Decimal, ROUND_HALF_EVEN, getcontext, localcontext

import pytest

from config.broker_spec import EURUSDm_EXNESS_STANDARD_SPEC, BrokerSymbolSpec
from portfolio.account_manager import Position
from risk.monetary import MonetaryContext, QuantityMode
from risk.position_sizer import calculate_position_size, calculate_position_size_lots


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
