from decimal import Decimal, ROUND_HALF_EVEN, getcontext, localcontext

import pytest

from config.broker_spec import EURUSDm_EXNESS_STANDARD_SPEC, BrokerSymbolSpec
from config.spread import SpreadModel
from risk.monetary import (
    MonetaryContext,
    QuantityMode,
    calculate_pnl_money,
    calculate_spread_aware_pnl_money,
    calculate_spread_aware_trade_risk_money,
    calculate_trade_risk_money,
    validate_monetary_context,
)


LEGACY_CTX = MonetaryContext(mode=QuantityMode.LEGACY_BASE_UNITS)
BROKER_CTX = MonetaryContext(
    mode=QuantityMode.BROKER_LOTS_MT5,
    broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
)


def test_buy_profit_broker_lots():
    pnl = calculate_pnl_money("BUY", 1.10000, 1.10010, Decimal("0.10"), BROKER_CTX)
    assert pnl == Decimal("1.00000")


def test_buy_loss_broker_lots():
    pnl = calculate_pnl_money("BUY", 1.10010, 1.10000, Decimal("0.10"), BROKER_CTX)
    assert pnl == Decimal("-1.00000")


def test_sell_profit_broker_lots():
    pnl = calculate_pnl_money("SELL", 1.10010, 1.10000, Decimal("0.10"), BROKER_CTX)
    assert pnl == Decimal("1.00000")


def test_sell_loss_broker_lots():
    pnl = calculate_pnl_money("SELL", 1.10000, 1.10010, Decimal("0.10"), BROKER_CTX)
    assert pnl == Decimal("-1.00000")


def test_zero_price_movement_broker_lots():
    pnl = calculate_pnl_money("BUY", 1.10000, 1.10000, Decimal("1.00"), BROKER_CTX)
    risk = calculate_trade_risk_money(1.10000, 1.10000, Decimal("1.00"), BROKER_CTX)
    assert pnl == Decimal("0")
    assert risk == Decimal("0")


def test_contract_size_multiplication_broker_lots():
    # 0.0010 price move * 0.01 lots * 100000 contract = 1 USD
    pnl = calculate_pnl_money("BUY", 1.08000, 1.08100, Decimal("0.01"), BROKER_CTX)
    risk = calculate_trade_risk_money(1.08000, 1.07900, Decimal("0.01"), BROKER_CTX)
    assert pnl == Decimal("1.00")
    assert risk == Decimal("1.00")


def test_decimal_determinism_broker_lots():
    # Float inputs are converted via Decimal(str(value)) for deterministic behavior.
    raw_entry = 0.1 + 0.2  # binary float artifact
    expected_entry = Decimal(str(raw_entry))

    pnl = calculate_pnl_money("BUY", raw_entry, 0.3001, 0.01, BROKER_CTX)
    risk = calculate_trade_risk_money(raw_entry, 0.3000, 0.01, BROKER_CTX)

    assert pnl == (Decimal("0.3001") - expected_entry) * Decimal("0.01") * Decimal("100000")
    assert risk == abs(expected_entry - Decimal("0.3000")) * Decimal("0.01") * Decimal("100000")
    # Same inputs produce same outputs deterministically.
    assert pnl == calculate_pnl_money("BUY", raw_entry, 0.3001, 0.01, BROKER_CTX)


@pytest.mark.parametrize("quantity", [0, -0.01, Decimal("0"), Decimal("-1")])
def test_invalid_quantity_rejected(quantity):
    with pytest.raises(ValueError, match="quantity must be greater than zero"):
        calculate_pnl_money("BUY", 1.1, 1.2, quantity, BROKER_CTX)
    with pytest.raises(ValueError, match="quantity must be greater than zero"):
        calculate_trade_risk_money(1.1, 1.0, quantity, BROKER_CTX)


@pytest.mark.parametrize(
    "entry, exit_or_stop",
    [(0, 1.1), (-1.0, 1.1), (1.1, 0), (1.1, -1.0)],
)
def test_invalid_prices_rejected(entry, exit_or_stop):
    with pytest.raises(ValueError, match="greater than zero"):
        calculate_pnl_money("BUY", entry, exit_or_stop, Decimal("0.01"), BROKER_CTX)
    with pytest.raises(ValueError, match="greater than zero"):
        calculate_trade_risk_money(entry, exit_or_stop, Decimal("0.01"), BROKER_CTX)


@pytest.mark.parametrize(
    "bad_value",
    [float("nan"), float("inf"), float("-inf"), Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity")],
)
def test_non_finite_values_rejected(bad_value):
    with pytest.raises(ValueError, match="must be a finite number"):
        calculate_pnl_money("BUY", bad_value, 1.1, Decimal("0.01"), BROKER_CTX)
    with pytest.raises(ValueError, match="must be a finite number"):
        calculate_pnl_money("BUY", 1.1, bad_value, Decimal("0.01"), BROKER_CTX)
    with pytest.raises(ValueError, match="must be a finite number"):
        calculate_pnl_money("BUY", 1.1, 1.2, bad_value, BROKER_CTX)


def test_missing_broker_spec_rejected():
    ctx = MonetaryContext(mode=QuantityMode.BROKER_LOTS_MT5, broker_spec=None)
    with pytest.raises(ValueError, match="broker_spec is required"):
        validate_monetary_context(ctx)
    with pytest.raises(ValueError, match="broker_spec is required"):
        calculate_pnl_money("BUY", 1.1, 1.2, Decimal("0.01"), ctx)


def test_incorrect_monetary_context_rejected():
    with pytest.raises(ValueError, match="Monetary context must be a MonetaryContext"):
        validate_monetary_context("not-a-context")  # type: ignore[arg-type]

    bad_mode_ctx = MonetaryContext.__new__(MonetaryContext)
    object.__setattr__(bad_mode_ctx, "mode", "BROKER_LOTS_MT5")
    object.__setattr__(bad_mode_ctx, "broker_spec", EURUSDm_EXNESS_STANDARD_SPEC)
    with pytest.raises(ValueError, match="Quantity mode must be a valid QuantityMode"):
        validate_monetary_context(bad_mode_ctx)

    bad_spec_ctx = MonetaryContext(mode=QuantityMode.BROKER_LOTS_MT5, broker_spec=object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="broker_spec must be a BrokerSymbolSpec"):
        validate_monetary_context(bad_spec_ctx)


def test_legacy_calculation_equivalence():
    # Legacy behavior must remain: directional delta * base-unit quantity.
    buy = calculate_pnl_money("BUY", 1.08000, 1.08010, 1000, LEGACY_CTX)
    sell = calculate_pnl_money("SELL", 1.08000, 1.07990, 1000, LEGACY_CTX)
    risk = calculate_trade_risk_money(1.08000, 1.07900, 1000, LEGACY_CTX)
    assert buy == Decimal("0.10000")
    assert sell == Decimal("0.10000")
    assert risk == Decimal("1.00000")


def test_legacy_mode_does_not_require_broker_spec():
    ctx = MonetaryContext(mode=QuantityMode.LEGACY_BASE_UNITS, broker_spec=None)
    assert validate_monetary_context(ctx) == ctx
    assert calculate_pnl_money("BUY", 1.0, 1.1, 2, ctx) == Decimal("0.2")


def test_local_decimal_context_not_modified():
    original_prec = getcontext().prec
    original_rounding = getcontext().rounding
    with localcontext() as ctx:
        ctx.prec = 5
        ctx.rounding = ROUND_HALF_EVEN
        calculate_pnl_money("BUY", 1.10000, 1.10010, Decimal("0.10"), BROKER_CTX)
        calculate_trade_risk_money(1.10000, 1.09990, Decimal("0.10"), BROKER_CTX)
        assert getcontext().prec == 5
        assert getcontext().rounding == ROUND_HALF_EVEN
    assert getcontext().prec == original_prec
    assert getcontext().rounding == original_rounding


def test_verified_eurusd_spec_constant():
    spec = EURUSDm_EXNESS_STANDARD_SPEC
    assert isinstance(spec, BrokerSymbolSpec)
    assert spec.symbol == "EURUSDm"
    assert spec.contract_size == Decimal("100000")
    assert spec.volume_min == Decimal("0.01")
    assert spec.volume_max == Decimal("200")
    assert spec.volume_step == Decimal("0.01")
    assert spec.base_currency == "EUR"
    assert spec.quote_currency == "USD"
    assert spec.profit_currency == "USD"
    # Tick size/value are intentionally unverified and not present on spec.
    assert not hasattr(spec, "tick_size")
    assert not hasattr(spec, "tick_value")


def test_invalid_action_rejected():
    with pytest.raises(ValueError, match="Action must be BUY or SELL"):
        calculate_pnl_money("HOLD", 1.1, 1.2, Decimal("0.01"), BROKER_CTX)
    with pytest.raises(ValueError, match="Action must be BUY or SELL"):
        calculate_pnl_money("", 1.1, 1.2, Decimal("0.01"), LEGACY_CTX)


def test_boolean_inputs_rejected_monetary():
    with pytest.raises(ValueError, match="must be a finite number"):
        calculate_pnl_money("BUY", True, 1.2, Decimal("0.01"), BROKER_CTX)
    with pytest.raises(ValueError, match="must be a finite number"):
        calculate_pnl_money("BUY", 1.1, False, Decimal("0.01"), BROKER_CTX)
    with pytest.raises(ValueError, match="quantity must be greater than zero|must be a finite number"):
        calculate_pnl_money("BUY", 1.1, 1.2, True, BROKER_CTX)
    with pytest.raises(ValueError, match="must be a finite number"):
        calculate_trade_risk_money(True, 1.0, Decimal("0.01"), BROKER_CTX)


def test_non_numeric_inputs_rejected_monetary():
    with pytest.raises(ValueError, match="must be a finite number"):
        calculate_pnl_money("BUY", "abc", 1.2, Decimal("0.01"), BROKER_CTX)
    with pytest.raises(ValueError, match="must be a finite number"):
        calculate_pnl_money("BUY", 1.1, None, Decimal("0.01"), BROKER_CTX)
    with pytest.raises(ValueError, match="must be a finite number"):
        calculate_trade_risk_money(1.1, 1.0, [0.01], BROKER_CTX)


# --- Stage 3.3.3a: spread-aware monetary/risk primitives ---


ZERO_SPREAD = SpreadModel(Decimal("0"))
SPREAD_2PIP = SpreadModel(Decimal("0.00020"))


def test_spread_aware_buy_pnl_broker():
    pnl = calculate_spread_aware_pnl_money(
        "BUY", Decimal("1.10000"), Decimal("1.10050"), Decimal("0.10"), BROKER_CTX, SPREAD_2PIP
    )
    # effective entry=1.10020, effective exit=1.10050, delta=0.00030
    assert pnl == Decimal("3.00000")


def test_spread_aware_sell_pnl_broker():
    pnl = calculate_spread_aware_pnl_money(
        "SELL", Decimal("1.10050"), Decimal("1.10000"), Decimal("0.10"), BROKER_CTX, SPREAD_2PIP
    )
    # effective entry=1.10050, effective exit=1.10020, delta=0.00030
    assert pnl == Decimal("3.00000")


def test_spread_aware_buy_risk_broker():
    risk = calculate_spread_aware_trade_risk_money(
        "BUY", Decimal("1.10000"), Decimal("1.09900"), Decimal("0.10"), BROKER_CTX, SPREAD_2PIP
    )
    # effective entry=1.10020, stop=1.09900, distance=0.00120
    assert risk == Decimal("12.00000")


def test_spread_aware_sell_risk_broker():
    risk = calculate_spread_aware_trade_risk_money(
        "SELL", Decimal("1.10000"), Decimal("1.10100"), Decimal("0.10"), BROKER_CTX, SPREAD_2PIP
    )
    # effective entry=1.10000, effective stop=1.10120, distance=0.00120
    assert risk == Decimal("12.00000")


@pytest.mark.parametrize("action,entry,exit_or_stop,qty", [
    ("BUY", Decimal("1.10000"), Decimal("1.10030"), Decimal("0.10")),
    ("SELL", Decimal("1.10030"), Decimal("1.10000"), Decimal("0.10")),
])
def test_zero_spread_pnl_equivalence_with_existing(action, entry, exit_or_stop, qty):
    spread_aware = calculate_spread_aware_pnl_money(
        action, entry, exit_or_stop, qty, BROKER_CTX, ZERO_SPREAD
    )
    existing = calculate_pnl_money(action, entry, exit_or_stop, qty, BROKER_CTX)
    assert spread_aware == existing


@pytest.mark.parametrize("action,entry,stop,qty", [
    ("BUY", Decimal("1.10000"), Decimal("1.09900"), Decimal("0.10")),
    ("SELL", Decimal("1.10000"), Decimal("1.10100"), Decimal("0.10")),
])
def test_zero_spread_risk_equivalence_with_existing(action, entry, stop, qty):
    spread_aware = calculate_spread_aware_trade_risk_money(
        action, entry, stop, qty, BROKER_CTX, ZERO_SPREAD
    )
    existing = calculate_trade_risk_money(entry, stop, qty, BROKER_CTX)
    assert spread_aware == existing


def test_different_spreads_produce_different_results():
    small = SpreadModel(Decimal("0.00010"))
    large = SpreadModel(Decimal("0.00030"))
    pnl_small = calculate_spread_aware_pnl_money(
        "BUY", Decimal("1.10000"), Decimal("1.10050"), Decimal("0.10"), BROKER_CTX, small
    )
    pnl_large = calculate_spread_aware_pnl_money(
        "BUY", Decimal("1.10000"), Decimal("1.10050"), Decimal("0.10"), BROKER_CTX, large
    )
    risk_small = calculate_spread_aware_trade_risk_money(
        "BUY", Decimal("1.10000"), Decimal("1.09900"), Decimal("0.10"), BROKER_CTX, small
    )
    risk_large = calculate_spread_aware_trade_risk_money(
        "BUY", Decimal("1.10000"), Decimal("1.09900"), Decimal("0.10"), BROKER_CTX, large
    )
    assert pnl_small > pnl_large
    assert risk_large > risk_small
    assert pnl_small - pnl_large == Decimal("2.00000")  # 0.00020 spread diff * 0.1 * 100000
    assert risk_large - risk_small == Decimal("2.00000")


@pytest.mark.parametrize("bad_action", ["HOLD", "", None, 1, True])
def test_spread_aware_invalid_action_rejected(bad_action):
    with pytest.raises(ValueError, match="Action must be BUY or SELL"):
        calculate_spread_aware_pnl_money(
            bad_action, Decimal("1.1"), Decimal("1.2"), Decimal("0.01"), BROKER_CTX, SPREAD_2PIP
        )
    with pytest.raises(ValueError, match="Action must be BUY or SELL"):
        calculate_spread_aware_trade_risk_money(
            bad_action, Decimal("1.1"), Decimal("1.0"), Decimal("0.01"), BROKER_CTX, SPREAD_2PIP
        )


@pytest.mark.parametrize("bad_price", [0, -1, Decimal("0"), Decimal("-1"), float("nan"), float("inf"), True, "abc"])
def test_spread_aware_invalid_prices_rejected(bad_price):
    with pytest.raises(ValueError):
        calculate_spread_aware_pnl_money(
            "BUY", bad_price, Decimal("1.2"), Decimal("0.01"), BROKER_CTX, SPREAD_2PIP
        )
    with pytest.raises(ValueError):
        calculate_spread_aware_pnl_money(
            "BUY", Decimal("1.1"), bad_price, Decimal("0.01"), BROKER_CTX, SPREAD_2PIP
        )
    with pytest.raises(ValueError):
        calculate_spread_aware_trade_risk_money(
            "BUY", bad_price, Decimal("1.0"), Decimal("0.01"), BROKER_CTX, SPREAD_2PIP
        )


@pytest.mark.parametrize("bad_qty", [0, -1, Decimal("0"), Decimal("-1"), float("nan"), float("inf"), True, "abc"])
def test_spread_aware_invalid_quantity_rejected(bad_qty):
    with pytest.raises(ValueError):
        calculate_spread_aware_pnl_money(
            "BUY", Decimal("1.1"), Decimal("1.2"), bad_qty, BROKER_CTX, SPREAD_2PIP
        )
    with pytest.raises(ValueError):
        calculate_spread_aware_trade_risk_money(
            "BUY", Decimal("1.1"), Decimal("1.0"), bad_qty, BROKER_CTX, SPREAD_2PIP
        )


def test_spread_aware_invalid_monetary_context_rejected():
    with pytest.raises(ValueError, match="Monetary context must be a MonetaryContext"):
        calculate_spread_aware_pnl_money(
            "BUY", Decimal("1.1"), Decimal("1.2"), Decimal("0.01"), "bad", SPREAD_2PIP  # type: ignore[arg-type]
        )
    bad_ctx = MonetaryContext(mode=QuantityMode.BROKER_LOTS_MT5, broker_spec=None)
    with pytest.raises(ValueError, match="broker_spec is required"):
        calculate_spread_aware_trade_risk_money(
            "BUY", Decimal("1.1"), Decimal("1.0"), Decimal("0.01"), bad_ctx, SPREAD_2PIP
        )


def test_spread_aware_invalid_spread_model_rejected():
    with pytest.raises(ValueError, match="spread_model must be a SpreadModel"):
        calculate_spread_aware_pnl_money(
            "BUY", Decimal("1.1"), Decimal("1.2"), Decimal("0.01"), BROKER_CTX, None
        )
    with pytest.raises(ValueError, match="spread_model must be a SpreadModel"):
        calculate_spread_aware_trade_risk_money(
            "BUY", Decimal("1.1"), Decimal("1.0"), Decimal("0.01"), BROKER_CTX, Decimal("0.0002")
        )


def test_spread_aware_legacy_quantity_mode():
    pnl = calculate_spread_aware_pnl_money(
        "BUY", Decimal("1.10000"), Decimal("1.10050"), 1000, LEGACY_CTX, SPREAD_2PIP
    )
    risk = calculate_spread_aware_trade_risk_money(
        "BUY", Decimal("1.10000"), Decimal("1.09900"), 1000, LEGACY_CTX, SPREAD_2PIP
    )
    # delta 0.00030 * 1000 = 0.3, risk distance 0.00120 * 1000 = 1.2
    assert pnl == Decimal("0.30000")
    assert risk == Decimal("1.20000")


def test_spread_aware_broker_lots_contract_size_multiplication():
    pnl = calculate_spread_aware_pnl_money(
        "BUY", Decimal("1.08000"), Decimal("1.08100"), Decimal("0.01"), BROKER_CTX, SPREAD_2PIP
    )
    # effective entry 1.08020, exit 1.08100, delta 0.00080, *0.01*100000=0.8
    assert pnl == Decimal("0.80000")


def test_spread_aware_decimal_precision_and_context_preservation():
    original_prec = getcontext().prec
    original_rounding = getcontext().rounding
    with localcontext() as ctx:
        ctx.prec = 5
        ctx.rounding = ROUND_HALF_EVEN
        pnl = calculate_spread_aware_pnl_money(
            "BUY", Decimal("1.10000"), Decimal("1.10050"), Decimal("0.10"), BROKER_CTX, SPREAD_2PIP
        )
        risk = calculate_spread_aware_trade_risk_money(
            "BUY", Decimal("1.10000"), Decimal("1.09900"), Decimal("0.10"), BROKER_CTX, SPREAD_2PIP
        )
        assert pnl == Decimal("3.00000")
        assert risk == Decimal("12.00000")
        assert getcontext().prec == 5
        assert getcontext().rounding == ROUND_HALF_EVEN
    assert getcontext().prec == original_prec
    assert getcontext().rounding == original_rounding


def test_spread_aware_buy_risk_rejects_wrong_side_stop():
    with pytest.raises(
        ValueError,
        match="BUY stop_bid must be below effective entry ask for spread-aware risk",
    ):
        calculate_spread_aware_trade_risk_money(
            "BUY", Decimal("1.10000"), Decimal("1.10100"), Decimal("0.10"), BROKER_CTX, SPREAD_2PIP
        )


def test_spread_aware_sell_risk_rejects_wrong_side_stop():
    with pytest.raises(
        ValueError,
        match="SELL stop ask must be above effective entry bid for spread-aware risk",
    ):
        calculate_spread_aware_trade_risk_money(
            "SELL", Decimal("1.10000"), Decimal("1.09900"), Decimal("0.10"), BROKER_CTX, SPREAD_2PIP
        )


def test_spread_aware_buy_risk_rejects_stop_equal_to_effective_entry():
    # effective entry ask = 1.10000 + 0.00020 = 1.10020
    with pytest.raises(
        ValueError,
        match="BUY stop_bid must be below effective entry ask for spread-aware risk",
    ):
        calculate_spread_aware_trade_risk_money(
            "BUY", Decimal("1.10000"), Decimal("1.10020"), Decimal("0.10"), BROKER_CTX, SPREAD_2PIP
        )


def test_spread_aware_sell_risk_rejects_stop_equal_to_effective_entry():
    # effective stop ask = 1.09980 + 0.00020 = 1.10000 == entry bid
    with pytest.raises(
        ValueError,
        match="SELL stop ask must be above effective entry bid for spread-aware risk",
    ):
        calculate_spread_aware_trade_risk_money(
            "SELL", Decimal("1.10000"), Decimal("1.09980"), Decimal("0.10"), BROKER_CTX, SPREAD_2PIP
        )


def test_spread_aware_valid_stops_return_positive_risk():
    buy_risk = calculate_spread_aware_trade_risk_money(
        "BUY", Decimal("1.10000"), Decimal("1.09900"), Decimal("0.10"), BROKER_CTX, SPREAD_2PIP
    )
    sell_risk = calculate_spread_aware_trade_risk_money(
        "SELL", Decimal("1.10000"), Decimal("1.10100"), Decimal("0.10"), BROKER_CTX, SPREAD_2PIP
    )
    assert buy_risk == Decimal("12.00000")
    assert sell_risk == Decimal("12.00000")
    assert buy_risk > 0
    assert sell_risk > 0


def test_spread_aware_zero_spread_valid_stop_equivalence_with_existing():
    buy_spread = calculate_spread_aware_trade_risk_money(
        "BUY", Decimal("1.10000"), Decimal("1.09900"), Decimal("0.10"), BROKER_CTX, ZERO_SPREAD
    )
    buy_existing = calculate_trade_risk_money(
        Decimal("1.10000"), Decimal("1.09900"), Decimal("0.10"), BROKER_CTX
    )
    sell_spread = calculate_spread_aware_trade_risk_money(
        "SELL", Decimal("1.10000"), Decimal("1.10100"), Decimal("0.10"), BROKER_CTX, ZERO_SPREAD
    )
    sell_existing = calculate_trade_risk_money(
        Decimal("1.10000"), Decimal("1.10100"), Decimal("0.10"), BROKER_CTX
    )
    assert buy_spread == buy_existing == Decimal("10.00000")
    assert sell_spread == sell_existing == Decimal("10.00000")
