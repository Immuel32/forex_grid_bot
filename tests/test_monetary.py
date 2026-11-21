from decimal import Decimal, ROUND_HALF_EVEN, getcontext, localcontext

import pytest

from config.broker_spec import EURUSDm_EXNESS_STANDARD_SPEC, BrokerSymbolSpec
from risk.monetary import (
    MonetaryContext,
    QuantityMode,
    calculate_pnl_money,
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
