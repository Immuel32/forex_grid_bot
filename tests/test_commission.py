from decimal import Decimal, ROUND_HALF_EVEN, getcontext, localcontext

import pytest

from config.commission import (
    CommissionBasis,
    CommissionModel,
    calculate_entry_commission,
    calculate_exit_commission,
    calculate_round_trip_commission,
)
from config.spread import SpreadModel
from risk.monetary import (
    MonetaryContext,
    QuantityMode,
    calculate_pnl_money,
    calculate_spread_aware_pnl_money,
    calculate_spread_aware_trade_risk_money,
    calculate_trade_risk_money,
)
from config.broker_spec import EURUSDm_EXNESS_STANDARD_SPEC


BROKER_CTX = MonetaryContext(mode=QuantityMode.BROKER_LOTS_MT5, broker_spec=EURUSDm_EXNESS_STANDARD_SPEC)
LEGACY_CTX = MonetaryContext(mode=QuantityMode.LEGACY_BASE_UNITS)
SPREAD_2PIP = SpreadModel(Decimal("0.00020"))


def test_zero_commission_per_lot_per_side():
    model = CommissionModel(rate=Decimal("0"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    for lots in [Decimal("0.01"), Decimal("0.1"), Decimal("1"), Decimal("10"), 1, 0.01]:
        assert calculate_entry_commission(lots, model) == Decimal("0")
        assert calculate_exit_commission(lots, model) == Decimal("0")
        assert calculate_round_trip_commission(lots, model) == Decimal("0")


def test_zero_commission_per_lot_round_trip():
    model = CommissionModel(rate=Decimal("0"), currency="USD", basis=CommissionBasis.PER_LOT_ROUND_TRIP)
    for lots in [Decimal("0.01"), Decimal("1"), Decimal("3"), 1]:
        assert calculate_entry_commission(lots, model) == Decimal("0")
        assert calculate_exit_commission(lots, model) == Decimal("0")
        assert calculate_round_trip_commission(lots, model) == Decimal("0")


def test_positive_per_lot_per_side_commission():
    model = CommissionModel(rate=Decimal("3.5"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    lots = Decimal("2")
    assert calculate_entry_commission(lots, model) == Decimal("7.0")
    assert calculate_exit_commission(lots, model) == Decimal("7.0")
    assert calculate_round_trip_commission(lots, model) == Decimal("14.0")


def test_positive_per_lot_round_trip_commission():
    model = CommissionModel(rate=Decimal("7"), currency="USD", basis=CommissionBasis.PER_LOT_ROUND_TRIP)
    lots = Decimal("2")
    assert calculate_entry_commission(lots, model) == Decimal("7.0")
    assert calculate_exit_commission(lots, model) == Decimal("7.0")
    assert calculate_round_trip_commission(lots, model) == Decimal("14.0")


def test_round_trip_split_sums_exactly_for_odd_round_trip():
    # 7 per lot round trip, 1 lot => 3.5 entry + 3.5 exit = 7
    model = CommissionModel(rate=Decimal("7"), currency="USD", basis=CommissionBasis.PER_LOT_ROUND_TRIP)
    entry = calculate_entry_commission(Decimal("1"), model)
    exit_comm = calculate_exit_commission(Decimal("1"), model)
    round_trip = calculate_round_trip_commission(Decimal("1"), model)
    assert entry == Decimal("3.5")
    assert exit_comm == Decimal("3.5")
    assert entry + exit_comm == round_trip


def test_round_trip_split_sums_exactly_with_decimal_precision():
    model = CommissionModel(rate=Decimal("0.01"), currency="USD", basis=CommissionBasis.PER_LOT_ROUND_TRIP)
    lots = Decimal("0.01")
    entry = calculate_entry_commission(lots, model)
    exit_comm = calculate_exit_commission(lots, model)
    round_trip = calculate_round_trip_commission(lots, model)
    assert round_trip == Decimal("0.0001")
    assert entry + exit_comm == round_trip
    assert entry == Decimal("0.00005")
    assert exit_comm == Decimal("0.00005")


def test_lot_scaling():
    model = CommissionModel(rate=Decimal("3"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    assert calculate_round_trip_commission(Decimal("0.01"), model) == Decimal("0.06")
    assert calculate_round_trip_commission(Decimal("0.10"), model) == Decimal("0.60")
    assert calculate_round_trip_commission(Decimal("1.00"), model) == Decimal("6.00")
    assert calculate_round_trip_commission(Decimal("2.50"), model) == Decimal("15.00")


def test_direction_independence_buy_sell():
    # Commission helpers have no direction input; verify same lot/rate gives same result
    # and unrelated to BUY/SELL P&L calculations.
    model = CommissionModel(rate=Decimal("4"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    lots = Decimal("0.50")
    buy_entry = calculate_entry_commission(lots, model)
    sell_entry = calculate_entry_commission(lots, model)
    buy_exit = calculate_exit_commission(lots, model)
    sell_exit = calculate_exit_commission(lots, model)
    assert buy_entry == sell_entry == Decimal("2.00")
    assert buy_exit == sell_exit == Decimal("2.00")


def test_decimal_precision_and_float_constructor():
    model = CommissionModel(rate=0.1, currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    assert model.rate == Decimal("0.1")
    assert model.rate != Decimal(0.1)


@pytest.mark.parametrize(
    "currency,expected",
    [
        ("usd", "USD"),
        (" Eur ", "EUR"),
        ("GBP", "GBP"),
        ("jpy", "JPY"),
    ],
)
def test_currency_normalization(currency, expected):
    model = CommissionModel(rate=Decimal("1"), currency=currency, basis=CommissionBasis.PER_LOT_PER_SIDE)
    assert model.currency == expected


@pytest.mark.parametrize(
    "currency",
    [
        "USDT",
        "US$",
        "US1",
        "EUR1",
        "U S D",
        "US D",
        "€UR",
        "EU€",
        "UŚD",
        "US",
        "USDE",
        "",
        "   ",
        None,
        123,
        True,
        False,
        [],
        {},
        object(),
    ],
)
def test_malformed_currency_rejected(currency):
    with pytest.raises(ValueError, match="currency must be a 3-letter alphabetic currency code"):
        CommissionModel(rate=Decimal("1"), currency=currency, basis=CommissionBasis.PER_LOT_PER_SIDE)


@pytest.mark.parametrize("rate", [Decimal("-0.01"), -1, -0.1])
def test_negative_rate_rejected(rate):
    with pytest.raises(ValueError, match="commission rate must be greater than or equal to zero"):
        CommissionModel(rate=rate, currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)


@pytest.mark.parametrize("rate", [float("nan"), float("inf"), float("-inf"), Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity")])
def test_nan_inf_rate_rejected(rate):
    with pytest.raises(ValueError, match="commission rate must be a finite number"):
        CommissionModel(rate=rate, currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)


@pytest.mark.parametrize("rate", [True, False])
def test_boolean_rate_rejected(rate):
    with pytest.raises(ValueError, match="commission rate must be a finite number"):
        CommissionModel(rate=rate, currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)


@pytest.mark.parametrize("rate", ["3.5", "abc", None, object(), [], {}])
def test_invalid_rate_types_rejected(rate):
    with pytest.raises(ValueError, match="commission rate must be a finite number"):
        CommissionModel(rate=rate, currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)


@pytest.mark.parametrize("basis", ["PER_SIDE", "round_trip", "", None, 1, True, False, object()])
def test_invalid_basis_rejected(basis):
    with pytest.raises(ValueError, match="commission basis must be a valid CommissionBasis"):
        CommissionModel(rate=Decimal("1"), currency="USD", basis=basis)


@pytest.mark.parametrize("lots", [0, -1, Decimal("0"), Decimal("-0.01"), -0.01, Decimal("-0")])
def test_invalid_lot_quantities_rejected(lots):
    model = CommissionModel(rate=Decimal("3"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    with pytest.raises(ValueError, match="lots must be greater than zero"):
        calculate_entry_commission(lots, model)
    with pytest.raises(ValueError, match="lots must be greater than zero"):
        calculate_exit_commission(lots, model)
    with pytest.raises(ValueError, match="lots must be greater than zero"):
        calculate_round_trip_commission(lots, model)


@pytest.mark.parametrize("lots", [True, False, float("nan"), float("inf"), "1", None, object(), []])
def test_invalid_lot_types_rejected(lots):
    model = CommissionModel(rate=Decimal("3"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    with pytest.raises(ValueError):
        calculate_entry_commission(lots, model)


def test_float_lot_conversion_behavior():
    model = CommissionModel(rate=Decimal("3"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    # Uses Decimal(str(value)) for deterministic float conversion.
    assert calculate_round_trip_commission(0.1, model) == calculate_round_trip_commission(Decimal("0.1"), model)
    assert calculate_round_trip_commission(0.1, model) == Decimal("0.6")


def test_negative_zero_and_exponent_zero_rates_accepted():
    model_neg_zero = CommissionModel(rate=Decimal("-0"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    assert model_neg_zero.rate == 0
    assert calculate_round_trip_commission(Decimal("1"), model_neg_zero) == Decimal("0")

    model_exp_zero = CommissionModel(rate=Decimal("0E-10"), currency="USD", basis=CommissionBasis.PER_LOT_ROUND_TRIP)
    assert model_exp_zero.rate == Decimal("0E-10")
    assert model_exp_zero.rate == 0
    assert calculate_entry_commission(Decimal("1"), model_exp_zero) == Decimal("0E-10") / Decimal("2") * 0 + Decimal("0")
    assert calculate_round_trip_commission(Decimal("2"), model_exp_zero) == Decimal("0E-10") * Decimal("2")


@pytest.mark.parametrize(
    "rate,lots,basis,expected_round_trip",
    [
        (Decimal("0.00000001"), Decimal("0.00000001"), CommissionBasis.PER_LOT_PER_SIDE, Decimal("0.0000000000000002")),
        (Decimal("1000000000000000"), Decimal("1000000"), CommissionBasis.PER_LOT_PER_SIDE, Decimal("2000000000000000000000")),
        (Decimal("0.00000001"), Decimal("0.00000001"), CommissionBasis.PER_LOT_ROUND_TRIP, Decimal("0.0000000000000001")),
        (Decimal("1000000000000000"), Decimal("1000000"), CommissionBasis.PER_LOT_ROUND_TRIP, Decimal("1000000000000000000000")),
    ],
)
def test_very_large_and_small_finite_decimal_inputs(rate, lots, basis, expected_round_trip):
    model = CommissionModel(rate=rate, currency="USD", basis=basis)
    entry = calculate_entry_commission(lots, model)
    exit_comm = calculate_exit_commission(lots, model)
    round_trip = calculate_round_trip_commission(lots, model)
    assert round_trip == expected_round_trip
    assert entry + exit_comm == round_trip
    assert round_trip.is_finite()
    assert entry.is_finite()
    assert exit_comm.is_finite()


@pytest.mark.parametrize("basis", [CommissionBasis.PER_LOT_PER_SIDE, CommissionBasis.PER_LOT_ROUND_TRIP])
@pytest.mark.parametrize("rate", [Decimal("0"), Decimal("0.01"), Decimal("3.5"), Decimal("7"), Decimal("999999999.99")])
@pytest.mark.parametrize("lots", [Decimal("0.01"), Decimal("0.1"), Decimal("1"), Decimal("1.5"), Decimal("100")])
def test_entry_plus_exit_equals_round_trip_matrix(basis, rate, lots):
    model = CommissionModel(rate=rate, currency="USD", basis=basis)
    entry = calculate_entry_commission(lots, model)
    exit_comm = calculate_exit_commission(lots, model)
    round_trip = calculate_round_trip_commission(lots, model)
    assert entry + exit_comm == round_trip


def test_invalid_model_type_passed_to_helpers():
    for bad_model in [None, "model", 123, {}, object(), CommissionBasis.PER_LOT_PER_SIDE]:
        with pytest.raises(ValueError, match="commission_model must be a CommissionModel"):
            calculate_entry_commission(Decimal("1"), bad_model)
        with pytest.raises(ValueError, match="commission_model must be a CommissionModel"):
            calculate_exit_commission(Decimal("1"), bad_model)
        with pytest.raises(ValueError, match="commission_model must be a CommissionModel"):
            calculate_round_trip_commission(Decimal("1"), bad_model)


def test_model_field_types_after_construction():
    model = CommissionModel(rate=1, currency=" usd ", basis="PER_LOT_PER_SIDE")
    assert isinstance(model.rate, Decimal)
    assert isinstance(model.currency, str)
    assert isinstance(model.basis, CommissionBasis)
    assert model.rate == Decimal("1")
    assert model.currency == "USD"
    assert model.basis is CommissionBasis.PER_LOT_PER_SIDE


def test_commission_model_immutable():
    model = CommissionModel(rate=Decimal("3"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    with pytest.raises(Exception):
        model.rate = Decimal("4")  # type: ignore[misc]


@pytest.mark.parametrize(
    "field,value,expected_match",
    [
        ("rate", Decimal("-1"), "commission rate must be greater than or equal to zero"),
        ("currency", "", "currency must be a 3-letter alphabetic currency code"),
        ("currency", "USDT", "currency must be a 3-letter alphabetic currency code"),
        ("basis", "BAD", "commission basis must be a valid CommissionBasis"),
    ],
)
def test_defensive_validation_for_corrupted_frozen_model(field, value, expected_match):
    model = CommissionModel(rate=Decimal("1"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    object.__setattr__(model, field, value)
    with pytest.raises(ValueError, match=expected_match):
        calculate_round_trip_commission(Decimal("1"), model)


def test_local_decimal_context_not_modified():
    model = CommissionModel(rate=Decimal("7"), currency="USD", basis=CommissionBasis.PER_LOT_ROUND_TRIP)
    original_prec = getcontext().prec
    original_rounding = getcontext().rounding
    with localcontext() as ctx:
        ctx.prec = 5
        ctx.rounding = ROUND_HALF_EVEN
        assert calculate_round_trip_commission(Decimal("1"), model) == Decimal("7")
        assert calculate_entry_commission(Decimal("1"), model) == Decimal("3.5")
        assert getcontext().prec == 5
        assert getcontext().rounding == ROUND_HALF_EVEN
    assert getcontext().prec == original_prec
    assert getcontext().rounding == original_rounding


def test_existing_spread_and_pnl_unchanged():
    # Smoke checks that new commission module does not alter existing calculations.
    spread = SpreadModel(Decimal("0.00020"))
    assert spread.bid_to_ask(Decimal("1.10000")) == Decimal("1.10020")

    pnl = calculate_pnl_money("BUY", Decimal("1.10000"), Decimal("1.10010"), Decimal("0.10"), BROKER_CTX)
    assert pnl == Decimal("1.00000")

    spread_pnl = calculate_spread_aware_pnl_money(
        "BUY", Decimal("1.10000"), Decimal("1.10050"), Decimal("0.10"), BROKER_CTX, SPREAD_2PIP
    )
    assert spread_pnl == Decimal("3.00000")

    risk = calculate_trade_risk_money(Decimal("1.10000"), Decimal("1.09900"), Decimal("0.10"), BROKER_CTX)
    assert risk == Decimal("10.00000")

    spread_risk = calculate_spread_aware_trade_risk_money(
        "BUY", Decimal("1.10000"), Decimal("1.09900"), Decimal("0.10"), BROKER_CTX, SPREAD_2PIP
    )
    assert spread_risk == Decimal("12.00000")

    legacy_pnl = calculate_pnl_money("BUY", 1.0, 1.1, 2, LEGACY_CTX)
    assert legacy_pnl == Decimal("0.2")
