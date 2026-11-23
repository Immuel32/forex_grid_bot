from decimal import Decimal, getcontext

import pytest

from config.spread import SpreadModel


def test_valid_positive_decimal_spread():
    model = SpreadModel(Decimal("0.00020"))
    assert model.spread == Decimal("0.00020")
    assert isinstance(model.spread, Decimal)


def test_valid_zero_spread():
    model = SpreadModel(Decimal("0"))
    assert model.spread == Decimal("0")


def test_deterministic_float_conversion():
    # 0.1 has a binary float artifact; Decimal(str(value)) preserves the
    # user-facing decimal representation deterministically.
    model = SpreadModel(0.1)
    assert model.spread == Decimal("0.1")
    assert model.spread != Decimal(0.1)


@pytest.mark.parametrize("value", [True, False])
def test_boolean_rejection(value):
    with pytest.raises(ValueError, match="spread must be a finite number"):
        SpreadModel(value)


@pytest.mark.parametrize("value", ["abc", "0.1", None, object(), [], {}])
def test_invalid_types_rejected(value):
    with pytest.raises(ValueError, match="spread must be a finite number"):
        SpreadModel(value)


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        Decimal("NaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
    ],
)
def test_nan_and_infinities_rejected(value):
    with pytest.raises(ValueError, match="spread must be a finite number"):
        SpreadModel(value)


@pytest.mark.parametrize("value", [Decimal("-0.00001"), -0.00001, -1])
def test_negative_spread_rejected(value):
    with pytest.raises(ValueError, match="spread must be greater than or equal to zero"):
        SpreadModel(value)


def test_bid_to_ask_conversion():
    model = SpreadModel(Decimal("0.00020"))
    assert model.bid_to_ask(Decimal("1.10000")) == Decimal("1.10020")


def test_ask_to_bid_conversion():
    model = SpreadModel(Decimal("0.00020"))
    assert model.ask_to_bid(Decimal("1.10020")) == Decimal("1.10000")


def test_positive_integer_price_inputs():
    model = SpreadModel(Decimal("0.00020"))
    assert model.bid_to_ask(1) == Decimal("1.00020")
    assert model.ask_to_bid(2) == Decimal("1.99980")


def test_positive_float_price_inputs():
    model = SpreadModel(Decimal("0.00020"))
    assert model.bid_to_ask(1.1) == Decimal("1.10020")
    assert model.ask_to_bid(1.1002) == Decimal("1.1")


def test_zero_spread_identity():
    model = SpreadModel(Decimal("0"))
    bid = Decimal("1.23456")
    ask = Decimal("1.23456")
    assert model.bid_to_ask(bid) == bid
    assert model.ask_to_bid(ask) == ask


@pytest.mark.parametrize(
    "price",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        Decimal("NaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
        True,
        False,
        "1.1",
        None,
        object(),
    ],
)
def test_invalid_prices_rejected(price):
    model = SpreadModel(Decimal("0.00020"))
    with pytest.raises(ValueError, match="must be a finite number"):
        model.bid_to_ask(price)
    with pytest.raises(ValueError, match="must be a finite number"):
        model.ask_to_bid(price)


def test_non_positive_input_prices_rejected():
    model = SpreadModel(Decimal("0.00020"))
    with pytest.raises(ValueError, match="bid must be greater than zero"):
        model.bid_to_ask(Decimal("0"))
    with pytest.raises(ValueError, match="bid must be greater than zero"):
        model.bid_to_ask(Decimal("-1.00000"))
    with pytest.raises(ValueError, match="bid must be greater than zero"):
        model.bid_to_ask(0)
    with pytest.raises(ValueError, match="bid must be greater than zero"):
        model.bid_to_ask(-1.0)

    with pytest.raises(ValueError, match="ask must be greater than zero"):
        model.ask_to_bid(Decimal("0"))
    with pytest.raises(ValueError, match="ask must be greater than zero"):
        model.ask_to_bid(Decimal("-1.00000"))
    with pytest.raises(ValueError, match="ask must be greater than zero"):
        model.ask_to_bid(0)
    with pytest.raises(ValueError, match="ask must be greater than zero"):
        model.ask_to_bid(-1.0)


def test_non_positive_resulting_quotes_rejected():
    model = SpreadModel(Decimal("0.00020"))
    with pytest.raises(ValueError, match="bid must be greater than zero"):
        model.ask_to_bid(Decimal("0.00020"))
    with pytest.raises(ValueError, match="bid must be greater than zero"):
        model.ask_to_bid(Decimal("0.00010"))


def test_decimal_precision_preservation():
    model = SpreadModel(Decimal("0.00001000"))
    assert model.spread == Decimal("0.00001000")
    result = model.bid_to_ask(Decimal("1.23456789"))
    assert result == Decimal("1.23457789")
    assert isinstance(result, Decimal)


def test_no_mutation_of_global_decimal_context():
    original_prec = getcontext().prec
    original_rounding = getcontext().rounding
    original_traps = dict(getcontext().traps)
    try:
        getcontext().prec = 42
        model = SpreadModel(Decimal("0.00020"))
        assert model.bid_to_ask(Decimal("1.10000")) == Decimal("1.10020")
        assert model.ask_to_bid(Decimal("1.10020")) == Decimal("1.10000")
        assert getcontext().prec == 42
        assert getcontext().rounding == original_rounding
        assert dict(getcontext().traps) == original_traps
    finally:
        getcontext().prec = original_prec
        getcontext().rounding = original_rounding
        for k, v in original_traps.items():
            getcontext().traps[k] = v


def test_spread_model_is_immutable():
    model = SpreadModel(Decimal("0.00020"))
    with pytest.raises(Exception):
        model.spread = Decimal("0.00030")  # type: ignore[misc]
