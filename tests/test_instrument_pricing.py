import math
from decimal import Decimal, ROUND_HALF_EVEN, ROUND_HALF_UP, getcontext, localcontext

import pytest

from config.instrument import (
    InstrumentSpec,
    DEFAULT_EURUSD_SPEC,
    pips_to_price,
    normalize_price,
    is_price_on_tick,
)
from strategy.grid_strategy import GridSettings, calculate_grid_levels


def make_eurusd_4dp_spec():
    """Explicit 4-digit EURUSD config: same pip size, coarser quote precision."""
    return InstrumentSpec(
        symbol="EURUSD",
        pip_size=0.0001,
        tick_size=0.0001,
        price_digits=4,
    )


def test_default_eurusd_spec():
    assert DEFAULT_EURUSD_SPEC.symbol == "EURUSD"
    assert DEFAULT_EURUSD_SPEC.pip_size == Decimal("0.0001")
    assert DEFAULT_EURUSD_SPEC.tick_size == Decimal("0.00001")
    assert DEFAULT_EURUSD_SPEC.price_digits == 5


def test_pip_to_price_conversion_default():
    assert pips_to_price(10, DEFAULT_EURUSD_SPEC) == pytest.approx(0.0010)
    assert pips_to_price(1, DEFAULT_EURUSD_SPEC) == pytest.approx(0.0001)
    assert pips_to_price(0.5, DEFAULT_EURUSD_SPEC) == pytest.approx(0.00005)


def test_pip_to_price_conversion_same_for_four_digit_quote():
    spec_4dp = make_eurusd_4dp_spec()
    # Pip size must remain 0.0001 regardless of quote precision.
    assert spec_4dp.pip_size == Decimal("0.0001")
    assert pips_to_price(10, spec_4dp) == pytest.approx(0.0010)
    assert pips_to_price(1, spec_4dp) == pytest.approx(0.0001)


def test_five_digit_price_normalization():
    # 5-digit quotes normalize to tick_size 0.00001 (pipettes).
    assert normalize_price(1.234567, DEFAULT_EURUSD_SPEC) == pytest.approx(1.23457)
    assert normalize_price(1.08004, DEFAULT_EURUSD_SPEC) == pytest.approx(1.08004)
    assert normalize_price(1.080004, DEFAULT_EURUSD_SPEC) == pytest.approx(1.08000)


def test_four_digit_price_normalization_same_pip_size():
    spec_4dp = make_eurusd_4dp_spec()
    # 4-digit quotes normalize to tick_size 0.0001 while pip_size stays 0.0001.
    assert normalize_price(1.23456, spec_4dp) == pytest.approx(1.2346)
    assert normalize_price(1.08004, spec_4dp) == pytest.approx(1.0800)
    assert normalize_price(1.08005, spec_4dp) == pytest.approx(1.0801)


def test_tick_size_enforcement_quantizes_to_tick_grid():
    # Values are normalized onto the configured tick grid.
    assert normalize_price(1.080012, DEFAULT_EURUSD_SPEC) == pytest.approx(1.08001)
    assert normalize_price(1.080018, DEFAULT_EURUSD_SPEC) == pytest.approx(1.08002)
    spec_4dp = make_eurusd_4dp_spec()
    assert normalize_price(1.08012, spec_4dp) == pytest.approx(1.0801)
    assert normalize_price(1.08018, spec_4dp) == pytest.approx(1.0802)


def test_price_not_representable_at_tick_size_is_normalized():
    # A price between ticks cannot be represented exactly and must be normalized.
    spec_4dp = make_eurusd_4dp_spec()
    raw = 1.08005  # halfway between 1.0800 and 1.0801 at 0.0001 tick
    normalized = normalize_price(raw, spec_4dp)
    ticks = Decimal(str(normalized)) / spec_4dp.tick_size
    assert ticks == ticks.to_integral_value()
    assert normalized == pytest.approx(1.0801)


def test_duplicate_prices_after_normalization():
    spec_4dp = make_eurusd_4dp_spec()
    a = normalize_price(1.08004, spec_4dp)
    b = normalize_price(1.08003, spec_4dp)
    assert a == pytest.approx(b)
    assert a == pytest.approx(1.0800)


def test_decimal_handling_of_floating_point_edge_cases():
    # Classic binary float artifacts must be normalized correctly via Decimal logic.
    raw = 1.0805 + 0.0010  # often 1.0814999999999999 in float
    assert normalize_price(raw, DEFAULT_EURUSD_SPEC) == pytest.approx(1.08150)
    raw2 = 0.1 + 0.2
    spec_2dp = InstrumentSpec(
        symbol="TEST",
        pip_size=0.01,
        tick_size=0.01,
        price_digits=2,
    )
    assert normalize_price(raw2, spec_2dp) == pytest.approx(0.30)


def test_rounding_boundary_behavior_explicit():
    # Rounding differences must be tested explicitly (ROUND_HALF_UP required).
    spec_4dp = make_eurusd_4dp_spec()
    half = Decimal("1.08005")
    half_up = float(half.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))
    half_even = float(half.quantize(Decimal("0.0001"), rounding=ROUND_HALF_EVEN))
    assert half_up == pytest.approx(1.0801)
    assert half_even == pytest.approx(1.0800)
    normalized = normalize_price(1.08005, spec_4dp)
    assert normalized == pytest.approx(half_up)
    assert normalized != pytest.approx(half_even)


def test_rounding_boundary_five_digit():
    # Explicit 5-digit boundary case (ROUND_HALF_UP required).
    boundary = 1.234565
    expected_even = float(
        Decimal(str(boundary)).quantize(Decimal("0.00001"), rounding=ROUND_HALF_EVEN)
    )
    expected_up = float(
        Decimal(str(boundary)).quantize(Decimal("0.00001"), rounding=ROUND_HALF_UP)
    )
    assert expected_even == pytest.approx(1.23456)
    assert expected_up == pytest.approx(1.23457)
    normalized = normalize_price(boundary, DEFAULT_EURUSD_SPEC)
    assert normalized == pytest.approx(expected_up)
    assert normalized != pytest.approx(expected_even)


def test_characterization_existing_default_grid_behavior():
    # Existing behavior: 10 pips around 1.08 with 5-decimal normalization.
    levels = calculate_grid_levels(1.08000, GridSettings())
    assert levels == [
        1.07700,
        1.07800,
        1.07900,
        1.08000,
        1.08100,
        1.08200,
        1.08300,
    ]


def test_characterization_duplicate_rejection_still_based_on_normalized_levels():
    # Existing behavior: tiny spacing collapses after 5-decimal rounding -> duplicate rejection.
    settings = GridSettings(grid_spacing_pips=0.01, number_of_levels=2)
    with pytest.raises(ValueError):
        calculate_grid_levels(1.08000, settings)


def test_instrument_spec_rejects_empty_symbol():
    with pytest.raises(ValueError, match="symbol must not be empty"):
        InstrumentSpec(
            symbol="",
            pip_size=Decimal("0.0001"),
            tick_size=Decimal("0.00001"),
            price_digits=5,
        )


@pytest.mark.parametrize("pip_size", [Decimal("0"), Decimal("-0.0001"), 0, -1])
def test_instrument_spec_rejects_non_positive_pip_size(pip_size):
    with pytest.raises(ValueError, match="pip_size must be greater than zero"):
        InstrumentSpec(
            symbol="EURUSD",
            pip_size=pip_size,
            tick_size=Decimal("0.00001"),
            price_digits=5,
        )


@pytest.mark.parametrize("tick_size", [Decimal("0"), Decimal("-0.00001"), 0, -1])
def test_instrument_spec_rejects_non_positive_tick_size(tick_size):
    with pytest.raises(ValueError, match="tick_size must be greater than zero"):
        InstrumentSpec(
            symbol="EURUSD",
            pip_size=Decimal("0.0001"),
            tick_size=tick_size,
            price_digits=5,
        )


@pytest.mark.parametrize(
    "pip_size",
    [
        Decimal("NaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_instrument_spec_rejects_non_finite_pip_size(pip_size):
    with pytest.raises(ValueError, match="pip_size must be a finite number"):
        InstrumentSpec(
            symbol="EURUSD",
            pip_size=pip_size,
            tick_size=Decimal("0.00001"),
            price_digits=5,
        )


@pytest.mark.parametrize(
    "tick_size",
    [
        Decimal("NaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_instrument_spec_rejects_non_finite_tick_size(tick_size):
    with pytest.raises(ValueError, match="tick_size must be a finite number"):
        InstrumentSpec(
            symbol="EURUSD",
            pip_size=Decimal("0.0001"),
            tick_size=tick_size,
            price_digits=5,
        )


@pytest.mark.parametrize("price_digits", [-1, 1.5, "5", True, False])
def test_instrument_spec_rejects_invalid_price_digits(price_digits):
    with pytest.raises(ValueError, match="price_digits must be a non-negative integer"):
        InstrumentSpec(
            symbol="EURUSD",
            pip_size=Decimal("0.0001"),
            tick_size=Decimal("0.00001"),
            price_digits=price_digits,
        )


def test_instrument_spec_rejects_tick_not_representable_at_price_digits():
    # tick_size finer than price_digits precision is incompatible.
    with pytest.raises(ValueError, match="tick_size must be representable"):
        InstrumentSpec(
            symbol="EURUSD",
            pip_size=Decimal("0.0001"),
            tick_size=Decimal("0.00001"),
            price_digits=4,
        )


def test_is_price_on_tick_five_digit_valid():
    assert is_price_on_tick(1.23456, DEFAULT_EURUSD_SPEC) is True
    assert is_price_on_tick(1.08000, DEFAULT_EURUSD_SPEC) is True


def test_is_price_on_tick_five_digit_invalid():
    assert is_price_on_tick(1.234567, DEFAULT_EURUSD_SPEC) is False
    assert is_price_on_tick(1.234565, DEFAULT_EURUSD_SPEC) is False


def test_is_price_on_tick_four_digit_valid():
    spec_4dp = make_eurusd_4dp_spec()
    assert is_price_on_tick(1.2345, spec_4dp) is True
    assert is_price_on_tick(1.0800, spec_4dp) is True


def test_is_price_on_tick_four_digit_invalid():
    spec_4dp = make_eurusd_4dp_spec()
    assert is_price_on_tick(1.23456, spec_4dp) is False
    assert is_price_on_tick(1.08005, spec_4dp) is False


def test_five_digit_unrepresentable_price_normalization():
    # 1.234565 is not representable on 0.00001 tick grid without normalization.
    boundary = 1.234565
    assert is_price_on_tick(boundary, DEFAULT_EURUSD_SPEC) is False
    normalized = normalize_price(boundary, DEFAULT_EURUSD_SPEC)
    assert normalized == pytest.approx(1.23457)
    assert is_price_on_tick(normalized, DEFAULT_EURUSD_SPEC) is True


def test_five_digit_duplicate_price_after_normalization():
    a = normalize_price(1.234564, DEFAULT_EURUSD_SPEC)
    b = normalize_price(1.234563, DEFAULT_EURUSD_SPEC)
    assert a == pytest.approx(b)
    assert a == pytest.approx(1.23456)


def test_no_global_decimal_context_mutation():
    original_prec = getcontext().prec
    original_rounding = getcontext().rounding
    # Calls should not mutate global Decimal context.
    assert pips_to_price(10, DEFAULT_EURUSD_SPEC) == pytest.approx(0.0010)
    assert normalize_price(1.234565, DEFAULT_EURUSD_SPEC) == pytest.approx(1.23457)
    assert is_price_on_tick(1.23456, DEFAULT_EURUSD_SPEC) is True
    assert getcontext().prec == original_prec
    assert getcontext().rounding == original_rounding


def test_calculations_under_altered_caller_decimal_context():
    spec_4dp = make_eurusd_4dp_spec()
    with localcontext() as ctx:
        ctx.prec = 6
        ctx.rounding = ROUND_HALF_EVEN
        # Results must remain correct and use ROUND_HALF_UP normalization.
        assert pips_to_price(10, DEFAULT_EURUSD_SPEC) == pytest.approx(0.0010)
        assert normalize_price(1.234565, DEFAULT_EURUSD_SPEC) == pytest.approx(1.23457)
        assert normalize_price(1.08005, spec_4dp) == pytest.approx(1.0801)
        assert is_price_on_tick(1.23456, DEFAULT_EURUSD_SPEC) is True
        assert is_price_on_tick(1.234567, DEFAULT_EURUSD_SPEC) is False
        assert is_price_on_tick(1.0800, spec_4dp) is True
        assert is_price_on_tick(1.08005, spec_4dp) is False


def test_exact_tick_validation_five_digit_prices():
    # Exact (on-tick) 5-digit prices and non-tick prices.
    assert is_price_on_tick(1.00000, DEFAULT_EURUSD_SPEC) is True
    assert is_price_on_tick(1.23456, DEFAULT_EURUSD_SPEC) is True
    assert is_price_on_tick(1.23457, DEFAULT_EURUSD_SPEC) is True
    assert is_price_on_tick(1.234561, DEFAULT_EURUSD_SPEC) is False
    assert is_price_on_tick(1.234565, DEFAULT_EURUSD_SPEC) is False


def test_exact_tick_validation_four_digit_prices():
    # Exact (on-tick) 4-digit prices and non-tick prices.
    spec_4dp = make_eurusd_4dp_spec()
    assert is_price_on_tick(1.0000, spec_4dp) is True
    assert is_price_on_tick(1.2345, spec_4dp) is True
    assert is_price_on_tick(1.2346, spec_4dp) is True
    assert is_price_on_tick(1.23451, spec_4dp) is False
    assert is_price_on_tick(1.23456, spec_4dp) is False


def test_instrument_spec_construction_under_altered_decimal_context():
    with localcontext() as ctx:
        ctx.prec = 1
        ctx.rounding = ROUND_HALF_EVEN
        spec_5dp = InstrumentSpec(
            symbol="EURUSD",
            pip_size=Decimal("0.0001"),
            tick_size=Decimal("0.00001"),
            price_digits=5,
        )
        spec_4dp = make_eurusd_4dp_spec()
    assert spec_5dp.pip_size == Decimal("0.0001")
    assert spec_5dp.tick_size == Decimal("0.00001")
    assert spec_5dp.price_digits == 5
    assert spec_4dp.tick_size == Decimal("0.0001")
    assert spec_4dp.price_digits == 4


def test_pips_to_price_under_altered_decimal_context():
    spec_4dp = make_eurusd_4dp_spec()
    with localcontext() as ctx:
        ctx.prec = 1
        ctx.rounding = ROUND_HALF_EVEN
        assert pips_to_price(10, DEFAULT_EURUSD_SPEC) == pytest.approx(0.0010)
        assert pips_to_price(1, DEFAULT_EURUSD_SPEC) == pytest.approx(0.0001)
        assert pips_to_price(0.5, DEFAULT_EURUSD_SPEC) == pytest.approx(0.00005)
        assert pips_to_price(10, spec_4dp) == pytest.approx(0.0010)


def test_instrument_spec_rejects_invalid_under_altered_decimal_context():
    with localcontext() as ctx:
        ctx.prec = 1
        ctx.rounding = ROUND_HALF_EVEN
        with pytest.raises(ValueError, match="tick_size must be representable"):
            InstrumentSpec(
                symbol="EURUSD",
                pip_size=Decimal("0.0001"),
                tick_size=Decimal("0.00001"),
                price_digits=4,
            )
