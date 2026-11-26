from decimal import Decimal

import pytest

from config.instrument import InstrumentSpec
from strategy.grid_strategy import detect_grid_crossing
from strategy.grid_strategy import generate_grid_signals
from strategy.grid_strategy import find_nearest_grid_level
from strategy.grid_strategy import calculate_grid_levels
from strategy.grid_strategy import GridSettings


GRID_LEVELS = [
    1.07700,
    1.07800,
    1.07900,
    1.08000,
    1.08100,
]

def test_detect_downward_crossing():
    result = detect_grid_crossing(
        1.08050,
        1.07850,
        GRID_LEVELS,
    )

    assert result == [1.08000, 1.07900]

def test_detect_upward_crossing():
    result = detect_grid_crossing(
        1.07850,
        1.08050,
        GRID_LEVELS,
    )

    assert result == [1.07900, 1.08000]

def test_no_grid_crossing():
    result = detect_grid_crossing(
        1.08050,
        1.08020,
        GRID_LEVELS,
    )

    assert result == []

def test_reject_invalid_price():
    with pytest.raises(ValueError):
        detect_grid_crossing(
            0,
            1.08000,
            GRID_LEVELS,
        )

def test_reject_empty_grid():
    with pytest.raises(ValueError):
        detect_grid_crossing(
            1.08050,
            1.07950,
            [],
        )

@pytest.mark.parametrize(
    "invalid_level",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        0,
        -1,
    ],
)
def test_detect_crossing_rejects_invalid_grid_levels(invalid_level):
    # A grid containing any invalid level should be rejected.
    grid_levels = [1.07800, invalid_level, 1.08000]

    with pytest.raises(ValueError):
        detect_grid_crossing(
            1.08050,
            1.07850,
            grid_levels,
        )


@pytest.mark.parametrize(
    "grid_levels",
    [
        [1.07900, 1.08000, 1.07900],
        [1.07900, 1.07900, 1.08000],
    ],
)
def test_detect_crossing_rejects_duplicate_grid_levels(grid_levels):
    with pytest.raises(ValueError, match="Grid levels must not contain duplicate prices"):
        detect_grid_crossing(1.08050, 1.07850, grid_levels)


def test_detect_crossing_accepts_unique_unsorted_levels():
    result = detect_grid_crossing(1.08150, 1.07850, [1.08100, 1.07900, 1.08000])

    assert result == [1.08100, 1.08000, 1.07900]

def test_generate_buy_signals():
    signals = generate_grid_signals(
        1.08050,
        1.07850,
        GRID_LEVELS,
    )

    assert signals == [
        {"action": "BUY", "price": 1.08000},
        {"action": "BUY", "price": 1.07900},
    ]

def test_generate_sell_signals():
    signals = generate_grid_signals(
        1.07850,
        1.08050,
        GRID_LEVELS,
    )

    assert signals == [
        {"action": "SELL", "price": 1.07900},
        {"action": "SELL", "price": 1.08000},
    ]

def test_generate_no_signals():
    signals = generate_grid_signals(
        1.08050,
        1.08020,
        GRID_LEVELS,
    )

    assert signals == []


@pytest.mark.parametrize(
    "grid_levels",
    [
        [1.07900, 1.08000, 1.07900],
        [1.07900, 1.07900, 1.08000],
    ],
)
def test_generate_grid_signals_rejects_duplicate_grid_levels(grid_levels):
    with pytest.raises(ValueError, match="Grid levels must not contain duplicate prices"):
        generate_grid_signals(1.08050, 1.07850, grid_levels)

def test_crossing_when_price_lands_exactly_on_grid_level():
    # A level counts as crossed when the current price lands on it.
    result = detect_grid_crossing(
        1.08050,
        1.08000,
        GRID_LEVELS,
    )

    assert result == [1.08000]

def test_crossing_does_not_repeat_when_price_moves_away_from_level():
    # A level at the previous price is not counted again.
    result = detect_grid_crossing(
        1.08000,
        1.07950,
        GRID_LEVELS,
    )

    assert result == []

def test_crossing_multiple_levels_in_one_downward_move():
    # Every crossed level should be returned, highest first.
    result = detect_grid_crossing(
        1.08150,
        1.07750,
        GRID_LEVELS,
    )

    assert result == [
        1.08100,
        1.08000,
        1.07900,
        1.07800,
    ]

@pytest.mark.parametrize(
    "invalid_price",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
@pytest.mark.parametrize(
    "price_position",
    ["previous_price", "current_price"],
)

def test_reject_non_finite_prices(invalid_price, price_position):
    # Start with valid prices.
    prices = {
        "previous_price": 1.08050,
        "current_price": 1.07850,
    }

    # Replace one price with NaN or infinity.
    prices[price_position] = invalid_price

    # The strategy should reject invalid prices clearly.
    with pytest.raises(ValueError):
        detect_grid_crossing(
            prices["previous_price"],
            prices["current_price"],
            GRID_LEVELS,
        )

@pytest.mark.parametrize(
    "invalid_price",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)

def test_find_nearest_rejects_non_finite_current_price(invalid_price):
    # The current price must be a finite, positive number.
    with pytest.raises(ValueError):
        find_nearest_grid_level(
            invalid_price,
            GRID_LEVELS,
        )


@pytest.mark.parametrize(
    "invalid_level",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        0,
        -1,
    ],
)

def test_find_nearest_rejects_invalid_grid_levels(invalid_level):
    # A grid containing any invalid level should be rejected.
    grid_levels = [1.07800, invalid_level, 1.08000]

    with pytest.raises(ValueError):
        find_nearest_grid_level(
            1.07900,
            grid_levels,
        )


@pytest.mark.parametrize(
    "grid_levels",
    [
        [1.07900, 1.08000, 1.07900],
        [1.07900, 1.07900, 1.08000],
    ],
)
def test_find_nearest_rejects_duplicate_grid_levels(grid_levels):
    with pytest.raises(ValueError, match="Grid levels must not contain duplicate prices"):
        find_nearest_grid_level(1.07950, grid_levels)


def test_find_nearest_preserves_first_input_order_for_equal_computed_distances():
    # Exact-tie case with representable float distances: both distances are 0.5.
    assert find_nearest_grid_level(1.5, [1.0, 2.0]) == 1.0
    assert find_nearest_grid_level(1.5, [2.0, 1.0]) == 2.0


def test_find_nearest_uses_smaller_computed_float_distance_for_decimal_looking_values():
    # Decimal-looking midpoint where float subtraction is not symmetric.
    assert find_nearest_grid_level(1.0795, [1.08, 1.079]) == 1.079
    assert find_nearest_grid_level(1.0795, [1.079, 1.08]) == 1.079

@pytest.mark.parametrize(
    "invalid_price",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_calculate_grid_levels_rejects_non_finite_center_price(
    invalid_price,
):
    # The center price must be finite and positive.
    with pytest.raises(ValueError):
        calculate_grid_levels(
            invalid_price,
            GridSettings(),
        )


@pytest.mark.parametrize("invalid_price", [True, False])
def test_calculate_grid_levels_rejects_bool_center_price(invalid_price):
    with pytest.raises(ValueError, match="Center price must be a finite number greater than zero"):
        calculate_grid_levels(invalid_price, GridSettings())


@pytest.mark.parametrize("invalid_price", ["1.08", None, object(), [1.08], {"price": 1.08}])
def test_calculate_grid_levels_rejects_invalid_center_price_types(invalid_price):
    with pytest.raises(ValueError, match="Center price must be a finite number greater than zero"):
        calculate_grid_levels(invalid_price, GridSettings())

@pytest.mark.parametrize(
    "invalid_spacing",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        0,
        -1,
    ],
)

def test_calculate_grid_levels_rejects_invalid_spacing(
    invalid_spacing,
):
    # Grid spacing must be finite and greater than zero.
    settings = GridSettings(
        grid_spacing_pips=invalid_spacing,
        number_of_levels=3,
    )

    with pytest.raises(ValueError):
        calculate_grid_levels(1.08000, settings)


@pytest.mark.parametrize("invalid_spacing", [True, False])
def test_calculate_grid_levels_rejects_bool_spacing(invalid_spacing):
    settings = GridSettings(grid_spacing_pips=invalid_spacing, number_of_levels=3)

    with pytest.raises(ValueError, match="Grid spacing must be a finite number greater than zero"):
        calculate_grid_levels(1.08000, settings)


@pytest.mark.parametrize("invalid_spacing", ["10", None, object(), [10], {"spacing": 10}])
def test_calculate_grid_levels_rejects_invalid_spacing_types(invalid_spacing):
    settings = GridSettings(grid_spacing_pips=invalid_spacing, number_of_levels=3)

    with pytest.raises(ValueError, match="Grid spacing must be a finite number greater than zero"):
        calculate_grid_levels(1.08000, settings)


def test_calculate_grid_levels_accepts_decimal_inputs():
    levels = calculate_grid_levels(
        Decimal("1.08000"),
        GridSettings(grid_spacing_pips=Decimal("10"), number_of_levels=1),
    )

    assert levels == [1.07900, 1.08000, 1.08100]


@pytest.mark.parametrize(
    "invalid_levels",
    [
        0,
        -1,
        1.5,
    ],
)
def test_calculate_grid_levels_rejects_invalid_level_count(
    invalid_levels,
):
    # The number of grid levels must be a positive whole number.
    settings = GridSettings(
        grid_spacing_pips=10,
        number_of_levels=invalid_levels,
    )

    with pytest.raises(ValueError):
        calculate_grid_levels(1.08000, settings)

def test_calculate_grid_levels_rejects_duplicate_prices():
    # Very small spacing can cause different levels
    # to round to the same five-decimal price.
    settings = GridSettings(
        grid_spacing_pips=0.01,
        number_of_levels=2,
    )

    with pytest.raises(ValueError):
        calculate_grid_levels(1.08000, settings)


def make_eurusd_4dp_spec():
    return InstrumentSpec(
        symbol="EURUSD",
        pip_size=Decimal("0.0001"),
        tick_size=Decimal("0.0001"),
        price_digits=4,
    )


def test_calculate_grid_levels_default_spec_is_five_digit():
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


def test_calculate_grid_levels_with_five_digit_spec():
    spec_5dp = InstrumentSpec(
        symbol="EURUSD",
        pip_size=Decimal("0.0001"),
        tick_size=Decimal("0.00001"),
        price_digits=5,
    )
    levels = calculate_grid_levels(1.08000, GridSettings(), spec_5dp)
    assert levels == [
        1.07700,
        1.07800,
        1.07900,
        1.08000,
        1.08100,
        1.08200,
        1.08300,
    ]


def test_calculate_grid_levels_with_four_digit_spec_same_pip_size():
    spec_4dp = make_eurusd_4dp_spec()
    settings = GridSettings(grid_spacing_pips=10, number_of_levels=1)
    levels = calculate_grid_levels(1.0800, settings, spec_4dp)
    # 10 pips = 0.0010 at pip_size 0.0001 even for 4-digit quotes.
    assert levels == [1.0790, 1.0800, 1.0810]


def test_calculate_grid_levels_four_digit_normalization_and_rounding():
    spec_4dp = make_eurusd_4dp_spec()
    settings = GridSettings(grid_spacing_pips=10, number_of_levels=1)
    # Center requires normalization to 4-digit tick grid.
    levels = calculate_grid_levels(1.08004, settings, spec_4dp)
    assert levels == [1.0790, 1.0800, 1.0810]


def test_calculate_grid_levels_rejects_duplicates_after_four_digit_normalization():
    spec_4dp = make_eurusd_4dp_spec()
    # 0.5 pips = 0.00005, which collapses on a 0.0001 tick/4dp grid.
    settings = GridSettings(grid_spacing_pips=0.5, number_of_levels=2)
    with pytest.raises(ValueError, match="unique price levels"):
        calculate_grid_levels(1.0800, settings, spec_4dp)


def test_calculate_grid_levels_four_digit_exact_tick_boundary_rounding():
    spec_4dp = make_eurusd_4dp_spec()
    # 1.08005 is an exact half-tick boundary at 4-dp; ROUND_HALF_UP -> 1.0801.
    levels = calculate_grid_levels(
        1.08005,
        GridSettings(grid_spacing_pips=10, number_of_levels=1),
        spec_4dp,
    )
    assert levels == [1.0791, 1.0801, 1.0811]


def test_calculate_grid_levels_five_digit_exact_tick_boundary_rounding():
    spec_5dp = InstrumentSpec(
        symbol="EURUSD",
        pip_size=Decimal("0.0001"),
        tick_size=Decimal("0.00001"),
        price_digits=5,
    )
    # 1.234565 is an exact half-tick boundary at 5-dp; ROUND_HALF_UP -> 1.23457.
    levels = calculate_grid_levels(
        1.234565,
        GridSettings(grid_spacing_pips=10, number_of_levels=1),
        spec_5dp,
    )
    assert levels == [1.23357, 1.23457, 1.23557]


def test_calculate_grid_levels_multiple_levels_avoid_float_boundary_errors():
    spec_5dp = InstrumentSpec(
        symbol="EURUSD",
        pip_size=Decimal("0.0001"),
        tick_size=Decimal("0.00001"),
        price_digits=5,
    )
    # Previous float path: center + i*spacing for i=1 (0.2 pips above 1.000025)
    # yields 1.0000449999999999, which normalizes incorrectly to 1.00004 under
    # ROUND_HALF_UP. Decimal math must keep the boundary level correct.
    levels = calculate_grid_levels(
        1.000025,
        GridSettings(grid_spacing_pips=0.2, number_of_levels=1),
        spec_5dp,
    )
    assert levels == [1.00001, 1.00003, 1.00005]


def test_calculate_grid_levels_rejects_zero_or_negative_levels():
    spec_5dp = InstrumentSpec(
        symbol="EURUSD",
        pip_size=Decimal("0.0001"),
        tick_size=Decimal("0.00001"),
        price_digits=5,
    )
    with pytest.raises(ValueError, match="Grid levels must be greater than zero"):
        calculate_grid_levels(
            1.00000,
            GridSettings(grid_spacing_pips=10, number_of_levels=1000),
            spec_5dp,
        )


def test_calculate_grid_levels_allows_configuration_with_positive_lowest_level():
    spec_4dp = make_eurusd_4dp_spec()
    levels = calculate_grid_levels(
        1.0000,
        GridSettings(grid_spacing_pips=10, number_of_levels=99),
        spec_4dp,
    )
    assert len(levels) == 199
    assert levels[0] == pytest.approx(0.9010)
    assert levels[-1] == pytest.approx(1.0990)
    assert all(level > 0 for level in levels)


# OHLC conservative touch-detection strategy API (Stage 1).
from config.instrument import EURUSD_SPEC
from strategy.grid_strategy import (
    classify_candle_direction,
    get_fresh_actionable_levels,
    get_ohlc_touch_candidate,
    has_gap_beyond_levels,
    is_level_touched,
)


def test_ohlc_downward_candle_classification():
    # low < reference and high <= reference => downward.
    assert (
        classify_candle_direction(
            reference_close=1.08050,
            candle_low=1.07940,
            candle_high=1.08050,
        )
        == "DOWNWARD"
    )


def test_ohlc_upward_candle_classification():
    # high > reference and low >= reference => upward.
    assert (
        classify_candle_direction(
            reference_close=1.08050,
            candle_low=1.08050,
            candle_high=1.08160,
        )
        == "UPWARD"
    )


def test_ohlc_ambiguous_candle_classification_straddle():
    # Straddle around reference => ambiguous, no new entries.
    assert (
        classify_candle_direction(
            reference_close=1.08050,
            candle_low=1.07980,
            candle_high=1.08120,
        )
        == "AMBIGUOUS"
    )


@pytest.mark.parametrize(
    "reference_close,candle_low,candle_high,expected",
    [
        # Exact boundary at reference: one-sided range is directional.
        (1.08050, 1.07980, 1.08050, "DOWNWARD"),
        (1.08050, 1.08050, 1.08120, "UPWARD"),
        # No movement beyond reference on either side => ambiguous.
        (1.08050, 1.08050, 1.08050, "AMBIGUOUS"),
    ],
)
def test_ohlc_direction_exact_boundary_cases_relative_to_previous_close(
    reference_close, candle_low, candle_high, expected
):
    assert (
        classify_candle_direction(reference_close, candle_low, candle_high)
        == expected
    )


def test_ohlc_range_touch_detection_including_exact_high_low_equality():
    assert is_level_touched(1.07990, 1.08010, 1.08000) is True
    assert is_level_touched(1.07990, 1.08000, 1.08000) is True  # exact high
    assert is_level_touched(1.08000, 1.08010, 1.08000) is True  # exact low
    assert is_level_touched(1.08001, 1.08010, 1.08000) is False
    assert is_level_touched(1.07980, 1.07999, 1.08000) is False


def test_ohlc_upward_and_downward_gap_detection():
    grid_levels = [1.07900, 1.08000, 1.08100, 1.08200]
    # Up-gap: open > reference and a level lies in (reference, open].
    assert (
        has_gap_beyond_levels(
            reference_close=1.08000,
            candle_open=1.08150,
            grid_levels=grid_levels,
        )
        is True
    )
    # Down-gap: open < reference and a level lies in [open, reference).
    assert (
        has_gap_beyond_levels(
            reference_close=1.08100,
            candle_open=1.07950,
            grid_levels=grid_levels,
        )
        is True
    )
    # No gap beyond any grid level.
    assert (
        has_gap_beyond_levels(
            reference_close=1.08020,
            candle_open=1.08030,
            grid_levels=grid_levels,
        )
        is False
    )


def test_ohlc_gap_opening_exactly_on_grid_level_suppresses_entries():
    grid_levels = [1.07900, 1.08000, 1.08100]
    # Gap-to-level: open == level in gap interval => suppress entries.
    assert (
        has_gap_beyond_levels(
            reference_close=1.08000,
            candle_open=1.08100,
            grid_levels=grid_levels,
        )
        is True
    )
    assert (
        has_gap_beyond_levels(
            reference_close=1.08100,
            candle_open=1.08000,
            grid_levels=grid_levels,
        )
        is True
    )


def test_ohlc_fresh_touch_detection_uses_previous_candle_range():
    grid_levels = [1.07900, 1.08000, 1.08100]
    previous_candle = {"open": 1.08040, "high": 1.08060, "low": 1.08020, "close": 1.08050}
    # Downward, non-gapped candle touches 1.08000 for the first time.
    current_candle = {"open": 1.08040, "high": 1.08050, "low": 1.07990, "close": 1.08010}
    assert get_fresh_actionable_levels(
        previous_candle, current_candle, grid_levels
    ) == [1.08000]


def test_ohlc_excludes_levels_equal_to_previous_close():
    grid_levels = [1.07900, 1.08000, 1.08100]
    previous_candle = {"open": 1.08020, "high": 1.08040, "low": 1.08010, "close": 1.08000}
    # Candle touches 1.08000 but it equals reference/previous close => excluded.
    current_candle = {"open": 1.08010, "high": 1.08020, "low": 1.07990, "close": 1.07995}
    assert get_fresh_actionable_levels(
        previous_candle, current_candle, grid_levels
    ) == []


def test_ohlc_excludes_levels_already_touched_by_previous_candle():
    grid_levels = [1.07900, 1.08000, 1.08100]
    # Previous range already touched 1.08000.
    previous_candle = {"open": 1.08040, "high": 1.08050, "low": 1.07990, "close": 1.08030}
    # Current range still touches 1.08000 but it is not a fresh touch.
    current_candle = {"open": 1.08020, "high": 1.08030, "low": 1.07995, "close": 1.08010}
    assert get_fresh_actionable_levels(
        previous_candle, current_candle, grid_levels
    ) == []


def test_ohlc_zero_actionable_levels():
    grid_levels = [1.07900, 1.08000, 1.08100]
    previous_candle = {"open": 1.08040, "high": 1.08060, "low": 1.08030, "close": 1.08050}
    # Downward but touches no grid level.
    current_candle = {"open": 1.08045, "high": 1.08050, "low": 1.08030, "close": 1.08035}
    assert (
        get_ohlc_touch_candidate(previous_candle, current_candle, grid_levels) is None
    )


def test_ohlc_exactly_one_actionable_level():
    grid_levels = [1.07900, 1.08000, 1.08100]
    previous_candle = {"open": 1.08060, "high": 1.08070, "low": 1.08040, "close": 1.08050}
    current_candle = {"open": 1.08040, "high": 1.08050, "low": 1.07990, "close": 1.08010}
    candidate = get_ohlc_touch_candidate(previous_candle, current_candle, grid_levels)
    assert candidate == {"action": "BUY", "price": 1.08000}


def test_ohlc_multiple_actionable_levels_suppress_all_candidates():
    grid_levels = [1.07800, 1.07900, 1.08000]
    previous_candle = {"open": 1.08040, "high": 1.08060, "low": 1.08020, "close": 1.08050}
    # Downward candle freshly touches 1.08000 and 1.07900 in same bar.
    current_candle = {"open": 1.08040, "high": 1.08050, "low": 1.07890, "close": 1.07910}
    assert get_fresh_actionable_levels(
        previous_candle, current_candle, grid_levels
    ) == [1.07900, 1.08000]
    assert (
        get_ohlc_touch_candidate(previous_candle, current_candle, grid_levels) is None
    )


def test_ohlc_buy_mapping_for_downward_movement():
    grid_levels = [1.07900, 1.08000, 1.08100]
    previous_candle = {"open": 1.08140, "high": 1.08150, "low": 1.08120, "close": 1.08130}
    # Downward, single fresh touch of 1.08100.
    current_candle = {"open": 1.08120, "high": 1.08130, "low": 1.08090, "close": 1.08105}
    candidate = get_ohlc_touch_candidate(previous_candle, current_candle, grid_levels)
    assert candidate is not None
    assert candidate["action"] == "BUY"
    assert candidate["price"] == 1.08100


def test_ohlc_sell_mapping_for_upward_movement():
    grid_levels = [1.07900, 1.08000, 1.08100]
    previous_candle = {"open": 1.07960, "high": 1.07980, "low": 1.07940, "close": 1.07950}
    # Upward, single fresh touch of 1.08000.
    current_candle = {"open": 1.07960, "high": 1.08010, "low": 1.07950, "close": 1.07990}
    candidate = get_ohlc_touch_candidate(previous_candle, current_candle, grid_levels)
    assert candidate is not None
    assert candidate["action"] == "SELL"
    assert candidate["price"] == 1.08000


def test_ohlc_deterministic_instrument_aware_price_comparisons():
    spec_5dp = EURUSD_SPEC
    # 1.234565 is a half-tick boundary at 5dp and normalizes to 1.23457 (ROUND_HALF_UP).
    assert (
        classify_candle_direction(
            reference_close=1.234565,
            candle_low=1.23450,
            candle_high=1.234565,
            instrument=spec_5dp,
        )
        == "DOWNWARD"
    )
    assert is_level_touched(1.23456, 1.234565, 1.23457, instrument=spec_5dp) is True

    grid_levels = [1.23455, 1.23456, 1.23457]
    previous_candle = {
        "open": 1.23460,
        "high": 1.23462,
        "low": 1.23458,
        "close": 1.234565,  # normalizes to 1.23457 (reference)
    }
    current_candle = {
        "open": 1.23457,
        "high": 1.234565,  # normalizes to 1.23457
        "low": 1.234555,   # normalizes to 1.23456
        "close": 1.23456,
    }
    # 1.23457 equals normalized reference so it is excluded; 1.23456 is a fresh touch.
    candidate = get_ohlc_touch_candidate(
        previous_candle, current_candle, grid_levels, instrument=spec_5dp
    )
    assert candidate == {"action": "BUY", "price": 1.23456}


# Stage 2 hardening for OHLC strategy helpers.

SPEC_4DP = make_eurusd_4dp_spec()


@pytest.mark.parametrize(
    "func,kwargs",
    [
        (
            classify_candle_direction,
            {"reference_close": float("nan"), "candle_low": 1.0790, "candle_high": 1.0800},
        ),
        (
            classify_candle_direction,
            {"reference_close": 1.0800, "candle_low": float("inf"), "candle_high": 1.0800},
        ),
        (
            classify_candle_direction,
            {"reference_close": 1.0800, "candle_low": 1.0790, "candle_high": -1.0},
        ),
        (
            classify_candle_direction,
            {"reference_close": 0.0, "candle_low": 1.0790, "candle_high": 1.0800},
        ),
        (
            is_level_touched,
            {"candle_low": 1.0790, "candle_high": 1.0800, "level": float("-inf")},
        ),
        (
            is_level_touched,
            {"candle_low": 1.0790, "candle_high": 1.0800, "level": 0.0},
        ),
        (
            has_gap_beyond_levels,
            {"reference_close": float("nan"), "candle_open": 1.0810, "grid_levels": [1.0800]},
        ),
        (
            has_gap_beyond_levels,
            {"reference_close": 1.0800, "candle_open": -1.0, "grid_levels": [1.0810]},
        ),
    ],
)
def test_ohlc_helpers_reject_non_finite_or_non_positive_prices(func, kwargs):
    with pytest.raises(ValueError):
        func(**kwargs)


def test_ohlc_helpers_reject_invalid_instrument_specification():
    with pytest.raises((TypeError, ValueError, AttributeError)):
        classify_candle_direction(
            reference_close=1.0805,
            candle_low=1.0795,
            candle_high=1.0805,
            instrument=None,
        )
    with pytest.raises((TypeError, ValueError, AttributeError)):
        has_gap_beyond_levels(
            reference_close=1.0800,
            candle_open=1.0815,
            grid_levels=[1.0810],
            instrument=object(),
        )


def test_get_fresh_actionable_levels_rejects_invalid_candle_structure_high_below_low():
    previous_candle = {"open": 1.0804, "high": 1.0806, "low": 1.0802, "close": 1.0805}
    current_candle = {"open": 1.0804, "high": 1.0799, "low": 1.0805, "close": 1.0801}
    with pytest.raises(ValueError):
        get_fresh_actionable_levels(previous_candle, current_candle, [1.0800])


def test_get_fresh_actionable_levels_rejects_missing_candle_fields_clearly():
    previous_candle = {"open": 1.0804, "high": 1.0806, "low": 1.0802}  # missing close
    current_candle = {"open": 1.0804, "high": 1.0805, "low": 1.0799, "close": 1.0801}
    with pytest.raises((KeyError, ValueError)):
        get_fresh_actionable_levels(previous_candle, current_candle, [1.0800])

    previous_candle = {"open": 1.0804, "high": 1.0806, "low": 1.0802, "close": 1.0805}
    current_candle = {"open": 1.0804, "low": 1.0799, "close": 1.0801}  # missing high
    with pytest.raises((KeyError, ValueError)):
        get_fresh_actionable_levels(previous_candle, current_candle, [1.0800])


def test_get_fresh_actionable_levels_rejects_invalid_grid_levels():
    previous_candle = {"open": 1.0804, "high": 1.0806, "low": 1.0802, "close": 1.0805}
    current_candle = {"open": 1.0804, "high": 1.0805, "low": 1.0799, "close": 1.0801}
    with pytest.raises(ValueError):
        get_fresh_actionable_levels(previous_candle, current_candle, [1.0800, float("nan")])
    with pytest.raises(ValueError):
        get_fresh_actionable_levels(previous_candle, current_candle, [0.0])


def test_duplicate_normalized_grid_levels_do_not_count_as_multiple_physical_levels():
    previous_candle = {"open": 1.0806, "high": 1.0807, "low": 1.0804, "close": 1.0805}
    # Downward, single fresh physical touch of 1.0800.
    current_candle = {"open": 1.0804, "high": 1.0805, "low": 1.0799, "close": 1.0801}
    grid_levels = [1.0800, 1.0800]
    assert get_fresh_actionable_levels(previous_candle, current_candle, grid_levels) == [
        1.0800
    ]
    assert get_ohlc_touch_candidate(
        previous_candle, current_candle, grid_levels
    ) == {"action": "BUY", "price": 1.0800}


def test_unsorted_grid_levels_have_deterministic_actionable_behavior():
    previous_candle = {"open": 1.0806, "high": 1.0807, "low": 1.0804, "close": 1.0805}
    # Downward candle freshly touches two physical levels (1.0790 and 1.0800).
    current_candle = {"open": 1.0804, "high": 1.0805, "low": 1.0789, "close": 1.0791}
    unsorted_levels = [1.0800, 1.0780, 1.0790]
    # Both levels must be recognized as actionable regardless of input order, so
    # multiple-actionable suppression applies deterministically.
    assert get_fresh_actionable_levels(
        previous_candle, current_candle, unsorted_levels
    ) == get_fresh_actionable_levels(
        previous_candle, current_candle, sorted(unsorted_levels)
    )
    assert (
        get_ohlc_touch_candidate(previous_candle, current_candle, unsorted_levels)
        is None
    )


def test_ohlc_helpers_support_four_decimal_instrument():
    grid_levels = [1.0790, 1.0800, 1.0810]
    assert (
        classify_candle_direction(
            reference_close=1.0800,
            candle_low=1.0794,
            candle_high=1.0800,
            instrument=SPEC_4DP,
        )
        == "DOWNWARD"
    )
    assert (
        classify_candle_direction(
            reference_close=1.0800,
            candle_low=1.0800,
            candle_high=1.0806,
            instrument=SPEC_4DP,
        )
        == "UPWARD"
    )
    assert is_level_touched(1.0799, 1.0800, 1.0800, instrument=SPEC_4DP) is True
    assert (
        has_gap_beyond_levels(
            reference_close=1.0800,
            candle_open=1.0810,
            grid_levels=grid_levels,
            instrument=SPEC_4DP,
        )
        is True
    )
    previous_candle = {"open": 1.0804, "high": 1.0805, "low": 1.0802, "close": 1.0804}
    current_candle = {"open": 1.0803, "high": 1.0804, "low": 1.0799, "close": 1.0801}
    assert get_fresh_actionable_levels(
        previous_candle, current_candle, grid_levels, instrument=SPEC_4DP
    ) == [1.0800]
    assert get_ohlc_touch_candidate(
        previous_candle, current_candle, grid_levels, instrument=SPEC_4DP
    ) == {"action": "BUY", "price": 1.0800}


def test_previous_physical_touch_blocks_repeat_even_if_previous_candle_was_ambiguous():
    grid_levels = [1.0790, 1.0800, 1.0810]
    # Previous candle is ambiguous (straddles reference) but its range physically touches 1.0800.
    previous_candle = {"open": 1.0801, "high": 1.0806, "low": 1.0799, "close": 1.0805}
    current_candle = {"open": 1.0804, "high": 1.0805, "low": 1.0798, "close": 1.0801}
    assert get_fresh_actionable_levels(previous_candle, current_candle, grid_levels) == []
    assert get_ohlc_touch_candidate(previous_candle, current_candle, grid_levels) is None


def test_previous_physical_touch_blocks_repeat_even_if_previous_candle_was_gap_suppressed():
    grid_levels = [1.0790, 1.0800, 1.0810]
    # Previous candle gaps beyond 1.0810 (entry-suppressed) but range touches 1.0800.
    previous_candle = {"open": 1.0810, "high": 1.0812, "low": 1.0799, "close": 1.0806}
    current_candle = {"open": 1.0804, "high": 1.0805, "low": 1.0798, "close": 1.0801}
    assert get_fresh_actionable_levels(previous_candle, current_candle, grid_levels) == []
    assert get_ohlc_touch_candidate(previous_candle, current_candle, grid_levels) is None
