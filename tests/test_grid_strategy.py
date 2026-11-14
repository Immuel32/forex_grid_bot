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
