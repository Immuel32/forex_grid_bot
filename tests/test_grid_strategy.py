import pytest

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
