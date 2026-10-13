import pytest

from strategy.grid_strategy import detect_grid_crossing
from strategy.grid_strategy import generate_grid_signals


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