import pytest

from strategy.grid_strategy import detect_grid_crossing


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