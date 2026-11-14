from decimal import Decimal

import pandas as pd
import pytest

from config.instrument import EURUSD_SPEC, InstrumentSpec
from execution.order_manager import simulated_orders
from simulation.simulation_service import run_simulation


@pytest.fixture(autouse=True)
def clear_simulated_orders():
    """Prevent orders from previous tests affecting the results."""
    simulated_orders.clear()


@pytest.fixture
def sample_market_file(tmp_path):
    """Create a small historical dataset for testing."""

    data = pd.DataFrame({
        "time": [
            "2026-10-12T10:00:00Z",
            "2026-10-12T10:05:00Z",
        ],
        "open": [1.0805, 1.0805],
        "high": [1.0806, 1.0806],
        "low": [1.0804, 1.0794],
        "close": [1.0805, 1.0795],
        "volume": [100, 120],
    })

    file_path = tmp_path / "sample_market.csv"
    data.to_csv(file_path, index=False)

    return str(file_path)


def test_simulation_processes_market_data(sample_market_file):
    result = run_simulation(sample_market_file)

    assert result["candles_processed"] == 2
    assert len(result["grid_levels"]) == 7
    assert len(result["signals"]) > 0


def test_simulation_creates_approved_order(sample_market_file):
    result = run_simulation(sample_market_file)

    assert len(result["orders"]) > 0
    assert result["orders"][0]["status"] == "SIMULATED"
    assert len(result["account"].open_positions) > 0


def test_simulation_rejects_order_at_daily_loss_limit(
    sample_market_file,
):
    result = run_simulation(
        sample_market_file,
        daily_loss=0.10,
    )

    assert len(result["orders"]) > 0
    assert all(
        order["status"] == "REJECTED"
        for order in result["orders"]
    )
    assert result["account"].open_positions == []


def test_simulation_rejects_invalid_quantity(sample_market_file):
    with pytest.raises(ValueError):
        run_simulation(
            sample_market_file,
            quantity=0,
        )


def test_simulation_requires_at_least_two_candles(tmp_path):
    data = pd.DataFrame({
        "time": ["2026-10-12T10:00:00Z"],
        "open": [1.0805],
        "high": [1.0806],
        "low": [1.0804],
        "close": [1.0805],
        "volume": [100],
    })

    file_path = tmp_path / "one_candle.csv"
    data.to_csv(file_path, index=False)

    with pytest.raises(ValueError):
        run_simulation(str(file_path))

def make_eurusd_4dp_spec():
    return InstrumentSpec(
        symbol="EURUSD",
        pip_size=Decimal("0.0001"),
        tick_size=Decimal("0.0001"),
        price_digits=4,
    )


def test_simulation_explicit_eurusd_spec_matches_default(sample_market_file):
    default_result = run_simulation(sample_market_file)
    _reset_simulated_orders()
    explicit_result = run_simulation(sample_market_file, instrument=EURUSD_SPEC)

    assert explicit_result["candles_processed"] == default_result["candles_processed"]
    assert explicit_result["grid_levels"] == default_result["grid_levels"]
    assert explicit_result["signals"] == default_result["signals"]
    assert [
        {k: v for k, v in o.items() if k != "order_id" and k != "timestamp"}
        for o in explicit_result["orders"]
    ] == [
        {k: v for k, v in o.items() if k != "order_id" and k != "timestamp"}
        for o in default_result["orders"]
    ]
    assert [
        {k: v for k, v in e.items() if k != "position_id"}
        for e in explicit_result["exits"]
    ] == [
        {k: v for k, v in e.items() if k != "position_id"}
        for e in default_result["exits"]
    ]
    assert explicit_result["account"].balance == pytest.approx(default_result["account"].balance)


def _reset_simulated_orders():
    """Prevent orders from previous simulations affecting the results."""
    simulated_orders.clear()


def test_simulation_passes_4dp_instrument_to_grid_and_exit_calculations(tmp_path):
    """4-digit instrument is threaded to grid levels and exit (TP) calculations."""
    spec_4dp = make_eurusd_4dp_spec()

    data = pd.DataFrame({
        "time": [
            "2026-10-12T10:00:00Z",  # center close -> grid built
            "2026-10-12T10:05:00Z",  # crosses level down -> BUY signal/order
            "2026-10-12T10:10:00Z",  # moves up to TP -> exit
        ],
        "open":  [1.0800, 1.0800, 1.0790],
        "high":  [1.0801, 1.0801, 1.0805],
        "low":   [1.0799, 1.0789, 1.0789],
        "close": [1.0800, 1.0790, 1.0800],
        "volume": [100, 120, 110],
    })

    file_path = tmp_path / "sample_market_4dp_exit.csv"
    data.to_csv(file_path, index=False)

    result = run_simulation(str(file_path), instrument=spec_4dp)

    # Grid levels normalized to 4-digit instrument precision.
    assert result["grid_levels"] == [
        1.0770,
        1.0780,
        1.0790,
        1.0800,
        1.0810,
        1.0820,
        1.0830,
    ]
    assert all(isinstance(level, float) for level in result["grid_levels"])

    # Position opened on crossed grid level and exited at 4-digit TP (1.0800).
    assert len(result["orders"]) >= 1
    assert result["orders"][0]["status"] == "SIMULATED"
    assert result["orders"][0]["price"] == pytest.approx(1.0790)
    assert result["orders"][0]["stop_loss"] == pytest.approx(1.0780)

    assert len(result["exits"]) >= 1
    assert result["exits"][0]["reason"] == "TAKE_PROFIT"
    assert result["exits"][0]["exit_price"] == pytest.approx(1.0800)

    # Grid levels, exit TP, and order SL remain consistent with the same 4-dp config.
    assert result["grid_levels"][2] - result["grid_levels"][1] == pytest.approx(0.0010)
    assert result["orders"][0]["price"] - result["orders"][0]["stop_loss"] == pytest.approx(0.0010)
    assert result["exits"][0]["exit_price"] - result["orders"][0]["price"] == pytest.approx(0.0010)


def test_simulation_default_eurusd_outcomes_unchanged(sample_market_file):
    result = run_simulation(sample_market_file)

    assert result["candles_processed"] == 2
    assert result["grid_levels"] == [
        1.07750,
        1.07850,
        1.07950,
        1.08050,
        1.08150,
        1.08250,
        1.08350,
    ]
    assert len(result["signals"]) > 0
    assert result["signals"][0]["action"] == "BUY"
    assert result["signals"][0]["price"] == pytest.approx(1.07950)
    assert result["orders"][0]["status"] == "SIMULATED"
    assert result["orders"][0]["stop_loss"] == pytest.approx(1.07850)
