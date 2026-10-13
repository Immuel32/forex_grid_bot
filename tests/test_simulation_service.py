import pandas as pd
import pytest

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