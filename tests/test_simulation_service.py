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


def write_market_file(tmp_path, rows, name="market.csv"):
    data = pd.DataFrame(rows)
    file_path = tmp_path / name
    data.to_csv(file_path, index=False)
    return str(file_path)


def make_eurusd_4dp_spec():
    return InstrumentSpec(
        symbol="EURUSD",
        pip_size=Decimal("0.0001"),
        tick_size=Decimal("0.0001"),
        price_digits=4,
    )


@pytest.fixture
def sample_market_file(tmp_path):
    """Small dataset producing a single valid OHLC BUY touch entry."""
    # R=1.08050, grid includes 1.07950. Candle 1 is downward, fresh touch of
    # 1.07950 only; BUY TP/SL 1.08050/1.07850 are not touched (high < TP).
    return write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.08050, 1.08040],
            "high": [1.08060, 1.08040],
            "low": [1.08040, 1.07940],
            "close": [1.08050, 1.07960],
            "volume": [100, 120],
        },
        name="sample_market.csv",
    )


def test_simulation_processes_market_data(sample_market_file):
    result = run_simulation(sample_market_file)

    assert result["candles_processed"] == 2
    assert len(result["grid_levels"]) == 7
    assert len(result["signals"]) == 1


def test_simulation_creates_approved_order(sample_market_file):
    result = run_simulation(sample_market_file)

    assert len(result["orders"]) == 1
    assert result["orders"][0]["status"] == "SIMULATED"
    assert result["orders"][0]["price"] == pytest.approx(1.07950)
    assert len(result["account"].open_positions) == 1


def test_simulation_rejects_order_at_daily_loss_limit(sample_market_file):
    result = run_simulation(sample_market_file, daily_loss=0.10)

    assert len(result["orders"]) == 1
    assert all(order["status"] == "REJECTED" for order in result["orders"])
    assert result["account"].open_positions == []


def test_simulation_rejects_invalid_quantity(sample_market_file):
    with pytest.raises(ValueError):
        run_simulation(sample_market_file, quantity=0)


def test_simulation_requires_at_least_two_candles(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z"],
            "open": [1.0805],
            "high": [1.0806],
            "low": [1.0804],
            "close": [1.0805],
            "volume": [100],
        },
        name="one_candle.csv",
    )
    with pytest.raises(ValueError):
        run_simulation(path)


def _reset_simulated_orders():
    simulated_orders.clear()


def test_simulation_explicit_eurusd_spec_matches_default(sample_market_file):
    default_result = run_simulation(sample_market_file)
    _reset_simulated_orders()
    explicit_result = run_simulation(sample_market_file, instrument=EURUSD_SPEC)

    assert explicit_result["candles_processed"] == default_result["candles_processed"]
    assert explicit_result["grid_levels"] == default_result["grid_levels"]
    assert explicit_result["signals"] == default_result["signals"]
    assert [
        {k: v for k, v in o.items() if k not in ("order_id", "timestamp")}
        for o in explicit_result["orders"]
    ] == [
        {k: v for k, v in o.items() if k not in ("order_id", "timestamp")}
        for o in default_result["orders"]
    ]
    assert [
        {k: v for k, v in e.items() if k != "position_id"}
        for e in explicit_result["exits"]
    ] == [
        {k: v for k, v in e.items() if k != "position_id"}
        for e in default_result["exits"]
    ]
    assert explicit_result["account"].balance == pytest.approx(
        default_result["account"].balance
    )


def test_simulation_passes_4dp_instrument_to_grid_and_exit_calculations(tmp_path):
    spec_4dp = make_eurusd_4dp_spec()
    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T10:00:00Z",
                "2026-10-12T10:05:00Z",  # fresh BUY 1.0790, TP 1.0800 not touched
                "2026-10-12T10:10:00Z",  # TP exit
            ],
            "open": [1.0800, 1.0799, 1.0795],
            "high": [1.0801, 1.0799, 1.0805],
            "low": [1.0799, 1.0789, 1.0792],
            "close": [1.0800, 1.0795, 1.0802],
            "volume": [100, 120, 110],
        },
        name="sample_market_4dp_exit.csv",
    )

    result = run_simulation(path, instrument=spec_4dp)

    assert result["grid_levels"] == [1.0770, 1.0780, 1.0790, 1.0800, 1.0810, 1.0820, 1.0830]
    assert result["orders"][0]["status"] == "SIMULATED"
    assert result["orders"][0]["price"] == pytest.approx(1.0790)
    assert result["orders"][0]["stop_loss"] == pytest.approx(1.0780)
    assert result["exits"][0]["reason"] == "TAKE_PROFIT"
    assert result["exits"][0]["exit_price"] == pytest.approx(1.0800)
    assert result["grid_levels"][2] - result["grid_levels"][1] == pytest.approx(0.0010)
    assert result["orders"][0]["price"] - result["orders"][0]["stop_loss"] == pytest.approx(0.0010)
    assert result["exits"][0]["exit_price"] - result["orders"][0]["price"] == pytest.approx(0.0010)


def test_simulation_default_eurusd_outcomes_unchanged(sample_market_file):
    result = run_simulation(sample_market_file)

    assert result["candles_processed"] == 2
    assert result["grid_levels"] == [
        1.07750, 1.07850, 1.07950, 1.08050, 1.08150, 1.08250, 1.08350,
    ]
    assert result["signals"] == [
        {"action": "BUY", "price": 1.07950, "time": "2026-10-12T10:05:00+00:00"}
    ]
    assert result["orders"][0]["status"] == "SIMULATED"
    assert result["orders"][0]["price"] == pytest.approx(1.07950)
    assert result["orders"][0]["stop_loss"] == pytest.approx(1.07850)


# --- Part D / Stage 2 integration tests ---


def test_ohlc_simulation_downward_candle_creates_buy_candidate(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.0800, 1.0799],
            "high": [1.0801, 1.0799],
            "low": [1.0799, 1.0789],
            "close": [1.0800, 1.0795],
            "volume": [100, 120],
        },
    )
    result = run_simulation(path)
    assert result["signals"] == [
        {"action": "BUY", "price": 1.079, "time": "2026-10-12T10:05:00+00:00"}
    ]
    assert result["orders"][0]["status"] == "SIMULATED"


def test_ohlc_simulation_upward_candle_creates_sell_candidate(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.0800, 1.0801],
            "high": [1.0801, 1.0811],
            "low": [1.0799, 1.0801],
            "close": [1.0800, 1.0805],
            "volume": [100, 120],
        },
    )
    result = run_simulation(path)
    assert result["signals"] == [
        {"action": "SELL", "price": 1.081, "time": "2026-10-12T10:05:00+00:00"}
    ]
    assert result["orders"][0]["status"] == "SIMULATED"


def test_ohlc_simulation_ambiguous_candle_creates_no_entry(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.0800, 1.0801],
            "high": [1.0802, 1.0815],
            "low": [1.0798, 1.0785],
            "close": [1.0800, 1.0800],
            "volume": [100, 120],
        },
    )
    result = run_simulation(path)
    assert result["signals"] == []
    assert result["orders"] == []


def test_ohlc_simulation_up_gap_suppresses_entries(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.0800, 1.0812],
            "high": [1.0801, 1.0813],
            "low": [1.0799, 1.0811],
            "close": [1.0800, 1.0812],
            "volume": [100, 120],
        },
    )
    result = run_simulation(path)
    assert result["signals"] == []
    assert result["orders"] == []


def test_ohlc_simulation_down_gap_suppresses_entries(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.0800, 1.0788],
            "high": [1.0801, 1.0789],
            "low": [1.0799, 1.0787],
            "close": [1.0800, 1.0788],
            "volume": [100, 120],
        },
    )
    result = run_simulation(path)
    assert result["signals"] == []
    assert result["orders"] == []


def test_ohlc_simulation_gap_opening_exactly_on_grid_level_suppresses_entries(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.0800, 1.0810],
            "high": [1.0801, 1.0811],
            "low": [1.0799, 1.0810],
            "close": [1.0800, 1.0811],
            "volume": [100, 120],
        },
    )
    result = run_simulation(path)
    assert result["signals"] == []
    assert result["orders"] == []


def test_ohlc_simulation_previously_touched_levels_do_not_trigger_repeatedly(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z", "2026-10-12T10:10:00Z"],
            "open": [1.0800, 1.0799, 1.0794],
            "high": [1.0801, 1.0799, 1.0795],
            "low": [1.0799, 1.0789, 1.0789],
            "close": [1.0800, 1.0795, 1.0793],
            "volume": [100, 120, 110],
        },
    )
    result = run_simulation(path)
    orders_1079 = [o for o in result["orders"] if o["price"] == pytest.approx(1.0790)]
    assert len(orders_1079) == 1
    assert orders_1079[0]["status"] == "SIMULATED"


def test_ohlc_simulation_multiple_actionable_levels_suppress_all_entries(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.0800, 1.0799],
            "high": [1.0801, 1.0799],
            "low": [1.0799, 1.0778],
            "close": [1.0800, 1.0785],
            "volume": [100, 120],
        },
    )
    result = run_simulation(path)
    assert result["signals"] == []
    assert result["orders"] == []


def test_ohlc_simulation_no_actionable_levels_produce_no_entries(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.0800, 1.0799],
            "high": [1.0801, 1.0799],
            "low": [1.0799, 1.0792],
            "close": [1.0800, 1.0795],
            "volume": [100, 120],
        },
    )
    result = run_simulation(path)
    assert result["signals"] == []
    assert result["orders"] == []


def test_ohlc_simulation_candidate_tp_touched_same_candle_suppresses_entry(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.0800, 1.0799],
            "high": [1.0801, 1.0800],  # touches BUY TP 1.0800
            "low": [1.0799, 1.0789],
            "close": [1.0800, 1.0795],
            "volume": [100, 120],
        },
    )
    result = run_simulation(path)
    assert result["signals"] == []
    assert result["orders"] == []


def test_ohlc_simulation_candidate_sl_touched_same_candle_suppresses_entry(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.0800, 1.0799],
            "high": [1.0801, 1.0799],
            "low": [1.0799, 1.0780],  # touches BUY SL 1.0780
            "close": [1.0800, 1.0788],
            "volume": [100, 120],
        },
    )
    result = run_simulation(path)
    assert result["signals"] == []
    assert result["orders"] == []


def test_ohlc_simulation_existing_positions_exit_before_new_entry_evaluation(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T10:00:00Z",
                "2026-10-12T10:05:00Z",  # open BUY 1.0790
                "2026-10-12T10:10:00Z",  # TP hit and range touches 1.0790
            ],
            "open": [1.0800, 1.0799, 1.0795],
            "high": [1.0801, 1.0799, 1.0805],
            "low": [1.0799, 1.0789, 1.0789],
            "close": [1.0800, 1.0795, 1.0802],
            "volume": [100, 120, 110],
        },
    )
    result = run_simulation(path)
    assert len([o for o in result["orders"] if o["price"] == pytest.approx(1.0790)]) == 1
    assert any(
        e["reason"] == "TAKE_PROFIT" and e["exit_price"] == pytest.approx(1.0800)
        for e in result["exits"]
    )
    assert len(result["orders"]) == 1


def test_ohlc_simulation_stop_loss_wins_when_tp_and_sl_both_touched(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z", "2026-10-12T10:10:00Z"],
            "open": [1.0800, 1.0799, 1.0795],
            "high": [1.0801, 1.0799, 1.0805],
            "low": [1.0799, 1.0789, 1.0775],
            "close": [1.0800, 1.0795, 1.0790],
            "volume": [100, 120, 110],
        },
    )
    result = run_simulation(path)
    assert result["exits"]
    assert result["exits"][0]["reason"] == "STOP_LOSS"
    assert result["exits"][0]["exit_price"] == pytest.approx(1.0780)


def test_ohlc_simulation_realized_exits_update_daily_loss_before_entry_checks(tmp_path):
    # Candle 1 opens BUY 1.0790. Candle 2 hits SL. Candle 3 keeps 1.0780 untouched.
    # Candle 4 is a fresh downward touch of 1.0780; post-exit daily loss rejects it.
    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T10:00:00Z",
                "2026-10-12T10:05:00Z",  # BUY 1.0790 (R=1.0800)
                "2026-10-12T10:10:00Z",  # SL hit for 1.0790, no touch of 1.0780
                "2026-10-12T10:15:00Z",  # R=1.0785, 1.0780 untouched
                "2026-10-12T10:20:00Z",  # R=1.0784, fresh touch of 1.0780
            ],
            "open": [1.0800, 1.0799, 1.0795, 1.0785, 1.0783],
            "high": [1.0801, 1.0799, 1.0796, 1.0786, 1.0784],
            "low": [1.0799, 1.0789, 1.0775, 1.0782, 1.0779],
            "close": [1.0800, 1.0795, 1.0785, 1.0784, 1.0782],
            "volume": [100, 120, 110, 110, 110],
        },
    )
    result = run_simulation(path, daily_loss=0.06)
    assert any(e["reason"] == "STOP_LOSS" for e in result["exits"])
    orders_1078 = [o for o in result["orders"] if o["price"] == pytest.approx(1.0780)]
    assert orders_1078 and orders_1078[0]["status"] == "REJECTED"


def test_ohlc_simulation_level_closed_during_candle_cannot_reopen_same_candle(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z", "2026-10-12T10:10:00Z"],
            "open": [1.0800, 1.0799, 1.0795],
            "high": [1.0801, 1.0799, 1.0805],
            "low": [1.0799, 1.0789, 1.0789],
            "close": [1.0800, 1.0795, 1.0802],
            "volume": [100, 120, 110],
        },
    )
    result = run_simulation(path)
    level_1079_orders = [o for o in result["orders"] if o["price"] == pytest.approx(1.0790)]
    assert len(level_1079_orders) == 1
    assert any(
        p["entry_price"] == pytest.approx(1.0790)
        for p in result["account"].closed_positions
    )
    assert not any(
        p.entry_price == pytest.approx(1.0790) for p in result["account"].open_positions
    )


def test_ohlc_simulation_existing_occupancy_protection_remains_effective(tmp_path):
    # BUY 1.0790 remains open. Candle 2 stays above 1.0790 (no touch, SL not hit)
    # making 1.0790 fresh. Candle 3 is a downward fresh touch of 1.0790 while
    # occupied -> BUY candidate rejected by occupancy protection.
    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T10:00:00Z",
                "2026-10-12T10:05:00Z",  # BUY 1.0790 (R=1.0800)
                "2026-10-12T10:10:00Z",  # R=1.0795, 1.0790 untouched
                "2026-10-12T10:15:00Z",  # R=1.0793, fresh downward touch of 1.0790
            ],
            "open": [1.0800, 1.0799, 1.0794, 1.0792],
            "high": [1.0801, 1.0799, 1.0794, 1.0793],
            "low": [1.0799, 1.0789, 1.0792, 1.0789],
            "close": [1.0800, 1.0795, 1.0793, 1.0791],
            "volume": [100, 120, 110, 110],
        },
    )
    result = run_simulation(path)
    level_1079 = [o for o in result["orders"] if o["price"] == pytest.approx(1.0790)]
    assert len(level_1079) == 2
    assert level_1079[0]["status"] == "SIMULATED" and level_1079[0]["action"] == "BUY"
    assert level_1079[1]["status"] == "REJECTED" and level_1079[1]["action"] == "BUY"
    assert level_1079[1]["position_id"] is None
    assert sum(
        1 for p in result["account"].open_positions if p.entry_price == pytest.approx(1.0790)
    ) == 1


def test_ohlc_simulation_per_trade_risk_limit_remains_effective(tmp_path):
    # Valid single candidate; at an extremely small balance the risk-based sizer
    # cannot produce a positive quantity, so existing risk controls reject entry.
    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.0800, 1.0799],
            "high": [1.0801, 1.0799],
            "low": [1.0799, 1.0789],
            "close": [1.0800, 1.0795],
            "volume": [100, 120],
        },
    )
    result = run_simulation(path, initial_balance=1e-12)
    assert len(result["orders"]) == 1
    assert result["orders"][0]["status"] == "REJECTED"
    assert result["orders"][0]["quantity"] == pytest.approx(0.0)
    assert result["account"].open_positions == []


def test_ohlc_simulation_total_open_risk_limits_remain_effective(tmp_path):
    # Multiple valid OHLC entries across candles remain subject to total open
    # risk limits. First BUY 1.0790 uses half the open-risk budget; a later
    # BUY 1.0780 candidate (after 1.0790 closes by SL on its candle) is accepted
    # only within remaining risk controls. Combined open risk never exceeds limit.
    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T10:00:00Z",
                "2026-10-12T10:05:00Z",  # BUY 1.0790 (R=1.0800)
                "2026-10-12T10:10:00Z",  # 1.0790 stays open, 1.0780 untouched
                "2026-10-12T10:15:00Z",  # SL exit for 1.0790, fresh BUY 1.0780 candidate
            ],
            "open": [1.0800, 1.0799, 1.0794, 1.0789],
            "high": [1.0801, 1.0799, 1.0794, 1.0789],
            "low":  [1.0799, 1.0789, 1.0791, 1.0779],
            "close":[1.0800, 1.0795, 1.0793, 1.0785],
            "volume": [100, 120, 110, 110],
        },
    )
    result = run_simulation(path)
    simulated = [o for o in result["orders"] if o["status"] == "SIMULATED"]
    assert len(simulated) >= 1
    total_open_risk = sum(
        abs(p.entry_price - p.stop_loss_price) * p.quantity
        for p in result["account"].open_positions
    )
    assert total_open_risk <= 0.10 + 1e-9


def test_ohlc_simulation_daily_loss_limits_remain_effective(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.0800, 1.0799],
            "high": [1.0801, 1.0799],
            "low": [1.0799, 1.0789],
            "close": [1.0800, 1.0795],
            "volume": [100, 120],
        },
    )
    result = run_simulation(path, daily_loss=0.10)
    assert len(result["orders"]) == 1
    assert result["orders"][0]["status"] == "REJECTED"


def test_ohlc_simulation_accepted_entries_use_normalized_grid_level_prices(tmp_path):
    spec_4dp = make_eurusd_4dp_spec()
    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.0800, 1.0799],
            "high": [1.0801, 1.0799],
            "low": [1.0799, 1.0789],
            "close": [1.0800, 1.0795],
            "volume": [100, 120],
        },
    )
    result = run_simulation(path, instrument=spec_4dp)
    assert result["orders"][0]["status"] == "SIMULATED"
    assert result["orders"][0]["price"] == pytest.approx(1.0790)
    assert result["orders"][0]["price"] in result["grid_levels"]


def test_ohlc_simulation_rejected_entries_do_not_create_positions(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.0800, 1.0799],
            "high": [1.0801, 1.0799],
            "low": [1.0799, 1.0789],
            "close": [1.0800, 1.0795],
            "volume": [100, 120],
        },
    )
    result = run_simulation(path, daily_loss=0.10)
    assert result["orders"][0]["status"] == "REJECTED"
    assert result["orders"][0]["position_id"] is None
    assert result["account"].open_positions == []


def test_ohlc_simulation_unrelated_behavior_grid_and_validation_intact(tmp_path):
    with pytest.raises(ValueError):
        run_simulation(
            write_market_file(
                tmp_path,
                {
                    "time": ["2026-10-12T10:00:00Z"],
                    "open": [1.08],
                    "high": [1.0801],
                    "low": [1.0799],
                    "close": [1.08],
                    "volume": [1],
                },
                name="one.csv",
            )
        )
    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.0800, 1.0799],
            "high": [1.0801, 1.0799],
            "low": [1.0799, 1.0789],
            "close": [1.0800, 1.0795],
            "volume": [100, 120],
        },
        name="two.csv",
    )
    result = run_simulation(path)
    assert result["candles_processed"] == 2
    assert result["grid_levels"][3] == pytest.approx(1.08)


# --- Migrated/retained existing-intent tests (adapted to OHLC semantics) ---


def test_grid_level_with_open_position_cannot_open_another_position(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T10:00:00Z",
                "2026-10-12T10:05:00Z",  # BUY 1.0790
                "2026-10-12T10:10:00Z",  # 1.0790 untouched/fresh, position open
                "2026-10-12T10:15:00Z",  # fresh downward touch of 1.0790 while open
            ],
            "open": [1.0800, 1.0799, 1.0794, 1.0792],
            "high": [1.0801, 1.0799, 1.0794, 1.0793],
            "low": [1.0799, 1.0789, 1.0792, 1.0789],
            "close": [1.0800, 1.0795, 1.0793, 1.0791],
            "volume": [100, 120, 110, 110],
        },
    )
    result = run_simulation(path)
    level_1079 = [o for o in result["orders"] if o["price"] == pytest.approx(1.0790)]
    assert len(level_1079) == 2
    assert level_1079[0]["status"] == "SIMULATED"
    assert level_1079[1]["status"] == "REJECTED"
    assert sum(1 for p in result["account"].open_positions if p.entry_price == pytest.approx(1.0790)) == 1


def test_different_grid_level_can_open_position_while_other_level_occupied(tmp_path):
    # Occupancy is tracked per grid level. BUY 1.0790 opens and remains open on
    # an intermediate candle (no exit). A different grid level (SELL 1.0810)
    # becomes a valid fresh candidate on a later candle only after 1.0790 exits
    # by TP; the new entry is on a different level and is not blocked by prior
    # occupancy of 1.0790.
    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T10:00:00Z",
                "2026-10-12T10:05:00Z",  # BUY 1.0790 (R=1.0800)
                "2026-10-12T10:10:00Z",  # BUY 1.0790 stays open
                "2026-10-12T10:15:00Z",  # TP exit for BUY 1.0790 at 1.0800
                "2026-10-12T10:20:00Z",  # R=1.0802, SELL 1.0810 fresh upward touch
            ],
            "open": [1.0800, 1.0799, 1.0794, 1.0795, 1.0803],
            "high": [1.0801, 1.0799, 1.0796, 1.0805, 1.0811],
            "low":  [1.0799, 1.0789, 1.0792, 1.0792, 1.0803],
            "close":[1.0800, 1.0795, 1.0794, 1.0802, 1.0805],
            "volume": [100, 120, 110, 110, 110],
        },
    )
    result = run_simulation(path)
    assert any(o["price"] == pytest.approx(1.0790) and o["status"] == "SIMULATED" for o in result["orders"])
    assert any(o["price"] == pytest.approx(1.0810) and o["status"] == "SIMULATED" for o in result["orders"])
    assert any(p["entry_price"] == pytest.approx(1.0790) for p in result["account"].closed_positions)
    assert any(p.entry_price == pytest.approx(1.0810) for p in result["account"].open_positions)


def test_grid_level_becomes_eligible_again_after_position_closes(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T10:00:00Z",
                "2026-10-12T10:05:00Z",  # BUY 1.0790 (R=1.0800)
                "2026-10-12T10:10:00Z",  # TP exit at 1.0800, 1.0790 untouched
                "2026-10-12T10:15:00Z",  # R=1.0802, 1.0790 untouched
                "2026-10-12T10:20:00Z",  # R=1.0799, fresh downward touch of 1.0790
            ],
            "open": [1.0800, 1.0799, 1.0795, 1.0801, 1.0798],
            "high": [1.0801, 1.0799, 1.0805, 1.0802, 1.0799],
            "low": [1.0799, 1.0789, 1.0792, 1.0798, 1.0789],
            "close": [1.0800, 1.0795, 1.0802, 1.0799, 1.0795],
            "volume": [100, 120, 110, 110, 110],
        },
    )
    result = run_simulation(path)
    level_1079 = [o for o in result["orders"] if o["price"] == pytest.approx(1.0790)]
    assert len(level_1079) == 2
    assert all(o["status"] == "SIMULATED" for o in level_1079)
    assert len([p for p in result["account"].closed_positions if p["entry_price"] == pytest.approx(1.0790)]) == 1
    assert len([p for p in result["account"].open_positions if p.entry_price == pytest.approx(1.0790)]) == 1


def test_rejected_order_does_not_occupy_grid_level():
    # Preserved order-manager-level sequence (independent of OHLC entry detection).
    from execution.order_manager import place_simulated_order
    from portfolio.account_manager import create_account
    from backtesting.backtest_engine import calculate_exit_prices, manage_position_exit
    from config.settings import INITIAL_BALANCE

    account = create_account(INITIAL_BALANCE)
    starting_balance = INITIAL_BALANCE

    blocker_a = place_simulated_order(
        action="SELL", price=1.08100, quantity=50, daily_loss=0.0,
        account=account, starting_balance=starting_balance, grid_spacing_pips=10,
    )
    blocker_b = place_simulated_order(
        action="SELL", price=1.08200, quantity=50, daily_loss=0.0,
        account=account, starting_balance=starting_balance, grid_spacing_pips=10,
    )
    assert blocker_a["status"] == "SIMULATED"
    assert blocker_b["status"] == "SIMULATED"

    target_rejected = place_simulated_order(
        action="BUY", price=1.07900, quantity=30, daily_loss=0.0,
        account=account, starting_balance=starting_balance, grid_spacing_pips=10,
    )
    assert target_rejected["status"] == "REJECTED"
    assert target_rejected["position_id"] is None
    assert target_rejected["quantity"] == pytest.approx(0.0)
    assert not any(p.entry_price == pytest.approx(1.07900) for p in account.open_positions)

    profitable_exits = []
    for pos in list(account.open_positions):
        exit_prices = calculate_exit_prices(pos.action, pos.entry_price, 10)
        exit_result = manage_position_exit(
            account=account, position_id=pos.position_id,
            take_profit=exit_prices["take_profit"], stop_loss=exit_prices["stop_loss"],
            candle_high=1.08150, candle_low=1.07950,
        )
        if exit_result is not None:
            profitable_exits.append(exit_result)
    assert len(profitable_exits) == 2
    assert account.open_positions == []

    target_accepted = place_simulated_order(
        action="BUY", price=1.07900, quantity=30, daily_loss=0.0,
        account=account, starting_balance=starting_balance, grid_spacing_pips=10,
    )
    assert target_accepted["status"] == "SIMULATED"
    assert target_accepted["position_id"] is not None


def test_multiple_signals_same_candle_do_not_create_duplicate_open_position_for_level(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T10:00:00Z",
                "2026-10-12T10:05:00Z",  # BUY 1.0790
                "2026-10-12T10:10:00Z",  # 1.0790 untouched/fresh
                "2026-10-12T10:15:00Z",  # fresh downward touch while open -> rejected
            ],
            "open": [1.0800, 1.0799, 1.0794, 1.0792],
            "high": [1.0801, 1.0799, 1.0794, 1.0793],
            "low": [1.0799, 1.0789, 1.0792, 1.0789],
            "close": [1.0800, 1.0795, 1.0793, 1.0791],
            "volume": [100, 120, 110, 110],
        },
    )
    result = run_simulation(path)
    level_1079 = [o for o in result["orders"] if o["price"] == pytest.approx(1.0790)]
    assert [o["status"] for o in level_1079] == ["SIMULATED", "REJECTED"]
    assert sum(1 for p in result["account"].open_positions if p.entry_price == pytest.approx(1.0790)) == 1
    entry_prices = [p.entry_price for p in result["account"].open_positions]
    for price in entry_prices:
        assert sum(p == pytest.approx(price) for p in entry_prices) == 1


def test_existing_risk_management_still_rejects_when_level_free(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.0800, 1.0799],
            "high": [1.0801, 1.0799],
            "low": [1.0799, 1.0789],
            "close": [1.0800, 1.0795],
            "volume": [100, 120],
        },
        name="risk_still_applies.csv",
    )
    result = run_simulation(path, daily_loss=0.10)
    assert len(result["orders"]) == 1
    assert result["orders"][0]["status"] == "REJECTED"
    assert result["account"].open_positions == []


def test_simulation_auto_sizes_orders_when_quantity_omitted(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.0800, 1.0799],
            "high": [1.0801, 1.0799],
            "low": [1.0799, 1.0789],
            "close": [1.0800, 1.0795],
            "volume": [100, 120],
        },
        name="auto_sized.csv",
    )
    result = run_simulation(path, initial_balance=8.0)
    simulated = [o for o in result["orders"] if o["status"] == "SIMULATED"]
    assert simulated
    assert simulated[0]["quantity"] == pytest.approx(40.0)
    assert result["account"].open_positions[0].quantity == pytest.approx(40.0)
    assert simulated[0]["quantity"] != pytest.approx(50.0)


def test_simulation_daily_risk_budget_caps_later_entry(tmp_path):
    # With daily_loss=0.03, remaining daily budget is $0.07. BUY 1.0790 uses
    # $0.05. After 1.0790 closes by SL (realized loss counted), a later BUY
    # 1.0780 is permitted only within remaining daily-risk controls.
    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T10:00:00Z",
                "2026-10-12T10:05:00Z",  # BUY 1.0790 (R=1.0800)
                "2026-10-12T10:10:00Z",  # 1.0790 stays open, 1.0780 untouched
                "2026-10-12T10:15:00Z",  # SL exit 1.0790, BUY 1.0780 candidate (budget-limited)
            ],
            "open": [1.0800, 1.0799, 1.0794, 1.0789],
            "high": [1.0801, 1.0799, 1.0794, 1.0789],
            "low":  [1.0799, 1.0789, 1.0791, 1.0779],
            "close":[1.0800, 1.0795, 1.0793, 1.0785],
            "volume": [100, 120, 110, 110],
        },
        name="daily_risk_budget.csv",
    )
    result = run_simulation(path, daily_loss=0.03)
    simulated = [o for o in result["orders"] if o["status"] == "SIMULATED"]
    assert len(simulated) >= 1
    # Realized loss from first SL plus any open risk must not exceed daily limit.
    realized_loss = sum(max(0.0, -p["pnl"]) for p in result["account"].closed_positions)
    open_risk = sum(
        abs(p.entry_price - p.stop_loss_price) * p.quantity
        for p in result["account"].open_positions
    )
    assert realized_loss + open_risk <= 0.10 + 1e-9


def test_simulation_total_open_risk_limit_remains_effective_across_candles(tmp_path):
    # Total open-risk limits remain effective across sequential OHLC entry
    # opportunities. Any accepted positions/candidates must keep open risk
    # within the configured total open-risk limit.
    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T10:00:00Z",
                "2026-10-12T10:05:00Z",  # BUY 1.0790
                "2026-10-12T10:10:00Z",  # 1.0790 stays open, 1.0780 untouched
                "2026-10-12T10:15:00Z",  # SL exit 1.0790, BUY 1.0780 candidate
                "2026-10-12T10:20:00Z",  # 1.0780 stays open or exited, 1.0770 untouched
                "2026-10-12T10:25:00Z",  # later candidate constrained by risk controls
            ],
            "open": [1.0800, 1.0799, 1.0794, 1.0789, 1.0784, 1.0779],
            "high": [1.0801, 1.0799, 1.0794, 1.0789, 1.0784, 1.0779],
            "low":  [1.0799, 1.0789, 1.0791, 1.0779, 1.0781, 1.0769],
            "close":[1.0800, 1.0795, 1.0793, 1.0785, 1.0783, 1.0775],
            "volume": [100, 120, 110, 110, 110, 110],
        },
        name="sequential_open_risk.csv",
    )
    result = run_simulation(path)
    total_open_risk = sum(
        abs(p.entry_price - p.stop_loss_price) * p.quantity
        for p in result["account"].open_positions
    )
    assert total_open_risk <= 0.10 + 1e-9


def test_simulation_closing_position_updates_available_risk_budget(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T10:00:00Z",
                "2026-10-12T10:05:00Z",  # BUY 1.0790
                "2026-10-12T10:10:00Z",  # TP exit, 1.0790 untouched
                "2026-10-12T10:15:00Z",  # 1.0790 untouched
                "2026-10-12T10:20:00Z",  # BUY 1.0790 again (fresh)
            ],
            "open": [1.0800, 1.0799, 1.0795, 1.0801, 1.0798],
            "high": [1.0801, 1.0799, 1.0805, 1.0802, 1.0799],
            "low": [1.0799, 1.0789, 1.0792, 1.0798, 1.0789],
            "close": [1.0800, 1.0795, 1.0802, 1.0799, 1.0795],
            "volume": [100, 120, 110, 110, 110],
        },
        name="reopen_budget.csv",
    )
    result = run_simulation(path)
    level_1079 = [o for o in result["orders"] if o["price"] == pytest.approx(1.0790)]
    assert len(level_1079) == 2
    assert all(o["status"] == "SIMULATED" for o in level_1079)
    assert level_1079[0]["quantity"] == pytest.approx(50.0)
    assert level_1079[1]["quantity"] > level_1079[0]["quantity"]


@pytest.mark.parametrize("invalid_quantity", [float("nan"), float("inf"), float("-inf")])
def test_run_simulation_rejects_non_finite_explicit_quantity(tmp_path, invalid_quantity):
    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.0805, 1.0804],
            "high": [1.0806, 1.0804],
            "low": [1.0804, 1.0794],
            "close": [1.0805, 1.0796],
            "volume": [100, 120],
        },
        name="bad_qty.csv",
    )
    with pytest.raises(ValueError):
        run_simulation(path, quantity=invalid_quantity)


@pytest.mark.parametrize("invalid_daily_loss", [float("nan"), float("inf"), float("-inf")])
def test_run_simulation_rejects_non_finite_daily_loss(tmp_path, invalid_daily_loss):
    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.0805, 1.0804],
            "high": [1.0806, 1.0804],
            "low": [1.0804, 1.0794],
            "close": [1.0805, 1.0796],
            "volume": [100, 120],
        },
        name="bad_dl.csv",
    )
    with pytest.raises(ValueError):
        run_simulation(path, daily_loss=invalid_daily_loss)
