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


def test_grid_level_with_open_position_cannot_open_another_position(tmp_path):
    # 1.08000 center. Price moves down crossing 1.07900, then up crossing it again
    # while the 1.07900 BUY position remains open (no TP/SL hit). The same level
    # must not open another position while occupied.
    data = pd.DataFrame({
        "time": [
            "2026-10-12T10:00:00Z",
            "2026-10-12T10:05:00Z",
            "2026-10-12T10:10:00Z",
        ],
        "open":  [1.0800, 1.0800, 1.0785],
        "high":  [1.0801, 1.0801, 1.0796],
        "low":   [1.0799, 1.0784, 1.0784],
        "close": [1.0800, 1.0785, 1.0795],
        "volume": [100, 120, 110],
    })

    file_path = tmp_path / "same_level_revisit.csv"
    data.to_csv(file_path, index=False)

    result = run_simulation(str(file_path))

    level_1079_orders = [
        o for o in result["orders"]
        if o["price"] == pytest.approx(1.0790)
    ]

    # Initial fill opens the level; revisit while still open must be rejected.
    assert len(level_1079_orders) == 2
    assert level_1079_orders[0]["action"] == "BUY"
    assert level_1079_orders[0]["status"] == "SIMULATED"
    assert level_1079_orders[0]["position_id"] is not None
    assert level_1079_orders[1]["action"] == "SELL"
    assert level_1079_orders[1]["status"] == "REJECTED"
    assert level_1079_orders[1]["position_id"] is None

    open_entry_prices = [p.entry_price for p in result["account"].open_positions]
    assert sum(p == pytest.approx(1.0790) for p in open_entry_prices) == 1


def test_different_grid_level_can_open_position_while_other_level_occupied(tmp_path):
    # One candle crosses multiple levels downward: both levels receive signals and
    # each unoccupied level can open (occupancy is per level, not global).
    data = pd.DataFrame({
        "time": [
            "2026-10-12T10:00:00Z",
            "2026-10-12T10:05:00Z",
        ],
        "open":  [1.0800, 1.0800],
        "high":  [1.0801, 1.0801],
        "low":   [1.0799, 1.0774],
        "close": [1.0800, 1.0775],
        "volume": [100, 120],
    })

    file_path = tmp_path / "different_level_open.csv"
    data.to_csv(file_path, index=False)

    result = run_simulation(str(file_path))

    level_1079_orders = [o for o in result["orders"] if o["price"] == pytest.approx(1.0790)]
    level_1078_orders = [o for o in result["orders"] if o["price"] == pytest.approx(1.0780)]

    assert level_1079_orders and level_1079_orders[0]["status"] == "SIMULATED"
    assert level_1078_orders and level_1078_orders[0]["status"] == "SIMULATED"

    open_entry_prices = [p.entry_price for p in result["account"].open_positions]
    assert sum(p == pytest.approx(1.0790) for p in open_entry_prices) == 1
    assert sum(p == pytest.approx(1.0780) for p in open_entry_prices) == 1


def test_grid_level_becomes_eligible_again_after_position_closes(tmp_path):
    # Level 1.07900 opens and exits at take-profit, then is crossed again later.
    # The reopened position must be allowed because the prior one is closed.
    data = pd.DataFrame({
        "time": [
            "2026-10-12T10:00:00Z",
            "2026-10-12T10:05:00Z",
            "2026-10-12T10:10:00Z",
            "2026-10-12T10:15:00Z",
        ],
        "open":  [1.0800, 1.0800, 1.0790, 1.0800],
        "high":  [1.0801, 1.0801, 1.0805, 1.0801],
        "low":   [1.0799, 1.0789, 1.0789, 1.0789],
        "close": [1.0800, 1.0790, 1.0800, 1.0790],
        "volume": [100, 120, 110, 130],
    })

    file_path = tmp_path / "level_reopen_after_close.csv"
    data.to_csv(file_path, index=False)

    result = run_simulation(str(file_path))

    level_1079_orders = [
        o for o in result["orders"]
        if o["price"] == pytest.approx(1.0790)
    ]

    assert len(level_1079_orders) == 2
    assert all(o["status"] == "SIMULATED" for o in level_1079_orders)
    assert all(o["position_id"] is not None for o in level_1079_orders)

    closed_level_1079 = [
        p for p in result["account"].closed_positions
        if p["entry_price"] == pytest.approx(1.0790)
    ]
    open_level_1079 = [
        p for p in result["account"].open_positions
        if p.entry_price == pytest.approx(1.0790)
    ]
    assert len(closed_level_1079) == 1
    assert len(open_level_1079) == 1


def test_rejected_order_does_not_occupy_grid_level():
    # Deterministic sequence proving a risk-rejected (non-opened) order does not
    # occupy its grid level. With Stage 2 daily/open-risk budgeting, combined
    # open-position risk exhausts both remaining open-risk and remaining daily
    # budget for the target level (safe size 0.0) so the first attempt is
    # rejected without opening a position; after blockers close profitably the
    # same level is accepted.
    # Blocker A: SELL 1.08100 qty 40 ($0.04). Blocker B: SELL 1.08200 qty 40 ($0.04).
    # Target:    BUY  1.07900 (10-pip stop). Open risk $0.08 => remaining open/daily
    # budget $0.02 exhausted for an additional trade? with 0.02 available sizing would
    # allow 20u, so use blockers totaling $0.10 open risk to force zero safe size.
    from execution.order_manager import place_simulated_order
    from portfolio.account_manager import create_account
    from backtesting.backtest_engine import calculate_exit_prices, manage_position_exit
    from config.settings import INITIAL_BALANCE

    account = create_account(INITIAL_BALANCE)
    starting_balance = INITIAL_BALANCE

    # 1) Open two blocker positions consuming the full open/daily risk budget.
    blocker_a = place_simulated_order(
        action="SELL",
        price=1.08100,
        quantity=50,
        daily_loss=0.0,
        account=account,
        starting_balance=starting_balance,
        grid_spacing_pips=10,
    )
    blocker_b = place_simulated_order(
        action="SELL",
        price=1.08200,
        quantity=50,
        daily_loss=0.0,
        account=account,
        starting_balance=starting_balance,
        grid_spacing_pips=10,
    )
    assert blocker_a["status"] == "SIMULATED"
    assert blocker_b["status"] == "SIMULATED"
    assert blocker_a["quantity"] == pytest.approx(50.0)
    assert blocker_b["quantity"] == pytest.approx(50.0)

    # 2) Target level rejected while blockers remain open (budget exhausted).
    # Candle range chosen to NOT hit blocker exits before rejection:
    # SELL 1.08100 TP=1.08000/SL=1.08200, SELL 1.08200 TP=1.08100/SL=1.08300.
    # high=1.08150 < 1.08200, low=1.08110 > 1.08100 => neither TP nor SL touched.
    exits_before_rejection = [
        manage_position_exit(
            account=account,
            position_id=pos.position_id,
            **calculate_exit_prices(pos.action, pos.entry_price, 10),
            candle_high=1.08150,
            candle_low=1.08110,
        )
        for pos in list(account.open_positions)
    ]
    assert all(e is None for e in exits_before_rejection)
    open_entry_prices = sorted(p.entry_price for p in account.open_positions)
    assert open_entry_prices == pytest.approx([1.08100, 1.08200])

    target_rejected = place_simulated_order(
        action="BUY",
        price=1.07900,
        quantity=30,
        daily_loss=0.0,
        account=account,
        starting_balance=starting_balance,
        grid_spacing_pips=10,
    )
    # Budget exhausted by open-position risk: safe quantity 0.0, so rejected with
    # no position opened (rejected order must not occupy the grid level).
    assert target_rejected["status"] == "REJECTED"
    assert target_rejected["position_id"] is None
    assert target_rejected["quantity"] == pytest.approx(0.0)
    assert not any(p.entry_price == pytest.approx(1.07900) for p in account.open_positions)

    # 3) Both blockers still open at rejection point, then closed profitably.
    assert sorted(p.entry_price for p in account.open_positions) == pytest.approx([1.08100, 1.08200])

    profitable_exits = []
    for pos in list(account.open_positions):
        exit_prices = calculate_exit_prices(pos.action, pos.entry_price, 10)
        exit_result = manage_position_exit(
            account=account,
            position_id=pos.position_id,
            take_profit=exit_prices["take_profit"],
            stop_loss=exit_prices["stop_loss"],
            candle_high=1.08150,
            candle_low=1.07950,  # reaches both SELL TPs (1.08000, 1.08100)
        )
        if exit_result is not None:
            profitable_exits.append(exit_result)

    assert len(profitable_exits) == 2
    assert all(e["reason"] == "TAKE_PROFIT" for e in profitable_exits)
    assert all(e["pnl"] > 0 for e in profitable_exits)
    assert account.open_positions == []
    assert account.balance > starting_balance  # no daily-loss pressure on revisit

    # 4) Revisit target level: accepted because rejected order did not occupy it.
    target_accepted = place_simulated_order(
        action="BUY",
        price=1.07900,
        quantity=30,
        daily_loss=0.0,
        account=account,
        starting_balance=starting_balance,
        grid_spacing_pips=10,
    )
    assert target_accepted["status"] == "SIMULATED"
    assert target_accepted["position_id"] is not None

    accepted_position = next(
        p for p in account.open_positions if p.position_id == target_accepted["position_id"]
    )
    assert accepted_position.entry_price == pytest.approx(1.07900)


def test_multiple_signals_same_candle_do_not_create_duplicate_open_position_for_level(tmp_path):
    # Multiple grid levels are signaled across the simulation. A level already
    # occupied by an open position must reject a later revisit signal; no level
    # may ever have more than one open position.
    data = pd.DataFrame({
        "time": [
            "2026-10-12T10:00:00Z",
            "2026-10-12T10:05:00Z",
            "2026-10-12T10:10:00Z",
        ],
        "open":  [1.0800, 1.0800, 1.0785],
        "high":  [1.0801, 1.0801, 1.0796],  # 1.07900 BUY TP (1.08000) not hit
        "low":   [1.0799, 1.0784, 1.0784],  # 1.07900 BUY SL (1.07800) not hit
        "close": [1.0800, 1.0785, 1.0795],  # revisit 1.07900 upward while open
        "volume": [100, 120, 110],
    })

    file_path = tmp_path / "multi_signal_same_level.csv"
    data.to_csv(file_path, index=False)

    result = run_simulation(str(file_path))

    level_1079_orders = [
        o for o in result["orders"]
        if o["price"] == pytest.approx(1.0790)
    ]

    # Revisit of occupied level is rejected (no duplicate open position).
    assert [o["action"] for o in level_1079_orders] == ["BUY", "SELL"]
    assert [o["status"] for o in level_1079_orders] == ["SIMULATED", "REJECTED"]
    assert sum(
        1 for p in result["account"].open_positions
        if p.entry_price == pytest.approx(1.0790)
    ) == 1

    # Invariant: never more than one open position per grid level.
    entry_prices = [p.entry_price for p in result["account"].open_positions]
    for price in entry_prices:
        assert sum(p == pytest.approx(price) for p in entry_prices) == 1


def test_existing_risk_management_still_rejects_when_level_free(tmp_path):
    # With level free, daily loss risk limit must still reject the order.
    data = pd.DataFrame({
        "time": [
            "2026-10-12T10:00:00Z",
            "2026-10-12T10:05:00Z",
        ],
        "open":  [1.0805, 1.0805],
        "high":  [1.0806, 1.0806],
        "low":   [1.0804, 1.0794],
        "close": [1.0805, 1.0795],
        "volume": [100, 120],
    })

    file_path = tmp_path / "risk_still_applies.csv"
    data.to_csv(file_path, index=False)

    result = run_simulation(str(file_path), daily_loss=0.10)

    assert len(result["orders"]) > 0
    assert all(order["status"] == "REJECTED" for order in result["orders"])
    assert result["account"].open_positions == []


def test_simulation_auto_sizes_orders_when_quantity_omitted(tmp_path):
    data = pd.DataFrame({
        "time": [
            "2026-10-12T10:00:00Z",
            "2026-10-12T10:05:00Z",
        ],
        "open":  [1.0800, 1.0800],
        "high":  [1.0801, 1.0801],
        "low":   [1.0799, 1.0789],
        "close": [1.0800, 1.0790],
        "volume": [100, 120],
    })

    file_path = tmp_path / "auto_sized.csv"
    data.to_csv(file_path, index=False)

    # quantity genuinely omitted; smaller initial balance => safe size differs
    # from legacy fixed default of 50 (10-pip stop, $8 balance, 0.5% => 40 units).
    result = run_simulation(str(file_path), initial_balance=8.0)

    simulated = [o for o in result["orders"] if o["status"] == "SIMULATED"]
    assert simulated
    assert simulated[0]["quantity"] == pytest.approx(40.0)
    assert result["account"].open_positions[0].quantity == pytest.approx(40.0)
    # Distinguish from old fixed default quantity path.
    assert simulated[0]["quantity"] != pytest.approx(50.0)


def test_simulation_multiple_same_candle_orders_cannot_exceed_daily_risk_budget(tmp_path):
    # One candle crosses 1.07900 and 1.07800 downward => two BUY signals.
    # Remaining daily-risk allowance is $0.07 (daily_loss=0.03 on $10 max $0.10),
    # while total-open-risk allowance is $0.10 (no open positions). Both 50-unit
    # trades (each $0.05 risk) would fit total-open-risk (0.10) but together exceed
    # remaining daily-risk (0.07). Daily-risk enforcement must reject the excess.
    data = pd.DataFrame({
        "time": [
            "2026-10-12T10:00:00Z",
            "2026-10-12T10:05:00Z",
        ],
        "open":  [1.0800, 1.0800],
        "high":  [1.0801, 1.0801],
        "low":   [1.0799, 1.0774],
        "close": [1.0800, 1.0775],
        "volume": [100, 120],
    })

    file_path = tmp_path / "same_candle_budget.csv"
    data.to_csv(file_path, index=False)

    result = run_simulation(str(file_path), daily_loss=0.03)

    simulated = [o for o in result["orders"] if o["status"] == "SIMULATED"]
    rejected = [o for o in result["orders"] if o["status"] == "REJECTED"]

    # Would fit total-open-risk allowance (0.10) but not remaining daily-risk (0.07).
    # First order uses $0.05; second is capped to remaining daily budget ($0.02)
    # rather than rejected, because explicit/auto quantities are capped to safe size.
    assert len(simulated) == 2
    quantities = sorted(o["quantity"] for o in simulated)
    assert quantities == pytest.approx([20.0, 50.0])

    total_risk = sum(
        abs(p.entry_price - p.stop_loss_price) * p.quantity
        for p in result["account"].open_positions
    )
    assert total_risk == pytest.approx(0.07)
    assert total_risk <= 0.07 + 1e-9
    assert total_risk <= 0.10 + 1e-9  # still within total-open-risk limit


def test_simulation_updates_open_position_risk_between_sequential_orders(tmp_path):
    # Existing open risk reduces what later sequential orders in same candle can take.
    # t1: upward cross opens a SELL at 1.08100. t2: downward crosses 1.08000 and
    # 1.07900 in one candle; open-position risk from t1 is present when evaluating
    # these sequential signals (approved orders update account.open_positions).
    data = pd.DataFrame({
        "time": [
            "2026-10-12T10:00:00Z",
            "2026-10-12T10:05:00Z",
            "2026-10-12T10:10:00Z",
        ],
        "open":  [1.0800, 1.0800, 1.0805],
        "high":  [1.0801, 1.0816, 1.0806],  # no SELL 1.08100 TP (1.08000) hit at t2
        "low":   [1.0799, 1.0799, 1.0774],  # no SELL 1.08100 SL (1.08200) hit
        "close": [1.0800, 1.0815, 1.0775],
        "volume": [100, 120, 120],
    })

    file_path = tmp_path / "sequential_open_risk.csv"
    data.to_csv(file_path, index=False)

    result = run_simulation(str(file_path))

    simulated = [o for o in result["orders"] if o["status"] == "SIMULATED"]
    assert len(simulated) >= 2

    # Combined planned risk of all open positions must remain within total-open-risk limit.
    total_open_risk = 0.0
    for position in result["account"].open_positions:
        total_open_risk += abs(position.entry_price - position.stop_loss_price) * position.quantity
    assert total_open_risk <= 0.10 + 1e-9


def test_simulation_closing_position_updates_available_risk_budget(tmp_path):
    # First position closes at take-profit (profit), freeing risk/open budget so
    # the same level can reopen later (and sizing reflects restored allowance).
    data = pd.DataFrame({
        "time": [
            "2026-10-12T10:00:00Z",
            "2026-10-12T10:05:00Z",
            "2026-10-12T10:10:00Z",
            "2026-10-12T10:15:00Z",
        ],
        "open":  [1.0800, 1.0800, 1.0790, 1.0800],
        "high":  [1.0801, 1.0801, 1.0805, 1.0801],
        "low":   [1.0799, 1.0789, 1.0789, 1.0789],
        "close": [1.0800, 1.0790, 1.0800, 1.0790],
        "volume": [100, 120, 110, 130],
    })

    file_path = tmp_path / "reopen_budget.csv"
    data.to_csv(file_path, index=False)

    result = run_simulation(str(file_path))

    level_1079 = [o for o in result["orders"] if o["price"] == pytest.approx(1.0790)]
    assert len(level_1079) == 2
    assert all(o["status"] == "SIMULATED" for o in level_1079)
    # Auto-sized: initial open is 50u ($0.05 risk). After profitable closes and
    # restored allowance, the reopened trade is sized from increased balance with
    # no open risk (profit reduced daily loss; per-trade limit applies).
    assert level_1079[0]["quantity"] == pytest.approx(50.0)
    assert level_1079[1]["quantity"] > level_1079[0]["quantity"]
    assert any(p["entry_price"] == pytest.approx(1.0790) for p in result["account"].closed_positions)


@pytest.mark.parametrize("invalid_quantity", [float("nan"), float("inf"), float("-inf")])
def test_run_simulation_rejects_non_finite_explicit_quantity(tmp_path, invalid_quantity):
    data = pd.DataFrame({
        "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
        "open": [1.0805, 1.0805],
        "high": [1.0806, 1.0806],
        "low": [1.0804, 1.0794],
        "close": [1.0805, 1.0795],
        "volume": [100, 120],
    })
    file_path = tmp_path / "bad_qty.csv"
    data.to_csv(file_path, index=False)

    with pytest.raises(ValueError):
        run_simulation(str(file_path), quantity=invalid_quantity)


@pytest.mark.parametrize("invalid_daily_loss", [float("nan"), float("inf"), float("-inf")])
def test_run_simulation_rejects_non_finite_daily_loss(tmp_path, invalid_daily_loss):
    data = pd.DataFrame({
        "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
        "open": [1.0805, 1.0805],
        "high": [1.0806, 1.0806],
        "low": [1.0804, 1.0794],
        "close": [1.0805, 1.0795],
        "volume": [100, 120],
    })
    file_path = tmp_path / "bad_dl.csv"
    data.to_csv(file_path, index=False)

    with pytest.raises(ValueError):
        run_simulation(str(file_path), daily_loss=invalid_daily_loss)
