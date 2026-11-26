from copy import deepcopy
from decimal import Decimal

import pandas as pd
import pytest

from analytics.performance import summarize_performance
from config.broker_spec import EURUSDm_EXNESS_STANDARD_SPEC
from config.commission import CommissionBasis, CommissionModel
from config.instrument import EURUSD_SPEC
from config.quantity import QuantityMode
from execution.order_manager import simulated_broker_orders, simulated_orders
from portfolio.account_manager import Account, create_account
from risk.monetary import MonetaryContext
from simulation.broker_simulation_service import run_broker_simulation
from simulation.simulation_service import run_simulation


@pytest.fixture(autouse=True)
def clear_orders():
    simulated_orders.clear()
    simulated_broker_orders.clear()


def write_market_file(tmp_path, rows, name="market.csv"):
    data = pd.DataFrame(rows)
    path = tmp_path / name
    data.to_csv(path, index=False)
    return str(path)


def test_performance_empty_result_no_closed_trades():
    account = create_account(1000.0)
    result = {"account": account}
    summary = summarize_performance(result)
    stats = summary["trade_statistics"]
    pnl = summary["profit_and_loss"]
    assert stats["total_closed_trades"] == 0
    assert stats["winning_trades"] == 0
    assert stats["losing_trades"] == 0
    assert stats["breakeven_trades"] == 0
    assert stats["win_rate"] is None
    assert pnl["gross_profit"] == Decimal("0")
    assert pnl["gross_loss"] == Decimal("0")
    assert pnl["gross_realized_pnl"] == Decimal("0")
    assert pnl["net_profit"] == Decimal("0")
    assert pnl["net_loss"] == Decimal("0")
    assert pnl["net_realized_pnl"] == Decimal("0")
    assert pnl["net_pnl_available"] is False
    assert pnl["total_commissions"] is None
    assert pnl["total_commissions_status"] == "absent_or_unverified"
    assert pnl["average_winning_trade"] is None
    assert pnl["average_losing_trade"] is None
    assert pnl["average_pnl_per_closed_trade"] is None
    assert summary["profit_factor"]["gross_profit_factor_status"] == "undefined"
    assert summary["profit_factor"]["net_profit_factor_status"] == "unavailable"
    assert summary["profit_factor"]["profit_factor"] is None
    assert summary["profit_factor"]["profit_factor_basis"] == "gross_realized_pnl_fallback_net_unavailable"
    assert summary["expectancy"]["expectancy_per_trade"] is None
    assert summary["expectancy"]["expectancy_status"] == "unavailable"
    assert summary["drawdown"]["drawdown_status"] == "unavailable"


def test_performance_one_winning_trade():
    account = Account(balance=1010.0, closed_positions=[{"pnl": 10.0}])
    summary = summarize_performance({"account": account})
    stats = summary["trade_statistics"]
    pnl = summary["profit_and_loss"]
    assert stats["total_closed_trades"] == 1
    assert stats["winning_trades"] == 1
    assert stats["losing_trades"] == 0
    assert stats["breakeven_trades"] == 0
    assert stats["win_rate"] == Decimal("1")
    assert pnl["gross_profit"] == Decimal("10.0")
    assert pnl["gross_loss"] == Decimal("0")
    assert pnl["gross_realized_pnl"] == Decimal("10.0")
    assert pnl["net_profit"] == Decimal("10.0")
    assert pnl["net_loss"] == Decimal("0")
    assert pnl["net_realized_pnl"] == Decimal("10.0")
    assert pnl["net_pnl_basis"] == "legacy_gross_no_recorded_commission_unverified_net"
    assert pnl["average_winning_trade"] == Decimal("10.0")
    assert pnl["average_losing_trade"] is None
    assert summary["profit_factor"]["gross_profit_factor_status"] == "unbounded"
    assert summary["profit_factor"]["net_profit_factor_status"] == "unbounded_legacy_unverified_net"
    assert summary["profit_factor"]["profit_factor_basis"] == "net_realized_pnl"
    assert summary["expectancy"]["expectancy_per_trade"] == Decimal("10.0")
    assert summary["expectancy"]["expectancy_status"] == "ok_legacy_unverified_net"


def test_performance_one_losing_trade():
    account = Account(balance=990.0, closed_positions=[{"pnl": -10.0}])
    summary = summarize_performance({"account": account})
    stats = summary["trade_statistics"]
    pnl = summary["profit_and_loss"]
    assert stats["total_closed_trades"] == 1
    assert stats["winning_trades"] == 0
    assert stats["losing_trades"] == 1
    assert stats["win_rate"] == Decimal("0")
    assert pnl["gross_profit"] == Decimal("0")
    assert pnl["gross_loss"] == Decimal("-10.0")
    assert pnl["net_profit"] == Decimal("0")
    assert pnl["net_loss"] == Decimal("-10.0")
    assert pnl["net_realized_pnl"] == Decimal("-10.0")
    assert pnl["average_losing_trade"] == Decimal("-10.0")
    assert summary["profit_factor"]["gross_profit_factor"] == Decimal("0")
    assert summary["profit_factor"]["net_profit_factor_status"] == "ok_legacy_unverified_net"
    assert summary["expectancy"]["expectancy_per_trade"] == Decimal("-10.0")


def test_performance_one_breakeven_trade():
    account = Account(balance=1000.0, closed_positions=[{"pnl": 0.0}])
    summary = summarize_performance({"account": account})
    stats = summary["trade_statistics"]
    pnl = summary["profit_and_loss"]
    assert stats["total_closed_trades"] == 1
    assert stats["breakeven_trades"] == 1
    assert stats["win_rate"] == Decimal("0")
    assert pnl["gross_profit"] == Decimal("0")
    assert pnl["gross_loss"] == Decimal("0")
    assert pnl["net_realized_pnl"] == Decimal("0")
    assert summary["profit_factor"]["gross_profit_factor_status"] == "undefined"
    assert summary["profit_factor"]["net_profit_factor_status"] == "undefined_legacy_unverified_net"
    assert summary["expectancy"]["expectancy_per_trade"] == Decimal("0")


def test_performance_mixed_trades_profit_factor_and_expectancy():
    closed = [
        {"pnl": 20.0},
        {"pnl": -10.0},
        {"pnl": 5.0},
        {"pnl": 0.0},
    ]
    summary = summarize_performance({"account": Account(closed_positions=closed)})
    stats = summary["trade_statistics"]
    pnl = summary["profit_and_loss"]
    assert stats["total_closed_trades"] == 4
    assert stats["winning_trades"] == 2
    assert stats["losing_trades"] == 1
    assert stats["breakeven_trades"] == 1
    assert stats["win_rate"] == Decimal("0.5")
    assert pnl["gross_profit"] == Decimal("25.0")
    assert pnl["gross_loss"] == Decimal("-10.0")
    assert pnl["net_profit"] == Decimal("25.0")
    assert pnl["net_loss"] == Decimal("-10.0")
    assert pnl["net_realized_pnl"] == Decimal("15.0")
    assert pnl["average_winning_trade"] == Decimal("12.5")
    assert pnl["average_losing_trade"] == Decimal("-10.0")
    assert pnl["average_pnl_per_closed_trade"] == Decimal("3.75")
    pf = summary["profit_factor"]
    assert pf["gross_profit_factor_status"] == "ok"
    assert pf["net_profit_factor_status"] == "ok_legacy_unverified_net"
    assert pf["gross_profit_factor"] == Decimal("2.5")
    assert pf["net_profit_factor"] == Decimal("2.5")
    assert pf["profit_factor_basis"] == "net_realized_pnl"
    assert summary["expectancy"]["expectancy_per_trade"] == Decimal("3.75")


def test_performance_commission_accounting_no_double_counting():
    # Broker closed record: pnl_money is gross; net_pnl_money already net of commissions.
    closed = [
        {
            "pnl_money": Decimal("10.00"),
            "entry_commission_money": Decimal("0.35"),
            "exit_commission_money": Decimal("0.35"),
            "total_commission_money": Decimal("0.70"),
            "net_pnl_money": Decimal("9.30"),
        }
    ]
    summary = summarize_performance({"account": Account(closed_positions=closed)})
    pnl = summary["profit_and_loss"]
    assert pnl["gross_profit"] == Decimal("10.00")
    assert pnl["gross_loss"] == Decimal("0")
    assert pnl["gross_realized_pnl"] == Decimal("10.00")
    assert pnl["net_profit"] == Decimal("9.30")
    assert pnl["net_loss"] == Decimal("0")
    assert pnl["net_realized_pnl"] == Decimal("9.30")
    assert pnl["total_commissions"] == Decimal("0.70")
    assert pnl["total_commissions_status"] == "complete"
    assert pnl["net_pnl_fully_verified"] is True
    assert summary["profit_factor"]["gross_profit_factor"] == Decimal("10") / Decimal("0") if False else summary["profit_factor"]["gross_profit_factor_status"] == "unbounded"
    assert summary["profit_factor"]["net_profit_factor_status"] == "unbounded"
    assert summary["profit_factor"]["profit_factor_basis"] == "net_realized_pnl"
    assert summary["costs"]["entry_commissions"] == Decimal("0.35")
    assert summary["costs"]["exit_commissions"] == Decimal("0.35")
    assert summary["costs"]["total_commissions"] == Decimal("0.70")
    assert summary["costs"]["commissions_complete"] is True


def test_performance_drawdown_and_percentage():
    result = {"account": Account(closed_positions=[]), "equity_history": [100, 120, 90, 110, 80, 130]}
    summary = summarize_performance(result)
    dd = summary["drawdown"]
    assert dd["drawdown_status"] == "ok"
    assert dd["initial_equity"] == Decimal("100")
    assert dd["final_equity"] == Decimal("130")
    assert dd["highest_equity"] == Decimal("130")
    assert dd["max_drawdown"] == Decimal("40")  # 120 -> 80
    assert dd["max_drawdown_percent"] == Decimal("33.33333333333333333333333333")


def test_performance_missing_equity_history():
    summary = summarize_performance({"account": Account(closed_positions=[{"pnl": 1.0}])})
    dd = summary["drawdown"]
    assert dd["drawdown_status"] == "unavailable"
    assert dd["max_drawdown"] is None
    assert dd["max_drawdown_percent"] is None
    assert dd["drawdown_reason"]


def test_performance_invalid_numeric_values_raise():
    with pytest.raises(ValueError):
        summarize_performance({"account": Account(closed_positions=[{"pnl": float("nan")}])})
    with pytest.raises(ValueError):
        summarize_performance({"account": Account(closed_positions=[]), "equity_history": [100, float("inf")]})


def test_performance_does_not_mutate_source_data():
    account = Account(
        balance=1000.0,
        closed_positions=[
            {
                "pnl_money": Decimal("1.0"),
                "entry_commission_money": Decimal("0.1"),
                "exit_commission_money": Decimal("0.1"),
                "total_commission_money": Decimal("0.2"),
                "net_pnl_money": Decimal("0.8"),
            }
        ],
    )
    result = {"account": account, "equity_history": [Decimal("1000"), Decimal("1001")]}
    before = deepcopy(result)
    summarize_performance(result)
    assert result["account"].closed_positions == before["account"].closed_positions
    assert result["equity_history"] == before["equity_history"]
    assert result["account"].balance == before["account"].balance


def test_performance_standard_simulation_integration(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z", "2026-10-12T10:10:00Z"],
            "open": [1.0800, 1.0799, 1.0795],
            "high": [1.0801, 1.0799, 1.0805],
            "low": [1.0799, 1.0789, 1.0792],
            "close": [1.0800, 1.0795, 1.0802],
            "volume": [100, 120, 110],
        },
    )
    result = run_simulation(path)
    assert "performance" in result
    perf = result["performance"]
    assert perf["trade_statistics"]["total_closed_trades"] == len(result["account"].closed_positions)
    assert perf["drawdown"]["drawdown_status"] in ("ok", "unavailable")


def test_performance_broker_simulation_integration(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z", "2026-10-12T10:10:00Z"],
            "open": [1.0800, 1.0799, 1.0795],
            "high": [1.0801, 1.0799, 1.0805],
            "low": [1.0799, 1.0789, 1.0792],
            "close": [1.0800, 1.0795, 1.0802],
            "volume": [100, 120, 110],
        },
    )
    result = run_broker_simulation(
        file_path=path,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
        monetary_context=MonetaryContext(mode=QuantityMode.BROKER_LOTS_MT5, broker_spec=EURUSDm_EXNESS_STANDARD_SPEC),
        volume_lots=Decimal("0.01"),
        daily_loss=Decimal("0"),
        initial_balance=1000.0,
        instrument=EURUSD_SPEC,
        commission_model=CommissionModel(rate=Decimal("3.5"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE),
        account_currency="USD",
    )
    assert "performance" in result
    perf = result["performance"]
    assert perf["trade_statistics"]["total_closed_trades"] == len(result["account"].closed_positions)
    if result["account"].closed_positions:
        assert perf["profit_and_loss"]["total_commissions"] is not None


def test_performance_commission_derived_total_when_components_present():
    closed = [{
        "pnl_money": Decimal("-2.00"),
        "entry_commission_money": Decimal("0.30"),
        "exit_commission_money": Decimal("0.20"),
        "net_pnl_money": Decimal("-2.50"),
    }]
    summary = summarize_performance({"account": Account(closed_positions=closed)})
    pnl = summary["profit_and_loss"]
    assert pnl["gross_realized_pnl"] == Decimal("-2.00")
    assert pnl["net_realized_pnl"] == Decimal("-2.50")
    assert pnl["total_commissions"] == Decimal("0.50")
    assert pnl["total_commissions_status"] == "complete"
    assert summary["costs"]["commissions_complete"] is True


def test_performance_incomplete_commission_metadata_is_not_complete():
    closed = [{
        "pnl_money": Decimal("5.00"),
        "entry_commission_money": Decimal("0.30"),
        # exit missing, net missing -> cannot verify net after costs
    }]
    summary = summarize_performance({"account": Account(closed_positions=closed)})
    pnl = summary["profit_and_loss"]
    assert pnl["gross_realized_pnl"] == Decimal("5.00")
    assert pnl["net_pnl_available"] is False
    assert pnl["net_realized_pnl"] == Decimal("0")
    assert pnl["total_commissions"] is None
    assert pnl["total_commissions_status"] == "incomplete"
    assert summary["costs"]["commissions_complete"] is False
    assert summary["profit_factor"]["net_profit_factor_status"] == "unavailable"
    assert summary["expectancy"]["expectancy_status"] == "unavailable"


def test_performance_mixed_accounting_populations_expose_metadata():
    closed = [
        {"pnl": 10.0},  # legacy gross/no recorded commission model
        {
            "pnl_money": Decimal("5.00"),
            "entry_commission_money": Decimal("0.10"),
            "exit_commission_money": Decimal("0.10"),
            "total_commission_money": Decimal("0.20"),
            "net_pnl_money": Decimal("4.80"),
        },
    ]
    summary = summarize_performance({"account": Account(closed_positions=closed)})
    pnl = summary["profit_and_loss"]
    assert pnl["gross_realized_pnl"] == Decimal("15.0")
    assert pnl["net_realized_pnl"] == Decimal("14.80")
    assert pnl["net_pnl_available"] is True
    assert pnl["net_pnl_fully_verified"] is False
    assert pnl["net_pnl_basis"] == "mixed_verified_and_legacy_unverified"
    assert summary["metadata"]["mixed_pnl_conventions"] is True
    assert summary["metadata"]["has_gross_pnl"] is True
    assert summary["metadata"]["has_net_pnl"] is True
    assert summary["profit_factor"]["profit_factor_basis"] == "net_realized_pnl"
    assert summary["expectancy"]["expectancy_status"] == "ok_mixed_net_basis"
