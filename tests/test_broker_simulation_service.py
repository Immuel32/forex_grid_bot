from decimal import Decimal

import pandas as pd
import pytest

from config.broker_spec import EURUSDm_EXNESS_STANDARD_SPEC
from config.instrument import EURUSD_SPEC
from config.quantity import QuantityMode
from execution.order_manager import simulated_broker_orders, simulated_orders
from risk.monetary import MonetaryContext
from simulation.broker_simulation_service import (
    _validate_broker_simulation_result,
    run_broker_simulation,
)
from simulation.errors import (
    BrokerSimulationAnalyticsError,
    BrokerSimulationError,
    BrokerSimulationResultIntegrityError,
)
from config.commission import CommissionBasis, CommissionModel
from portfolio.account_manager import create_account


@pytest.fixture(autouse=True)
def clear_orders():
    simulated_orders.clear()
    simulated_broker_orders.clear()


BROKER_CTX = MonetaryContext(
    mode=QuantityMode.BROKER_LOTS_MT5,
    broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
)


def write_market_file(tmp_path, rows, name="market.csv"):
    data = pd.DataFrame(rows)
    file_path = tmp_path / name
    data.to_csv(file_path, index=False)
    return str(file_path)


def base_kwargs(path, **overrides):
    kwargs = {
        "file_path": str(path),
        "broker_spec": EURUSDm_EXNESS_STANDARD_SPEC,
        "monetary_context": BROKER_CTX,
        "volume_lots": Decimal("0.01"),
        "daily_loss": Decimal("0"),
        "initial_balance": 1000.0,
        "instrument": EURUSD_SPEC,
    }
    kwargs.update(overrides)
    return kwargs


def test_broker_simulation_basic_successful_entry(tmp_path):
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
    result = run_broker_simulation(**base_kwargs(path))
    assert {
        "candles_processed", "grid_levels", "signals", "broker_orders", "exits", "account"
    }.issubset(result.keys())
    assert result["candles_processed"] == 2
    assert len(result["broker_orders"]) == 1
    order = result["broker_orders"][0]
    assert order["status"] == "SIMULATED"
    assert order["quantity_mode"] == "BROKER_LOTS_MT5"
    assert order["volume_lots"] == Decimal("0.01")
    assert "quantity" not in order
    assert len(result["account"].open_positions) == 1
    pos = result["account"].open_positions[0]
    assert pos.quantity_mode is QuantityMode.BROKER_LOTS_MT5
    assert pos.volume_lots == Decimal("0.01")
    assert simulated_orders == []


def test_broker_simulation_buy_and_sell_paths(tmp_path):
    buy_path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.0800, 1.0799],
            "high": [1.0801, 1.0799],
            "low": [1.0799, 1.0789],
            "close": [1.0800, 1.0795],
            "volume": [100, 120],
        },
        name="buy.csv",
    )
    buy = run_broker_simulation(**base_kwargs(buy_path))
    assert buy["broker_orders"][0]["action"] == "BUY"

    simulated_orders.clear()
    simulated_broker_orders.clear()
    sell_path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.0800, 1.0801],
            "high": [1.0801, 1.0811],
            "low": [1.0799, 1.0801],
            "close": [1.0800, 1.0805],
            "volume": [100, 120],
        },
        name="sell.csv",
    )
    sell = run_broker_simulation(**base_kwargs(sell_path))
    assert sell["broker_orders"][0]["action"] == "SELL"


def test_broker_simulation_tp_and_sl_exits(tmp_path):
    tp_path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z", "2026-10-12T10:10:00Z"],
            "open": [1.0800, 1.0799, 1.0795],
            "high": [1.0801, 1.0799, 1.0805],
            "low": [1.0799, 1.0789, 1.0792],
            "close": [1.0800, 1.0795, 1.0802],
            "volume": [100, 120, 110],
        },
        name="tp.csv",
    )
    tp = run_broker_simulation(**base_kwargs(tp_path))
    assert len(tp["exits"]) == 1
    exit_rec = tp["exits"][0]
    assert exit_rec["reason"] == "TAKE_PROFIT"
    assert exit_rec["pnl_money"] == Decimal("1.00")
    assert isinstance(exit_rec["pnl_money"], Decimal)
    assert "pnl" not in exit_rec

    simulated_orders.clear()
    simulated_broker_orders.clear()
    sl_path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z", "2026-10-12T10:10:00Z"],
            "open": [1.0800, 1.0799, 1.0795],
            "high": [1.0801, 1.0799, 1.0796],
            "low": [1.0799, 1.0789, 1.0775],
            "close": [1.0800, 1.0795, 1.0785],
            "volume": [100, 120, 110],
        },
        name="sl.csv",
    )
    sl = run_broker_simulation(**base_kwargs(sl_path))
    assert sl["exits"][0]["reason"] == "STOP_LOSS"
    assert sl["exits"][0]["pnl_money"] == Decimal("-1.00")


def test_broker_simulation_both_touched_sl_wins(tmp_path):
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
    result = run_broker_simulation(**base_kwargs(path))
    assert result["exits"][0]["reason"] == "STOP_LOSS"
    assert result["exits"][0]["exit_price"] == pytest.approx(1.0780)


def test_broker_simulation_exit_before_entry_and_same_candle_reentry_protection(tmp_path):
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
    result = run_broker_simulation(**base_kwargs(path))
    assert len(result["exits"]) == 1
    assert result["exits"][0]["reason"] == "TAKE_PROFIT"
    # No same-candle re-entry at 1.0790.
    assert len(result["broker_orders"]) == 1
    assert result["broker_orders"][0]["status"] == "SIMULATED"


def test_broker_simulation_multiple_open_positions(tmp_path):
    # Build scenario: BUY 1.0790 opens, later SELL 1.0810 opens; BUY TP exits
    # while SELL remains open.
    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T10:00:00Z",
                "2026-10-12T10:05:00Z",  # BUY 1.0790
                "2026-10-12T10:10:00Z",  # TP for BUY 1.0790
                "2026-10-12T10:15:00Z",  # SELL 1.0810 candidate
                "2026-10-12T10:20:00Z",  # SELL 1.0810 remains open
            ],
            "open": [1.0800, 1.0799, 1.0795, 1.0803, 1.0805],
            "high": [1.0801, 1.0799, 1.0805, 1.0811, 1.0810],
            "low": [1.0799, 1.0789, 1.0792, 1.0803, 1.0802],
            "close": [1.0800, 1.0795, 1.0802, 1.0805, 1.0808],
            "volume": [100, 120, 110, 110, 110],
        },
    )
    result = run_broker_simulation(**base_kwargs(path, initial_balance=10000.0))
    open_ids = {p.position_id for p in result["account"].open_positions}
    closed_ids = {p["position_id"] for p in result["account"].closed_positions}
    assert len([o for o in result["broker_orders"] if o["status"] == "SIMULATED"]) >= 2
    assert len(closed_ids) >= 1
    assert len(open_ids) >= 1
    assert closed_ids.isdisjoint(open_ids)


def test_broker_simulation_explicit_and_auto_sizing_and_rejections(tmp_path):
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
    explicit = run_broker_simulation(**base_kwargs(path, volume_lots=Decimal("0.02"), initial_balance=10000.0))
    assert explicit["broker_orders"][0]["volume_lots"] == Decimal("0.02")

    simulated_orders.clear()
    simulated_broker_orders.clear()
    auto = run_broker_simulation(**base_kwargs(path, volume_lots=None, initial_balance=10000.0))
    auto_order = auto["broker_orders"][0]
    assert auto_order["status"] == "SIMULATED"
    assert isinstance(auto_order["volume_lots"], Decimal)
    assert auto_order["volume_lots"] > 0

    simulated_orders.clear()
    simulated_broker_orders.clear()
    rejected = run_broker_simulation(**base_kwargs(path, volume_lots=None, initial_balance=10.0))
    rej = rejected["broker_orders"][0]
    assert rej["status"] == "REJECTED"
    assert rej["rejection_reason"] == "no_executable_volume"

    simulated_orders.clear()
    simulated_broker_orders.clear()
    with pytest.raises(ValueError):
        run_broker_simulation(**base_kwargs(path, volume_lots=Decimal("0.015")))


def test_broker_simulation_daily_drawdown_blocks_new_entry_when_limit_exhausted(tmp_path, monkeypatch):
    import execution.order_manager as om
    import simulation.broker_simulation_service as bss

    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T10:00:00Z",
                "2026-10-12T10:05:00Z",  # BUY 1.0790
                "2026-10-12T10:10:00Z",  # TP hit
                "2026-10-12T10:15:00Z",  # next candidate blocked
            ],
            "open": [1.0800, 1.0799, 1.0798, 1.0795],
            "high": [1.0801, 1.0799, 1.0801, 1.0796],
            "low": [1.0799, 1.0789, 1.0795, 1.0789],
            "close": [1.0800, 1.0795, 1.0800, 1.0793],
            "volume": [100, 120, 110, 110],
        },
    )
    seq = [Decimal("10"), Decimal("0")]
    real = bss._resolve_broker_entry_daily_risk_budget

    def fake(**kwargs):
        return seq.pop(0) if seq else real(**kwargs)

    monkeypatch.setattr(bss, "_resolve_broker_entry_daily_risk_budget", fake)
    result = run_broker_simulation(**base_kwargs(path, initial_balance=1000.0, volume_lots=Decimal("0.02")))
    statuses = [(o["status"], o.get("rejection_reason")) for o in result["broker_orders"]]
    assert ("SIMULATED", None) in statuses
    assert ("REJECTED", "daily_loss_exceeded") in statuses or ("REJECTED", "no_executable_volume") in statuses
    # Existing exit still processed
    assert result["exits"] == [] or any(e["reason"] in {"TAKE_PROFIT","STOP_LOSS"} for e in result["exits"])


def test_broker_simulation_remaining_stop_exposure_reduces_new_trade_budget(tmp_path, monkeypatch):
    import simulation.broker_simulation_service as bss

    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T10:00:00Z",
                "2026-10-12T10:05:00Z",  # first BUY
                "2026-10-12T10:10:00Z",  # TP hit
                "2026-10-12T10:15:00Z",  # second candidate blocked by RSE-reduced budget
            ],
            "open": [1.0800, 1.0799, 1.0798, 1.0795],
            "high": [1.0801, 1.0799, 1.0801, 1.0796],
            "low": [1.0799, 1.0789, 1.0795, 1.0789],
            "close": [1.0800, 1.0795, 1.0800, 1.0793],
            "volume": [100, 120, 110, 110],
        },
    )
    seq = [Decimal("50"), Decimal("1.0")]
    real = bss._resolve_broker_entry_daily_risk_budget

    def fake(**kwargs):
        return seq.pop(0) if seq else real(**kwargs)

    monkeypatch.setattr(bss, "_resolve_broker_entry_daily_risk_budget", fake)
    result = run_broker_simulation(**base_kwargs(path, initial_balance=10000.0, volume_lots=Decimal("0.40")))
    statuses = [(o["status"], o.get("rejection_reason")) for o in result["broker_orders"]]
    assert ("SIMULATED", None) in statuses
    assert ("REJECTED", "daily_loss_exceeded") in statuses or ("REJECTED", "no_executable_volume") in statuses


def test_broker_simulation_occupied_grid_level_rejected(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T10:00:00Z",
                "2026-10-12T10:05:00Z",  # BUY 1.0790
                "2026-10-12T10:10:00Z",  # 1.0790 untouched/fresh, still open
                "2026-10-12T10:15:00Z",  # fresh downward touch of 1.0790 while open
            ],
            "open": [1.0800, 1.0799, 1.0794, 1.0792],
            "high": [1.0801, 1.0799, 1.0794, 1.0793],
            "low": [1.0799, 1.0789, 1.0792, 1.0789],
            "close": [1.0800, 1.0795, 1.0793, 1.0791],
            "volume": [100, 120, 110, 110],
        },
    )
    result = run_broker_simulation(**base_kwargs(path))
    level_orders = [o for o in result["broker_orders"] if pytest.approx(o["price"]) == 1.0790]
    assert any(o["status"] == "SIMULATED" for o in level_orders)
    assert any(o["status"] == "REJECTED" for o in level_orders)


def test_broker_simulation_does_not_use_legacy_paths(tmp_path, monkeypatch):
    import backtesting.backtest_engine as be
    import execution.order_manager as om
    import portfolio.account_manager as am

    def boom(*args, **kwargs):
        raise AssertionError("legacy path called")

    monkeypatch.setattr(om, "place_simulated_order", boom)
    monkeypatch.setattr(be, "manage_position_exit", boom)
    monkeypatch.setattr(am, "close_position", boom)
    monkeypatch.setattr(am, "calculate_position_pnl", boom)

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
    result = run_broker_simulation(**base_kwargs(path))
    assert result["broker_orders"]
    assert simulated_orders == []

def test_broker_simulation_rejects_invalid_inputs(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.0800, 1.0799], "high": [1.0801, 1.0799], "low": [1.0799, 1.0789], "close": [1.0800, 1.0795], "volume": [100, 120],
        },
    )
    with pytest.raises(ValueError):
        run_broker_simulation(path, broker_spec=None)
    with pytest.raises(ValueError):
        run_broker_simulation(**base_kwargs(path, initial_balance=0))
    with pytest.raises(ValueError):
        run_broker_simulation(**base_kwargs(path, initial_balance=True))
    with pytest.raises(ValueError):
        run_broker_simulation(**base_kwargs(path, volume_lots=0.02))
    with pytest.raises(ValueError):
        run_broker_simulation(**base_kwargs(path, volume_lots=Decimal("0.015")))
    with pytest.raises(ValueError):
        run_broker_simulation(**base_kwargs(path, grid_settings="bad"))


@pytest.mark.parametrize(
    "bad_daily_loss",
    [True, False, float("inf"), float("-inf"), float("nan"), "0.1", Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity"), -1, Decimal("-0.01")],
)
def test_broker_simulation_rejects_invalid_daily_loss(tmp_path, bad_daily_loss):
    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.0800, 1.0799], "high": [1.0801, 1.0799], "low": [1.0799, 1.0789], "close": [1.0800, 1.0795], "volume": [100, 120],
        },
    )
    with pytest.raises(ValueError):
        run_broker_simulation(**base_kwargs(path, daily_loss=bad_daily_loss))


def test_broker_simulation_accepts_valid_decimal_daily_loss_controls(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.0800, 1.0799], "high": [1.0801, 1.0799], "low": [1.0799, 1.0789], "close": [1.0800, 1.0795], "volume": [100, 120],
        },
    )
    zero = run_broker_simulation(**base_kwargs(path, daily_loss=Decimal("0")))
    assert zero["broker_orders"][0]["status"] == "SIMULATED"

    simulated_orders.clear()
    simulated_broker_orders.clear()
    positive = run_broker_simulation(**base_kwargs(path, daily_loss=Decimal("0.10")))
    assert positive["broker_orders"][0]["status"] == "SIMULATED"


def test_broker_simulation_raises_when_open_position_missing_stop_loss(tmp_path, monkeypatch):
    import execution.order_manager as om
    import simulation.broker_simulation_service as bss

    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z", "2026-10-12T10:10:00Z"],
            "open": [1.0800, 1.0799, 1.0795],
            "high": [1.0801, 1.0799, 1.0796],
            "low": [1.0799, 1.0789, 1.0792],
            "close": [1.0800, 1.0795, 1.0793],
            "volume": [100, 120, 110],
        },
    )
    real_place = om.place_simulated_broker_order

    def place_and_corrupt_sl(**kwargs):
        order = real_place(**kwargs)
        account = kwargs["account"]
        if account.open_positions:
            account.open_positions[-1].stop_loss_price = None
        return order

    monkeypatch.setattr(bss, "place_simulated_broker_order", place_and_corrupt_sl)
    with pytest.raises(BrokerSimulationError) as excinfo:
        run_broker_simulation(**base_kwargs(path))
    err = excinfo.value
    assert err.stage == "position_exit"
    assert err.candles_processed == 1
    assert err.orders_recorded == 1
    assert err.exits_recorded == 0
    assert isinstance(err.original_error, ValueError)
    assert "no stop-loss" in str(err.original_error)
    assert err.__cause__ is err.original_error


def test_broker_simulation_remaining_daily_budget_exact_boundary_and_over_budget(tmp_path, monkeypatch):
    import execution.order_manager as om
    import simulation.broker_simulation_service as bss

    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T10:00:00Z",
                "2026-10-12T10:05:00Z",  # BUY 1.0790
                "2026-10-12T10:10:00Z",  # TP at 1.0800
                "2026-10-12T10:15:00Z",  # BUY 1.0790 again
            ],
            "open": [1.0800, 1.0799, 1.0798, 1.0795],
            "high": [1.0801, 1.0799, 1.0801, 1.0796],
            "low": [1.0799, 1.0789, 1.0795, 1.0789],
            "close": [1.0800, 1.0795, 1.0800, 1.0793],
            "volume": [100, 120, 110, 110],
        },
    )
    seq = [Decimal("2.0"), Decimal("1.9999")]
    real_budget = bss._resolve_broker_entry_daily_risk_budget

    def fake_budget(**kwargs):
        if seq:
            return seq.pop(0)
        return real_budget(**kwargs)

    monkeypatch.setattr(bss, "_resolve_broker_entry_daily_risk_budget", fake_budget)
    captured = []
    real_order = om.place_simulated_broker_order

    def spy(**kwargs):
        captured.append(kwargs.get("remaining_daily_risk_budget"))
        return real_order(**kwargs)

    monkeypatch.setattr(bss, "place_simulated_broker_order", spy)
    result = run_broker_simulation(**base_kwargs(path, initial_balance=1000.0, volume_lots=Decimal("0.02")))

    assert captured[:2] == [Decimal("2.0"), Decimal("1.9999")]
    statuses = [(o["status"], o.get("rejection_reason")) for o in result["broker_orders"]]
    assert ("SIMULATED", None) in statuses
    assert ("REJECTED", "daily_loss_exceeded") in statuses


@pytest.mark.parametrize(
    "basis,expected_entry,expected_exit,expected_total,expected_net,expected_balance",
    [
        (
            CommissionBasis.PER_LOT_PER_SIDE,
            Decimal("0.035"),
            Decimal("0.035"),
            Decimal("0.07"),
            Decimal("0.93"),
            1000.93,
        ),
        (
            CommissionBasis.PER_LOT_ROUND_TRIP,
            Decimal("0.0175"),
            Decimal("0.0175"),
            Decimal("0.035"),
            Decimal("0.965"),
            1000.965,
        ),
    ],
)
def test_broker_simulation_commission_bearing_exit_real_api_preserves_compatibility(
    tmp_path, basis, expected_entry, expected_exit, expected_total, expected_net, expected_balance
):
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
    model = CommissionModel(rate=Decimal("3.5"), currency="USD", basis=basis)

    result = run_broker_simulation(
        **base_kwargs(
            path,
            initial_balance=1000.0,
            commission_model=model,
            account_currency="USD",
        )
    )

    assert {
        "candles_processed", "grid_levels", "signals", "broker_orders", "exits", "account"
    }.issubset(result.keys())
    assert len(result["exits"]) == 1
    exit_rec = result["exits"][0]
    assert set(exit_rec.keys()) == {"position_id", "exit_price", "reason", "pnl_money", "time"}
    assert exit_rec["pnl_money"] == Decimal("1.00")
    assert isinstance(exit_rec["pnl_money"], Decimal)

    # Daily-loss behavior intentionally remains gross in this stage.
    # (No daily_loss assertion change; this confirms exit pnl_money remains gross.)

    assert len(result["account"].closed_positions) == 1
    rec = result["account"].closed_positions[0]
    assert rec["pnl_money"] == Decimal("1.00")
    assert rec["entry_commission_money"] == expected_entry
    assert rec["exit_commission_money"] == expected_exit
    assert rec["total_commission_money"] == expected_total
    assert rec["net_pnl_money"] == expected_net
    assert rec["commission_currency"] == "USD"
    assert rec["commission_basis"] == basis
    assert rec["commission_rate"] == Decimal("3.5")

    # Entry deducted at open, exit deducted once at close; pnl_money remains gross.
    assert result["account"].balance == pytest.approx(expected_balance)
    assert simulated_orders == []


def test_broker_simulation_new_daily_gate_uses_liquidation_budget_not_legacy_daily_loss(tmp_path, monkeypatch):
    import execution.order_manager as om
    import simulation.broker_simulation_service as bss

    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T10:00:00Z",
                "2026-10-12T10:05:00Z",  # BUY 1.0790
                "2026-10-12T10:10:00Z",  # TP hit on 1.0790 (+1.0)
                "2026-10-12T10:15:00Z",  # SELL 1.0800 candidate
            ],
            "open":  [1.0800, 1.0795, 1.0798, 1.0805],
            "high":  [1.0801, 1.0796, 1.0801, 1.0806],
            "low":   [1.0799, 1.0789, 1.0795, 1.0801],
            "close": [1.0800, 1.0793, 1.0800, 1.0804],
            "volume": [100] * 4,
        },
    )

    captured = []
    real_place = om.place_simulated_broker_order

    def spy(**kwargs):
        captured.append({
            "price": kwargs["price"],
            "daily_loss": kwargs.get("daily_loss"),
            "remaining_daily_risk_budget": kwargs.get("remaining_daily_risk_budget"),
        })
        return real_place(**kwargs)

    monkeypatch.setattr(bss, "place_simulated_broker_order", spy)
    # Legacy daily_loss arg is accepted for API compatibility but must not drive the new gate.
    result = run_broker_simulation(**base_kwargs(path, daily_loss=Decimal("999"), initial_balance=1000.0))

    assert result["exits"]
    assert captured
    for call in captured:
        assert call["daily_loss"] == Decimal("0")
        assert isinstance(call["remaining_daily_risk_budget"], Decimal)
        # Budget is computed from liquidation equity/RSE, not old daily_loss input.
        assert call["remaining_daily_risk_budget"] >= Decimal("0")


def test_broker_simulation_propagates_exit_processing_exception(tmp_path, monkeypatch):
    import simulation.broker_simulation_service as bss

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

    def boom(*args, **kwargs):
        raise RuntimeError("exit boom")

    monkeypatch.setattr(bss, "manage_broker_position_exit", boom)
    with pytest.raises(BrokerSimulationError) as excinfo:
        run_broker_simulation(**base_kwargs(path))
    err = excinfo.value
    assert err.stage == "position_exit"
    assert err.candles_processed == 1
    assert err.orders_recorded == 1
    assert err.exits_recorded == 0
    assert isinstance(err.original_error, RuntimeError)
    assert str(err.original_error) == "exit boom"
    assert err.__cause__ is err.original_error

    # manage_broker_position_exit is responsible for its own rollback/atomicity
    # and was replaced here with an injected failure before calling through.
    # The simulation should not fabricate results; prior account mutations are
    # governed by the lower-level exit contract (not whole-simulation atomicity).
    # Run-local order sink means failed simulation orders are not appended to the
    # module-global broker order collection.
    assert simulated_broker_orders == []


def test_broker_simulation_propagates_order_placement_exception(tmp_path, monkeypatch):
    import simulation.broker_simulation_service as bss

    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.0800, 1.0799], "high": [1.0801, 1.0799], "low": [1.0799, 1.0789], "close": [1.0800, 1.0795], "volume": [100, 120],
        },
    )

    def boom(*args, **kwargs):
        raise RuntimeError("order boom")

    monkeypatch.setattr(bss, "place_simulated_broker_order", boom)
    with pytest.raises(BrokerSimulationError) as excinfo:
        run_broker_simulation(**base_kwargs(path))
    err = excinfo.value
    assert err.stage == "order_placement"
    assert err.candles_processed == 0
    assert err.orders_recorded == 0
    assert err.exits_recorded == 0
    assert isinstance(err.original_error, RuntimeError)
    assert str(err.original_error) == "order boom"
    assert err.__cause__ is err.original_error

    # No broker order record was appended by the injected failure; simulation
    # propagates and does not claim partial success.
    assert simulated_broker_orders == []


def test_broker_simulation_preserves_earlier_successful_exit_on_later_failure(tmp_path, monkeypatch):
    import simulation.broker_simulation_service as bss

    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T10:00:00Z",
                "2026-10-12T10:05:00Z",  # BUY 1.0790
                "2026-10-12T10:10:00Z",  # TP exit on 1.0790
                "2026-10-12T10:15:00Z",  # setup for next candidate
                "2026-10-12T10:20:00Z",  # fresh BUY 1.0780; injected order failure here
            ],
            "open":  [1.0800, 1.0799, 1.0795, 1.0785, 1.0783],
            "high":  [1.0801, 1.0799, 1.0805, 1.0786, 1.0784],
            "low":   [1.0799, 1.0789, 1.0792, 1.0782, 1.0779],
            "close": [1.0800, 1.0795, 1.0802, 1.0784, 1.0782],
            "volume": [100, 120, 110, 110, 110],
        },
    )

    real_place = bss.place_simulated_broker_order
    calls = {"n": 0}

    def place_then_boom(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return real_place(**kwargs)
        raise RuntimeError("later order boom")

    monkeypatch.setattr(bss, "place_simulated_broker_order", place_then_boom)

    with pytest.raises(BrokerSimulationError) as excinfo:
        run_broker_simulation(**base_kwargs(path))
    err = excinfo.value
    assert err.stage == "order_placement"
    assert err.candles_processed == 3
    assert err.orders_recorded == 1
    assert err.exits_recorded == 1
    assert isinstance(err.original_error, RuntimeError)
    assert str(err.original_error) == "later order boom"
    assert err.__cause__ is err.original_error

    # Documented behavior: whole simulation is not atomic. Earlier successful
    # broker exit committed through broker close path remains committed. The
    # later injected order failure occurs before appending a second order record.
    # Run-local order sink means failed simulation result/orders are not returned,
    # and no simulation-run broker orders are appended to the module-global collection.
    assert calls["n"] == 2
    assert simulated_broker_orders == []
    assert simulated_orders == []


def test_broker_simulation_run_local_broker_order_slice(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.0800, 1.0799], "high": [1.0801, 1.0799], "low": [1.0799, 1.0789], "close": [1.0800, 1.0795], "volume": [100, 120],
        },
    )
    first = run_broker_simulation(**base_kwargs(path))
    second = run_broker_simulation(**base_kwargs(path))
    assert len(first["broker_orders"]) == 1
    assert len(second["broker_orders"]) == 1
    assert second["broker_orders"][0]["order_id"] != first["broker_orders"][0]["order_id"]
    # Run-local capture: simulation results are isolated and do not append to the
    # module-global broker order collection.
    assert simulated_broker_orders == []


def test_broker_simulation_sequential_runs_isolated_without_global_clear(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.0800, 1.0799], "high": [1.0801, 1.0799], "low": [1.0799, 1.0789], "close": [1.0800, 1.0795], "volume": [100, 120],
        },
    )
    simulated_broker_orders.clear()
    first = run_broker_simulation(**base_kwargs(path))
    second = run_broker_simulation(**base_kwargs(path))
    assert len(first["broker_orders"]) == 1
    assert len(second["broker_orders"]) == 1
    assert first["broker_orders"][0] is not second["broker_orders"][0]
    assert first["broker_orders"][0]["order_id"] != second["broker_orders"][0]["order_id"]
    assert all(o not in second["broker_orders"] for o in first["broker_orders"])
    assert simulated_broker_orders == []


def test_broker_simulation_ignores_preexisting_global_broker_orders(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.0800, 1.0799], "high": [1.0801, 1.0799], "low": [1.0799, 1.0789], "close": [1.0800, 1.0795], "volume": [100, 120],
        },
    )
    sentinel = {
        "order_id": 999999,
        "quantity_mode": "BROKER_LOTS_MT5",
        "volume_lots": Decimal("0.01"),
        "action": "BUY",
        "price": 1.2345,
        "stop_loss": 1.2335,
        "status": "SIMULATED",
        "position_id": 999999,
        "timestamp": "2000-01-01T00:00:00+00:00",
    }
    simulated_broker_orders.clear()
    simulated_broker_orders.append(sentinel)
    result = run_broker_simulation(**base_kwargs(path))
    assert len(result["broker_orders"]) == 1
    assert sentinel not in result["broker_orders"]
    assert result["broker_orders"][0]["order_id"] != sentinel["order_id"]
    assert simulated_broker_orders == [sentinel]


def test_broker_simulation_failed_run_does_not_contaminate_next_success(tmp_path, monkeypatch):
    import simulation.broker_simulation_service as bss

    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T10:00:00Z",
                "2026-10-12T10:05:00Z",  # BUY 1.0790
                "2026-10-12T10:10:00Z",  # TP exit on 1.0790
                "2026-10-12T10:15:00Z",  # setup for next candidate
                "2026-10-12T10:20:00Z",  # fresh BUY 1.0780; injected order failure here
            ],
            "open":  [1.0800, 1.0799, 1.0795, 1.0785, 1.0783],
            "high":  [1.0801, 1.0799, 1.0805, 1.0786, 1.0784],
            "low":   [1.0799, 1.0789, 1.0792, 1.0782, 1.0779],
            "close": [1.0800, 1.0795, 1.0802, 1.0784, 1.0782],
            "volume": [100, 120, 110, 110, 110],
        },
    )

    real_place = bss.place_simulated_broker_order
    calls = {"n": 0}

    def place_then_boom(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return real_place(**kwargs)
        raise RuntimeError("later order boom")

    monkeypatch.setattr(bss, "place_simulated_broker_order", place_then_boom)
    simulated_broker_orders.clear()
    with pytest.raises(BrokerSimulationError) as excinfo:
        run_broker_simulation(**base_kwargs(path))
    assert excinfo.value.stage == "order_placement"
    assert simulated_broker_orders == []

    monkeypatch.setattr(bss, "place_simulated_broker_order", real_place)
    success = run_broker_simulation(**base_kwargs(path))
    assert len(success["broker_orders"]) >= 1
    assert all(isinstance(o, dict) for o in success["broker_orders"])
    # Failed run did not contaminate next successful result; simulation uses
    # run-local capture and does not append run orders to global collection.
    assert simulated_broker_orders == []


def test_broker_simulation_rejected_orders_not_counted_as_successful(tmp_path, monkeypatch):
    import simulation.broker_simulation_service as bss

    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z", "2026-10-12T10:10:00Z", "2026-10-12T10:15:00Z"],
            "open": [1.0800, 1.0799, 1.0799, 1.0799],
            "high": [1.0801, 1.0799, 1.0799, 1.0799],
            "low": [1.0799, 1.0789, 1.0789, 1.0789],
            "close": [1.0800, 1.0795, 1.0795, 1.0795],
            "volume": [100, 120, 110, 110],
        },
    )
    real_place = bss.place_simulated_broker_order
    place_calls = {"n": 0}

    def reject_then_boom(**kwargs):
        place_calls["n"] += 1
        if place_calls["n"] == 1:
            order = real_place(**kwargs)
            order["status"] = "REJECTED"
            order["rejection_reason"] = "injected_test_rejection"
            order["position_id"] = None
            # Keep account consistent for injected rejection: no position should remain open.
            kwargs["account"].open_positions.clear()
            return order
        raise RuntimeError("boom after rejection")

    monkeypatch.setattr(bss, "place_simulated_broker_order", reject_then_boom)
    monkeypatch.setattr(bss, "is_level_touched", lambda *a, **k: False)
    monkeypatch.setattr(bss, "get_ohlc_touch_candidate", lambda *a, **k: {
        "action": "BUY", "price": 1.0790, "level": 1.0790, "touch_mode": "range"
    })
    with pytest.raises(BrokerSimulationError) as excinfo:
        run_broker_simulation(**base_kwargs(path))
    err = excinfo.value
    assert err.stage == "order_placement"
    assert err.orders_recorded == 0  # rejected orders are not successful
    assert err.exits_recorded == 0
    assert err.candles_processed == 1  # first candle completed after rejected placement
    assert isinstance(err.original_error, RuntimeError)
    assert str(err.original_error) == "boom after rejection"
    assert err.__cause__ is err.original_error
    assert place_calls["n"] == 2


def test_broker_simulation_analytics_failure_raises_analytics_error(tmp_path, monkeypatch):
    import simulation.broker_simulation_service as bss

    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.0800, 1.0799], "high": [1.0801, 1.0799], "low": [1.0799, 1.0789], "close": [1.0800, 1.0795], "volume": [100, 120],
        },
    )

    def boom_perf(_result):
        raise RuntimeError("analytics boom")

    monkeypatch.setattr("analytics.performance.summarize_performance", boom_perf)
    with pytest.raises(BrokerSimulationAnalyticsError) as excinfo:
        run_broker_simulation(**base_kwargs(path))
    err = excinfo.value
    assert err.stage == "analytics"
    assert err.candles_processed == 2
    assert err.orders_recorded == 1
    assert err.exits_recorded == 0
    assert isinstance(err.original_error, RuntimeError)
    assert str(err.original_error) == "analytics boom"
    assert err.__cause__ is err.original_error
    assert isinstance(err.completed_result, dict)
    assert err.completed_result["candles_processed"] == 2
    assert len(err.completed_result["broker_orders"]) == 1
    assert "performance" not in err.completed_result
    assert simulated_broker_orders == []


def test_broker_simulation_spread_aware_buy_tp_uses_bid_reference_not_float_entry(tmp_path, monkeypatch):
    import simulation.broker_simulation_service as bss
    from backtesting.backtest_engine import calculate_exit_prices

    reference_bid = Decimal("1.07900")
    spread = Decimal("0.00020")
    canonical_ask = reference_bid + spread

    captured = {}
    real_calc = bss.calculate_exit_prices

    def spy_calc_exit(action, entry_price, grid_spacing_pips, instrument=EURUSD_SPEC):
        captured.setdefault("calls", []).append((action, entry_price, grid_spacing_pips))
        return real_calc(action, entry_price, grid_spacing_pips, instrument)

    monkeypatch.setattr(bss, "calculate_exit_prices", spy_calc_exit)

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
    result = run_broker_simulation(**base_kwargs(path, spread=spread))
    assert len(result["broker_orders"]) >= 1
    buy_order = next(o for o in result["broker_orders"] if o["action"] == "BUY")
    assert buy_order["status"] == "SIMULATED"
    # TP derived from BID reference, not ASK execution fill.
    expected_tp = calculate_exit_prices("BUY", reference_bid, 10, EURUSD_SPEC)["take_profit"]
    wrong_tp = calculate_exit_prices("BUY", float(canonical_ask), 10, EURUSD_SPEC)["take_profit"]
    assert expected_tp == 1.08
    assert wrong_tp == 1.0802
    assert any(c[0] == "BUY" and c[1] == reference_bid for c in captured["calls"])
    assert all(not (c[0] == "BUY" and c[1] == float(canonical_ask)) for c in captured["calls"])
    assert result["exits"][0]["reason"] == "TAKE_PROFIT"
    assert Decimal(str(result["exits"][0]["exit_price"])) == Decimal("1.08")


def test_broker_simulation_spread_aware_sell_tp_uses_bid_reference_not_float_entry(tmp_path, monkeypatch):
    import simulation.broker_simulation_service as bss
    from backtesting.backtest_engine import calculate_exit_prices

    reference_bid = Decimal("1.08100")
    spread = Decimal("0.00020")

    captured = {}
    real_calc = bss.calculate_exit_prices

    def spy_calc_exit(action, entry_price, grid_spacing_pips, instrument=EURUSD_SPEC):
        captured.setdefault("calls", []).append((action, entry_price, grid_spacing_pips))
        return real_calc(action, entry_price, grid_spacing_pips, instrument)

    monkeypatch.setattr(bss, "calculate_exit_prices", spy_calc_exit)

    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z", "2026-10-12T10:10:00Z"],
            "open": [1.0800, 1.0801, 1.0805],
            "high": [1.0801, 1.0811, 1.0808],
            "low": [1.0799, 1.0801, 1.0795],
            "close": [1.0800, 1.0805, 1.0798],
            "volume": [100, 120, 110],
        },
    )
    result = run_broker_simulation(**base_kwargs(path, spread=spread))
    assert len(result["broker_orders"]) >= 1
    sell_order = next(o for o in result["broker_orders"] if o["action"] == "SELL")
    assert sell_order["status"] == "SIMULATED"
    expected_tp = calculate_exit_prices("SELL", reference_bid, 10, EURUSD_SPEC)["take_profit"]
    assert expected_tp == 1.08
    assert any(c[0] == "SELL" and c[1] == reference_bid for c in captured["calls"])
    assert result["exits"][0]["reason"] == "TAKE_PROFIT"
    assert Decimal(str(result["exits"][0]["exit_price"])) == Decimal("1.08")


def test_broker_simulation_legacy_no_spread_tp_uses_entry_price(tmp_path, monkeypatch):
    import simulation.broker_simulation_service as bss

    captured = {}
    real_calc = bss.calculate_exit_prices

    def spy_calc_exit(action, entry_price, grid_spacing_pips, instrument=EURUSD_SPEC):
        captured.setdefault("calls", []).append((action, entry_price))
        return real_calc(action, entry_price, grid_spacing_pips, instrument)

    monkeypatch.setattr(bss, "calculate_exit_prices", spy_calc_exit)
    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.0800, 1.0799], "high": [1.0801, 1.0799], "low": [1.0799, 1.0789], "close": [1.0800, 1.0795], "volume": [100, 120],
        },
    )
    result = run_broker_simulation(**base_kwargs(path, spread=None))
    assert result["broker_orders"][0]["status"] == "SIMULATED"
    pos = result["account"].open_positions[0]
    assert pos.reference_entry_bid is None
    assert any(call[1] == pos.entry_price for call in captured["calls"])


# ---- Stage 3.4.3c.3: simulation commission propagation & regression guardrails ----


def _single_buy_tp_path(tmp_path, name="commission.csv"):
    return write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z", "2026-10-12T10:10:00Z"],
            "open": [1.0800, 1.0799, 1.0795],
            "high": [1.0801, 1.0799, 1.0805],
            "low": [1.0799, 1.0789, 1.0792],
            "close": [1.0800, 1.0795, 1.0802],
            "volume": [100, 120, 110],
        },
        name=name,
    )


def _single_sell_tp_path(tmp_path, name="commission_sell.csv"):
    return write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z", "2026-10-12T10:10:00Z"],
            "open": [1.0800, 1.0801, 1.0805],
            "high": [1.0801, 1.0811, 1.0808],
            "low": [1.0799, 1.0801, 1.0795],
            "close": [1.0800, 1.0805, 1.0798],
            "volume": [100, 120, 110],
        },
        name=name,
    )


def test_broker_simulation_no_commission_model_unchanged_real_api(tmp_path):
    path = _single_buy_tp_path(tmp_path, "no_comm.csv")
    base = run_broker_simulation(**base_kwargs(path, initial_balance=1000.0))
    simulated_orders.clear()
    simulated_broker_orders.clear()
    with_args = run_broker_simulation(
        **base_kwargs(path, initial_balance=1000.0, commission_model=None, account_currency=None)
    )
    assert set(with_args.keys()) == set(base.keys())
    assert with_args["broker_orders"][0]["status"] == base["broker_orders"][0]["status"]
    assert with_args["broker_orders"][0]["volume_lots"] == base["broker_orders"][0]["volume_lots"]
    assert with_args["exits"][0]["pnl_money"] == base["exits"][0]["pnl_money"] == Decimal("1.00")
    assert with_args["account"].balance == base["account"].balance == pytest.approx(1001.0)


@pytest.mark.parametrize("basis", [CommissionBasis.PER_LOT_PER_SIDE, CommissionBasis.PER_LOT_ROUND_TRIP])
def test_broker_simulation_zero_rate_commission_preserves_behavior_real_api(tmp_path, basis):
    path = _single_buy_tp_path(tmp_path, f"zero_{basis.value}.csv")
    base = run_broker_simulation(**base_kwargs(path, initial_balance=1000.0))
    simulated_orders.clear()
    simulated_broker_orders.clear()
    model = CommissionModel(rate=Decimal("0"), currency="USD", basis=basis)
    result = run_broker_simulation(
        **base_kwargs(path, initial_balance=1000.0, commission_model=model, account_currency=None)
    )
    assert result["broker_orders"][0]["volume_lots"] == base["broker_orders"][0]["volume_lots"]
    assert result["exits"][0]["pnl_money"] == Decimal("1.00")
    assert result["account"].balance == pytest.approx(1001.0)
    rec = result["account"].closed_positions[0]
    assert rec["pnl_money"] == Decimal("1.00")
    assert rec["entry_commission_money"] == Decimal("0")
    assert rec["exit_commission_money"] == Decimal("0")
    assert rec["total_commission_money"] == Decimal("0")
    assert rec["net_pnl_money"] == Decimal("1.00")


def test_broker_simulation_auto_sizing_reduced_by_commission_real_api(tmp_path):
    path = _single_buy_tp_path(tmp_path, "auto_comm.csv")
    base = run_broker_simulation(**base_kwargs(path, initial_balance=10000.0, volume_lots=None))
    simulated_orders.clear()
    simulated_broker_orders.clear()
    model = CommissionModel(rate=Decimal("3.5"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    result = run_broker_simulation(
        **base_kwargs(
            path,
            initial_balance=10000.0,
            volume_lots=None,
            commission_model=model,
            account_currency="USD",
        )
    )
    assert base["broker_orders"][0]["status"] == "SIMULATED"
    assert result["broker_orders"][0]["status"] == "SIMULATED"
    assert result["broker_orders"][0]["volume_lots"] < base["broker_orders"][0]["volume_lots"]


def test_broker_simulation_explicit_volume_accepted_when_total_risk_fits(tmp_path):
    path = _single_buy_tp_path(tmp_path, "explicit_ok.csv")
    model = CommissionModel(rate=Decimal("2"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    result = run_broker_simulation(
        **base_kwargs(path, initial_balance=10000.0, volume_lots=Decimal("0.10"), commission_model=model, account_currency="USD")
    )
    assert result["broker_orders"][0]["status"] == "SIMULATED"
    rec = result["account"].closed_positions[0]
    assert rec["entry_commission_money"] == Decimal("0.20")
    assert rec["exit_commission_money"] == Decimal("0.20")
    assert rec["net_pnl_money"] == Decimal("9.60")


def test_broker_simulation_explicit_volume_rejected_by_individual_budget_with_commission(tmp_path):
    path = _single_buy_tp_path(tmp_path, "explicit_individual.csv")
    model = CommissionModel(rate=Decimal("4"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    result = run_broker_simulation(
        **base_kwargs(path, initial_balance=800.0, volume_lots=Decimal("0.04"), commission_model=model, account_currency="USD")
    )
    order = result["broker_orders"][0]
    assert order["status"] == "REJECTED"
    assert order["rejection_reason"] == "per_trade_risk_exceeded"
    assert result["account"].balance == pytest.approx(800.0)
    assert result["account"].open_positions == []
    assert result["account"].closed_positions == []
    assert result["exits"] == []


def test_broker_simulation_explicit_volume_rejected_by_total_open_risk_budget_with_commission(tmp_path):
    # First 0.95-lot position opens (no commission) consuming 95 of 100 open-risk budget.
    # Second 0.05-lot candidate: price risk 5.0 fits, but +0.4 commission makes 5.4 > remaining 5.0.
    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T10:00:00Z",
                "2026-10-12T10:05:00Z",  # first open
                "2026-10-12T10:10:00Z",  # second candidate, first still open
            ],
            "open": [1.0900, 1.0899, 1.0799],
            "high": [1.0901, 1.0899, 1.0799],
            "low": [1.0899, 1.0889, 1.0789],
            "close": [1.0900, 1.0895, 1.0795],
            "volume": [100, 120, 110],
        },
        name="total_open.csv",
    )
    account = create_account(10000.0, account_currency="USD")
    from portfolio.account_manager import open_broker_position
    open_broker_position(
        account=account,
        action="BUY",
        entry_price=Decimal("1.09000"),
        volume_lots=Decimal("0.95"),
        stop_loss_price=1.08900,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
    )
    # Use production order path directly through simulation-like call by simulating with pre-open not possible;
    # instead test via run_broker_simulation with auto sizing constrained by existing open risk: easier to use direct order.
    # Real API check: run simulation on path that opens first then second should be constrained; simpler direct path below.
    simulated_orders.clear()
    simulated_broker_orders.clear()
    model = CommissionModel(rate=Decimal("4"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    from execution.order_manager import place_simulated_broker_order
    order = place_simulated_broker_order(
        action="BUY",
        price=1.08000,
        account=account,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
        volume_lots=Decimal("0.05"),
        daily_loss=0.0,
        starting_balance=10000.0,
        instrument=EURUSD_SPEC,
        grid_spacing_pips=10,
        commission_model=model,
        account_currency="USD",
    )
    assert order["status"] == "REJECTED"
    assert order["rejection_reason"] == "total_open_risk_exceeded"
    assert len(account.open_positions) == 1
    assert account.balance == pytest.approx(10000.0)


def test_broker_simulation_explicit_volume_rejected_by_daily_risk_budget_with_commission(tmp_path, monkeypatch):
    import simulation.broker_simulation_service as bss

    path = _single_buy_tp_path(tmp_path, "daily_comm.csv")
    model = CommissionModel(rate=Decimal("4"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    # Force a tiny remaining budget so explicit commission-aware total risk is rejected.
    monkeypatch.setattr(bss, "_resolve_broker_entry_daily_risk_budget", lambda **kwargs: Decimal("3.0"))
    result = run_broker_simulation(
        **base_kwargs(
            path,
            initial_balance=10000.0,
            volume_lots=Decimal("0.03"),
            daily_loss=Decimal("0.0"),
            commission_model=model,
            account_currency="USD",
        )
    )
    order = result["broker_orders"][0]
    assert order["status"] == "REJECTED"
    assert order["rejection_reason"] == "daily_loss_exceeded"
    assert result["account"].balance == pytest.approx(10000.0)
    assert result["account"].open_positions == []
    assert result["exits"] == []


@pytest.mark.parametrize("account_currency", [None, "", "US", "USDT", "USD1", "U$D"])
def test_broker_simulation_nonzero_commission_missing_or_invalid_currency_rejected_before_mutation(tmp_path, account_currency):
    path = _single_buy_tp_path(tmp_path, f"bad_cur_{str(account_currency)}.csv")
    model = CommissionModel(rate=Decimal("1"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    with pytest.raises(ValueError):
        run_broker_simulation(
            **base_kwargs(path, initial_balance=1000.0, commission_model=model, account_currency=account_currency)
        )
    assert simulated_broker_orders == []


def test_broker_simulation_nonzero_commission_mismatched_currency_rejected_before_mutation(tmp_path):
    path = _single_buy_tp_path(tmp_path, "mismatch.csv")
    model = CommissionModel(rate=Decimal("1"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    with pytest.raises(ValueError, match="commission currency must match account currency"):
        run_broker_simulation(
            **base_kwargs(path, initial_balance=1000.0, commission_model=model, account_currency="EUR")
        )
    assert simulated_broker_orders == []


def test_broker_simulation_invalid_commission_model_rejected_before_mutation(tmp_path):
    path = _single_buy_tp_path(tmp_path, "bad_model.csv")
    with pytest.raises(ValueError, match="commission_model must be a CommissionModel"):
        run_broker_simulation(
            **base_kwargs(path, initial_balance=1000.0, commission_model=object(), account_currency="USD")
        )
    assert simulated_broker_orders == []


def test_broker_simulation_zero_rate_missing_currency_allowed_real_api(tmp_path):
    path = _single_buy_tp_path(tmp_path, "zero_missing.csv")
    model = CommissionModel(rate=Decimal("0"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    result = run_broker_simulation(
        **base_kwargs(path, initial_balance=1000.0, commission_model=model, account_currency=None)
    )
    assert result["broker_orders"][0]["status"] == "SIMULATED"
    assert result["account"].balance == pytest.approx(1001.0)


# ---- Stage 3.4.3d.3: daily liquidation-equity snapshot state ----


def test_daily_snapshot_initialized_from_first_candle_open_before_loop(tmp_path, monkeypatch):
    import simulation.broker_simulation_service as bss

    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.2345, 1.2345],
            "high": [1.2346, 1.2346],
            "low": [1.2344, 1.2344],
            "close": [1.2345, 1.2345],
            "volume": [100, 100],
        },
    )
    calls = []
    real = bss._calculate_daily_snapshot_liquidation_equity

    def spy(account, boundary_bid_open, monetary_context):
        calls.append((boundary_bid_open, len(account.open_positions), account.balance))
        return real(account, boundary_bid_open, monetary_context)

    monkeypatch.setattr(bss, "_calculate_daily_snapshot_liquidation_equity", spy)
    result = run_broker_simulation(**base_kwargs(path, initial_balance=1000.0))

    assert result["candles_processed"] == 2
    assert calls[0] == (Decimal("1.2345"), 0, pytest.approx(1000.0))


def test_daily_snapshot_same_utc_day_no_rollover(tmp_path, monkeypatch):
    import simulation.broker_simulation_service as bss

    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z", "2026-10-12T23:55:00Z"],
            "open": [1.0800, 1.0800, 1.0800],
            "high": [1.0801, 1.0801, 1.0801],
            "low": [1.0799, 1.0799, 1.0799],
            "close": [1.0800, 1.0800, 1.0800],
            "volume": [100, 100, 100],
        },
    )
    calls = []
    real = bss._calculate_daily_snapshot_liquidation_equity

    def spy(account, boundary_bid_open, monetary_context):
        calls.append(boundary_bid_open)
        return real(account, boundary_bid_open, monetary_context)

    monkeypatch.setattr(bss, "_calculate_daily_snapshot_liquidation_equity", spy)
    run_broker_simulation(**base_kwargs(path))
    assert calls == [Decimal("1.0800")]


def test_daily_snapshot_new_utc_day_uses_first_new_day_open(tmp_path, monkeypatch):
    import simulation.broker_simulation_service as bss

    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T23:55:00Z",
                "2026-10-12T23:59:00Z",
                "2026-10-13T00:00:00Z",  # new UTC day; boundary mark = open 1.2000
            ],
            "open": [1.1000, 1.1000, 1.2000],
            "high": [1.1001, 1.1001, 1.2001],
            "low": [1.0999, 1.0999, 1.1999],
            "close": [1.1000, 1.1000, 1.2000],
            "volume": [100, 100, 100],
        },
    )
    calls = []
    real = bss._calculate_daily_snapshot_liquidation_equity

    def spy(account, boundary_bid_open, monetary_context):
        calls.append(boundary_bid_open)
        return real(account, boundary_bid_open, monetary_context)

    monkeypatch.setattr(bss, "_calculate_daily_snapshot_liquidation_equity", spy)
    run_broker_simulation(**base_kwargs(path))
    assert calls == [Decimal("1.1000"), Decimal("1.2000")]


def test_daily_snapshot_overnight_gap_reflected_in_new_day_start(tmp_path, monkeypatch):
    import simulation.broker_simulation_service as bss

    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T10:00:00Z",
                "2026-10-12T10:05:00Z",  # BUY 1.0790
                "2026-10-12T23:55:00Z",  # hold open overnight
                "2026-10-13T00:00:00Z",  # gap up open; snapshot before processing
                "2026-10-13T00:05:00Z",  # TP can be hit after snapshot/processing
            ],
            "open": [1.0800, 1.0799, 1.0795, 1.0850, 1.0850],
            "high": [1.0801, 1.0799, 1.0796, 1.0851, 1.0851],
            "low": [1.0799, 1.0789, 1.0792, 1.0805, 1.0805],
            "close": [1.0800, 1.0795, 1.0793, 1.0850, 1.0850],
            "volume": [100, 120, 110, 110, 110],
        },
    )
    snapshots = []
    real = bss._calculate_daily_snapshot_liquidation_equity

    def spy(account, boundary_bid_open, monetary_context):
        eq = real(account, boundary_bid_open, monetary_context)
        snapshots.append((boundary_bid_open, eq, len(account.open_positions)))
        return eq

    monkeypatch.setattr(bss, "_calculate_daily_snapshot_liquidation_equity", spy)
    result = run_broker_simulation(**base_kwargs(path, initial_balance=1000.0))

    # First call is initial snapshot; an additional same-day snapshot may occur
    # before first entry budget calc when account has no open positions (d.4.2).
    assert snapshots[0] == (Decimal("1.0800"), Decimal("1000.0"), 0)
    rollover = [s for s in snapshots if s[0] == Decimal("1.0850")]
    assert len(rollover) == 1
    assert rollover[0][2] == 1  # position carried across midnight
    # At new-day open 1.0850, BUY entered at 1.0790: unrealized gross = (1.0850-1.0790)*0.01*100000=6
    # balance unchanged before new-day processing, no commission => liquidation = 1000 + 6 = 1006
    assert rollover[0][1] == Decimal("1006.00000")
    # Exit happens during normal processing of 2026-10-13 candle after snapshot.
    assert len(result["exits"]) == 1
    assert result["exits"][0]["reason"] == "TAKE_PROFIT"


def test_daily_snapshot_multiple_day_gap_creates_single_observed_rollover(tmp_path, monkeypatch):
    import simulation.broker_simulation_service as bss

    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T10:00:00Z",
                "2026-10-12T10:05:00Z",
                "2026-10-15T00:00:00Z",  # gap over missing days
            ],
            "open": [1.0800, 1.0800, 1.0900],
            "high": [1.0801, 1.0801, 1.0901],
            "low": [1.0799, 1.0799, 1.0899],
            "close": [1.0800, 1.0800, 1.0900],
            "volume": [100, 100, 100],
        },
    )
    calls = []
    real = bss._calculate_daily_snapshot_liquidation_equity

    def spy(account, boundary_bid_open, monetary_context):
        calls.append(boundary_bid_open)
        return real(account, boundary_bid_open, monetary_context)

    monkeypatch.setattr(bss, "_calculate_daily_snapshot_liquidation_equity", spy)
    run_broker_simulation(**base_kwargs(path))
    assert calls == [Decimal("1.0800"), Decimal("1.0900")]


def test_daily_snapshot_result_schema_unchanged(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-13T00:00:00Z"],
            "open": [1.0800, 1.0800],
            "high": [1.0801, 1.0801],
            "low": [1.0799, 1.0799],
            "close": [1.0800, 1.0800],
            "volume": [100, 100],
        },
    )
    result = run_broker_simulation(**base_kwargs(path))
    assert {
        "candles_processed", "grid_levels", "signals", "broker_orders", "exits", "account"
    }.issubset(result.keys())


def test_daily_snapshot_invalid_boundary_open_rejected(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-13T00:00:00Z"],
            "open": [1.0800, 0.0],
            "high": [1.0801, 1.0801],
            "low": [1.0799, 0.0001],
            "close": [1.0800, 1.0800],
            "volume": [100, 100],
        },
    )
    with pytest.raises(ValueError):
        run_broker_simulation(**base_kwargs(path))


def test_broker_simulation_zero_rate_mismatched_explicit_currency_rejected_real_api(tmp_path):
    # Order-manager metadata-consistency rule: mismatch never creates monetary cost,
    # but explicit account/commission currency metadata must be consistent.
    path = _single_buy_tp_path(tmp_path, "zero_mismatch.csv")
    model = CommissionModel(rate=Decimal("0"), currency="USD", basis=CommissionBasis.PER_LOT_ROUND_TRIP)
    with pytest.raises(ValueError, match="commission currency must match account currency"):
        run_broker_simulation(
            **base_kwargs(path, initial_balance=1000.0, commission_model=model, account_currency="EUR")
        )
    assert simulated_broker_orders == []


def test_broker_simulation_spread_aware_commission_buy_real_api(tmp_path):
    path = _single_buy_tp_path(tmp_path, "spread_buy_comm.csv")
    spread = Decimal("0.00020")
    model = CommissionModel(rate=Decimal("3.5"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    result = run_broker_simulation(
        **base_kwargs(
            path,
            initial_balance=1000.0,
            spread=spread,
            commission_model=model,
            account_currency="USD",
        )
    )
    assert result["broker_orders"][0]["status"] == "SIMULATED"
    exit_rec = result["exits"][0]
    # Gross P&L unchanged by commission. BUY spread-aware: entry ask = 1.0792, exit bid TP = 1.0800 => 0.0008*0.01*100000=0.8
    assert exit_rec["pnl_money"] == Decimal("0.80")
    rec = result["account"].closed_positions[0]
    assert rec["pnl_money"] == Decimal("0.80")
    assert rec["entry_commission_money"] == Decimal("0.035")
    assert rec["exit_commission_money"] == Decimal("0.035")
    assert rec["net_pnl_money"] == Decimal("0.73")
    expected_balance = 1000.0 - 0.035 + 0.80 - 0.035
    assert result["account"].balance == pytest.approx(expected_balance)


def test_broker_simulation_spread_aware_commission_sell_real_api(tmp_path):
    path = _single_sell_tp_path(tmp_path, "spread_sell_comm.csv")
    spread = Decimal("0.00020")
    model = CommissionModel(rate=Decimal("3.5"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    result = run_broker_simulation(
        **base_kwargs(
            path,
            initial_balance=1000.0,
            spread=spread,
            commission_model=model,
            account_currency="USD",
        )
    )
    assert result["broker_orders"][0]["status"] == "SIMULATED"
    exit_rec = result["exits"][0]
    # SELL: entry bid 1.0810, TP bid 1.0800 but effective exit ask 1.0802 => gross (1.0810-1.0802)*0.01*100000=0.8
    assert exit_rec["pnl_money"] == Decimal("0.80")
    rec = result["account"].closed_positions[0]
    assert rec["pnl_money"] == Decimal("0.80")
    assert rec["entry_commission_money"] == Decimal("0.035")
    assert rec["exit_commission_money"] == Decimal("0.035")
    assert rec["net_pnl_money"] == Decimal("0.73")
    expected_balance = 1000.0 - 0.035 + 0.80 - 0.035
    assert result["account"].balance == pytest.approx(expected_balance)


# ---- Stage 3.4.3d.4.2: daily liquidation-equity drawdown + remaining stop exposure integration ----


def test_d442_negative_budget_blocks_new_entries_without_crash(tmp_path, monkeypatch):
    import execution.order_manager as om
    import simulation.broker_simulation_service as bss

    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T10:00:00Z",
                "2026-10-12T10:05:00Z",  # candidate
                "2026-10-12T10:10:00Z",  # TP/SL path continues normally
            ],
            "open": [1.0800, 1.0799, 1.0798],
            "high": [1.0801, 1.0799, 1.0801],
            "low": [1.0799, 1.0789, 1.0795],
            "close": [1.0800, 1.0795, 1.0800],
            "volume": [100, 120, 110],
        },
    )
    monkeypatch.setattr(bss, "_resolve_broker_entry_daily_risk_budget", lambda **kwargs: Decimal("-0.01"))
    calls = []
    real = om.place_simulated_broker_order

    def spy(**kwargs):
        calls.append(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(bss, "place_simulated_broker_order", spy)
    result = run_broker_simulation(**base_kwargs(path, initial_balance=1000.0))

    assert calls == []  # negative budget must not be passed to order manager
    assert isinstance(result["signals"], list)
    assert result["account"].open_positions == []
    assert result["exits"] == []


def test_d442_existing_positions_continue_to_exit_when_entries_blocked(tmp_path, monkeypatch):
    import simulation.broker_simulation_service as bss

    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T10:00:00Z",
                "2026-10-12T10:05:00Z",  # BUY opens
                "2026-10-12T10:10:00Z",  # TP hit; new entries blocked
                "2026-10-12T10:15:00Z",  # another candidate but budget blocked
            ],
            "open": [1.0800, 1.0799, 1.0798, 1.0795],
            "high": [1.0801, 1.0799, 1.0801, 1.0796],
            "low": [1.0799, 1.0789, 1.0795, 1.0789],
            "close": [1.0800, 1.0795, 1.0800, 1.0793],
            "volume": [100, 120, 110, 110],
        },
    )
    seq = [Decimal("10"), Decimal("-1"), Decimal("-1")]
    real = bss._resolve_broker_entry_daily_risk_budget

    def fake(**kwargs):
        return seq.pop(0) if seq else Decimal("-1")

    monkeypatch.setattr(bss, "_resolve_broker_entry_daily_risk_budget", fake)
    result = run_broker_simulation(**base_kwargs(path, initial_balance=1000.0, volume_lots=Decimal("0.01")))

    assert any(o["status"] == "SIMULATED" for o in result["broker_orders"])
    assert len(result["exits"]) >= 1
    assert result["exits"][0]["reason"] == "TAKE_PROFIT"
    # blocked entries did not create additional simulated fills
    simulated = [o for o in result["broker_orders"] if o["status"] == "SIMULATED"]
    assert len(simulated) == 1


def test_d442_rollover_resets_snapshot_and_overnight_positions_included(tmp_path, monkeypatch):
    import simulation.broker_simulation_service as bss

    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T10:00:00Z",
                "2026-10-12T10:05:00Z",  # BUY 1.0790
                "2026-10-13T00:00:00Z",  # new UTC day, position still open
            ],
            "open": [1.0800, 1.0799, 1.0850],
            "high": [1.0801, 1.0799, 1.0851],
            "low": [1.0799, 1.0789, 1.0805],
            "close": [1.0800, 1.0795, 1.0850],
            "volume": [100, 120, 110],
        },
    )
    seen = []
    real = bss._calculate_daily_snapshot_liquidation_equity

    def spy(account, boundary_bid_open, monetary_context):
        eq = real(account, boundary_bid_open, monetary_context)
        seen.append((boundary_bid_open, eq, len(account.open_positions)))
        return eq

    monkeypatch.setattr(bss, "_calculate_daily_snapshot_liquidation_equity", spy)
    run_broker_simulation(**base_kwargs(path, initial_balance=1000.0))

    assert any(s[0] == Decimal("1.0850") and s[2] == 1 for s in seen)


def test_d442_budget_uses_current_candle_bid_open_not_close(tmp_path, monkeypatch):
    import simulation.broker_simulation_service as bss

    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z", "2026-10-12T10:10:00Z"],
            "open": [1.0800, 1.0799, 1.0795],   # open used
            "high": [1.0801, 1.0799, 1.0805],
            "low": [1.0799, 1.0789, 1.0792],
            "close": [1.0800, 1.0795, 1.0804],  # close different
            "volume": [100, 120, 110],
        },
    )
    marks = []
    real = bss._resolve_broker_entry_daily_risk_budget

    def spy(**kwargs):
        marks.append(kwargs["boundary_bid_open"])
        return real(**kwargs)

    monkeypatch.setattr(bss, "_resolve_broker_entry_daily_risk_budget", spy)
    result = run_broker_simulation(**base_kwargs(path))

    assert result["signals"]
    assert marks == [Decimal("1.0799")]
    assert Decimal("1.0795") not in marks  # close not used



def test_d442_spread_aware_buy_sell_budget_paths(tmp_path, monkeypatch):
    import execution.order_manager as om
    import simulation.broker_simulation_service as bss

    buy_path = _single_buy_tp_path(tmp_path, "d442_buy.csv")
    sell_path = _single_sell_tp_path(tmp_path, "d442_sell.csv")
    spread = Decimal("0.00020")

    for path, action in [(buy_path, "BUY"), (sell_path, "SELL")]:
        simulated_orders.clear()
        simulated_broker_orders.clear()
        seen = []
        real = om.place_simulated_broker_order

        def spy(**kwargs):
            seen.append(kwargs.get("remaining_daily_risk_budget"))
            return real(**kwargs)

        monkeypatch.setattr(bss, "place_simulated_broker_order", spy)
        result = run_broker_simulation(**base_kwargs(path, spread=spread))
        assert result["broker_orders"]
        assert any(isinstance(v, Decimal) for v in seen)
        monkeypatch.setattr(bss, "place_simulated_broker_order", real)


def test_d442_invalid_snapshot_or_metadata_fails_closed_for_entries(tmp_path, monkeypatch):
    import simulation.broker_simulation_service as bss

    path = _single_buy_tp_path(tmp_path, "d442_invalid.csv")
    monkeypatch.setattr(bss, "_resolve_broker_entry_daily_risk_budget", lambda **kwargs: None)
    result = run_broker_simulation(**base_kwargs(path))

    assert result["signals"]  # signal was found
    assert result["broker_orders"] == []  # but no order submitted
    assert result["account"].open_positions == []


def test_d442_no_commission_regression_preserves_schema_and_exit_shape(tmp_path):
    path = _single_buy_tp_path(tmp_path, "d442_nocomm.csv")
    result = run_broker_simulation(**base_kwargs(path, initial_balance=1000.0))
    assert {"candles_processed", "grid_levels", "signals", "broker_orders", "exits", "account"}.issubset(result.keys())
    assert len(result["exits"]) == 1
    assert set(result["exits"][0].keys()) == {"position_id", "exit_price", "reason", "pnl_money", "time"}
    assert result["exits"][0]["pnl_money"] == Decimal("1.00")


def test_d442_combined_auto_sizing_spread_commission_and_budget(tmp_path, monkeypatch):
    import execution.order_manager as om
    import simulation.broker_simulation_service as bss

    path = _single_buy_tp_path(tmp_path, "d442_combo.csv")
    model = CommissionModel(rate=Decimal("3.5"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    spread = Decimal("0.00020")
    captured = []
    real = om.place_simulated_broker_order

    def spy(**kwargs):
        captured.append(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(bss, "place_simulated_broker_order", spy)
    result = run_broker_simulation(
        **base_kwargs(
            path,
            initial_balance=10000.0,
            volume_lots=None,
            spread=spread,
            commission_model=model,
            account_currency="USD",
        )
    )
    assert captured
    call = captured[0]
    assert isinstance(call.get("remaining_daily_risk_budget"), Decimal)
    assert call["remaining_daily_risk_budget"] >= Decimal("0")
    assert call["commission_model"] == model
    assert call["account_currency"] == "USD"
    assert call["spread_model"] is not None
    assert result["broker_orders"][0]["status"] in {"SIMULATED", "REJECTED"}

# ---- Stage 3.4.3d.4.3: exception narrowing, semantics docs, realistic integration ----


def test_d443_expected_invalid_snapshot_fails_closed_returns_none():
    import simulation.broker_simulation_service as bss

    result = bss._resolve_broker_entry_daily_risk_budget(
        account=create_account(1000.0),
        boundary_bid_open=Decimal("1.0800"),
        monetary_context=BROKER_CTX,
        daily_snapshot=object(),
    )
    assert result is None


def test_d443_expected_invalid_boundary_bid_open_fails_closed_returns_none():
    import simulation.broker_simulation_service as bss
    from simulation.broker_simulation_service import _DailyLiquidationSnapshotState
    from datetime import date

    snapshot = _DailyLiquidationSnapshotState(day_key=date(2026, 10, 12), day_start_equity=Decimal("1000"))
    result = bss._resolve_broker_entry_daily_risk_budget(
        account=create_account(1000.0),
        boundary_bid_open=Decimal("0"),
        monetary_context=BROKER_CTX,
        daily_snapshot=snapshot,
    )
    assert result is None


def test_d443_unexpected_programming_error_propagates(tmp_path, monkeypatch):
    import simulation.broker_simulation_service as bss

    path = _single_buy_tp_path(tmp_path, "d443_progerr.csv")

    def boom(**kwargs):
        raise RuntimeError("unexpected programming bug")

    monkeypatch.setattr(bss, "_resolve_broker_entry_daily_risk_budget", boom)
    with pytest.raises(BrokerSimulationError) as excinfo:
        run_broker_simulation(**base_kwargs(path))
    err = excinfo.value
    assert err.stage == "daily_risk"
    assert isinstance(err.original_error, RuntimeError)
    assert str(err.original_error) == "unexpected programming bug"
    assert err.__cause__ is err.original_error


def test_d443_natural_daily_drawdown_exhausts_entry_budget(tmp_path):
    # DS=1000, 0.5% limit=5. First BUY 0.05 lot opens at 1.0790, SL 1.0780 (5 risk).
    # Next candle open 1.0785: LE = 1000 + (1.0785-1.0790)*0.05*100000 = 997.5, DD=2.5
    # RSE at mark 1.0785 to stop 1.0780 = (1.0785-1.0780)*0.05*100000 = 2.5
    # remaining = 5 - 2.5 - 2.5 = 0 => new candidate blocked; existing position remains manageable.
    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T10:00:00Z",
                "2026-10-12T10:05:00Z",  # BUY 1.0790 opens
                "2026-10-12T10:10:00Z",  # adverse open, candidate 1.0780 should be blocked
                "2026-10-12T10:15:00Z",  # TP recovery/exit still possible later if reached
            ],
            "open": [1.0800, 1.0799, 1.0785, 1.0795],
            "high": [1.0801, 1.0799, 1.0786, 1.0801],
            "low": [1.0799, 1.0789, 1.0779, 1.0792],
            "close": [1.0800, 1.0795, 1.0782, 1.0800],
            "volume": [100, 120, 110, 110],
        },
    )
    result = run_broker_simulation(**base_kwargs(path, initial_balance=1000.0, volume_lots=Decimal("0.05")))

    simulated = [o for o in result["broker_orders"] if o["status"] == "SIMULATED"]
    assert len(simulated) == 1
    assert simulated[0]["price"] == pytest.approx(1.0790)
    # Second candidate should not be SIMULATED (blocked by daily risk/size).
    later = [o for o in result["broker_orders"] if o["price"] == pytest.approx(1.0780)]
    assert not any(o["status"] == "SIMULATED" for o in later)
    # Existing position remains managed (SL exits on this adverse path); no crash.
    assert any(e["reason"] in {"STOP_LOSS", "TAKE_PROFIT"} for e in result["exits"])


def test_d443_remaining_stop_exposure_naturally_reduces_budget(tmp_path):
    # DS=10000, limit=50. First BUY 0.40 lot (risk 40). At next candle open 1.0795, RSE ~ 38.
    # Remaining ~12, so a 0.20 lot candidate (price risk 20) should not be SIMULATED.
    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T10:00:00Z",
                "2026-10-12T10:05:00Z",  # BUY 1.0790, 0.40 lot
                "2026-10-12T10:10:00Z",  # candidate 1.0780 with adverse exposure
                "2026-10-12T10:15:00Z",  # exit path
            ],
            "open": [1.0800, 1.0799, 1.0795, 1.0800],
            "high": [1.0801, 1.0799, 1.0796, 1.0801],
            "low": [1.0799, 1.0789, 1.0779, 1.0792],
            "close": [1.0800, 1.0795, 1.0794, 1.0800],
            "volume": [100, 120, 110, 110],
        },
    )
    result = run_broker_simulation(**base_kwargs(path, initial_balance=10000.0, volume_lots=Decimal("0.40")))
    simulated = [o for o in result["broker_orders"] if o["status"] == "SIMULATED"]
    assert len(simulated) == 1
    assert simulated[0]["price"] == pytest.approx(1.0790)
    second = [o for o in result["broker_orders"] if o["price"] == pytest.approx(1.0780)]
    assert not any(o["status"] == "SIMULATED" for o in second)


def test_d443_estimated_exit_commission_affects_liquidation_equity_and_budget(tmp_path):
    # Commission reserve should reduce liquidation equity, tightening budget.
    # 1000 balance, limit 5. Buy 0.05 lot with $3/lot/side commission => entry+exit reserve impact.
    # Entry commission deducted from balance on open; estimated exit commission reserved in liquidation equity.
    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T10:00:00Z",
                "2026-10-12T10:05:00Z",  # BUY 1.0790
                "2026-10-12T10:10:00Z",  # candidate 1.0780
                "2026-10-12T10:15:00Z",  # TP exit for first position
            ],
            "open": [1.0800, 1.0799, 1.0799, 1.0799],
            "high": [1.0801, 1.0799, 1.0800, 1.0801],
            "low": [1.0799, 1.0789, 1.0779, 1.0792],
            "close": [1.0800, 1.0795, 1.0795, 1.0800],
            "volume": [100, 120, 110, 110],
        },
    )
    model = CommissionModel(rate=Decimal("3.0"), currency="USD", basis=CommissionBasis.PER_LOT_PER_SIDE)
    no_comm = run_broker_simulation(**base_kwargs(path, initial_balance=1000.0, volume_lots=Decimal("0.05")))
    simulated_orders.clear(); simulated_broker_orders.clear()
    with_comm = run_broker_simulation(
        **base_kwargs(
            path,
            initial_balance=1000.0,
            volume_lots=Decimal("0.05"),
            commission_model=model,
            account_currency="USD",
        )
    )
    # Commission case should not allow more entries than no-commission case.
    sim_no = [o for o in no_comm["broker_orders"] if o["status"] == "SIMULATED"]
    sim_comm = [o for o in with_comm["broker_orders"] if o["status"] == "SIMULATED"]
    assert len(sim_comm) <= len(sim_no)
    # Commission-bearing case has tighter effective budget due to entry+exit reserves/costs.
    if len(sim_no) > 1:
        assert len(sim_comm) == 1


def test_d443_natural_negative_budget_blocks_entries_but_exits_continue(tmp_path):
    # Large adverse open exposure makes DL-DD-RSE negative at next candle open.
    # DS=1000, limit=5. BUY 0.05 lot, SL 1.0780. Next open 1.0775 (below stop, adverse mark)
    # LE = 1000 + (1.0775-1.0790)*0.05*100000 = 992.5, DD=7.5, RSE=0 (beyond stop clamp)
    # remaining = 5 - 7.5 - 0 = -2.5 => negative, block new entries.
    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T10:00:00Z",
                "2026-10-12T10:05:00Z",  # BUY 1.0790
                "2026-10-12T10:10:00Z",  # gap/adverse open below SL, negative budget; SL exit should still process
                "2026-10-12T10:15:00Z",  # candidate appears but should remain blocked while exposure negative? (position exited)
            ],
            "open": [1.0800, 1.0799, 1.0775, 1.0785],
            "high": [1.0801, 1.0799, 1.0776, 1.0786],
            "low": [1.0799, 1.0789, 1.0770, 1.0779],
            "close": [1.0800, 1.0795, 1.0774, 1.0782],
            "volume": [100, 120, 110, 110],
        },
    )
    result = run_broker_simulation(**base_kwargs(path, initial_balance=1000.0, volume_lots=Decimal("0.05")))

    assert any(e["reason"] == "STOP_LOSS" for e in result["exits"])
    # No crash and simulation result shape intact.
    assert {"candles_processed", "grid_levels", "signals", "broker_orders", "exits", "account"}.issubset(result.keys())


def test_d443_overnight_rollover_realistic_includes_open_position(tmp_path):
    # Open position crosses UTC day boundary; new day snapshot should include it at BID open.
    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T10:00:00Z",
                "2026-10-12T23:55:00Z",  # BUY 1.0790
                "2026-10-13T00:05:00Z",  # new UTC day, position still open, candidate maybe blocked/allowed by new snapshot
                "2026-10-13T00:10:00Z",  # TP exit
            ],
            "open": [1.0800, 1.0799, 1.0795, 1.0795],
            "high": [1.0801, 1.0799, 1.0796, 1.0801],
            "low": [1.0799, 1.0789, 1.0792, 1.0792],
            "close": [1.0800, 1.0795, 1.0794, 1.0800],
            "volume": [100, 120, 110, 110],
        },
    )
    result = run_broker_simulation(**base_kwargs(path, initial_balance=1000.0, volume_lots=Decimal("0.01")))

    assert any(o["status"] == "SIMULATED" for o in result["broker_orders"])
    assert any(e["reason"] == "TAKE_PROFIT" for e in result["exits"])
    assert {"candles_processed", "grid_levels", "signals", "broker_orders", "exits", "account"}.issubset(result.keys())

# ---------------------------------------------------------------------------
# Stage 9 Phase 4.1: successful result integrity validation
# ---------------------------------------------------------------------------


def _snapshot_account_state(account):
    return {
        "balance": account.balance,
        "next_position_id": account.next_position_id,
        "quantity_mode": account.quantity_mode,
        "account_currency": account.account_currency,
        "open_positions_len": len(account.open_positions),
        "closed_positions_len": len(account.closed_positions),
        "open_position_ids": [p.position_id for p in account.open_positions],
        "closed_position_ids": [r.get("position_id") for r in account.closed_positions],
        "open_positions": list(account.open_positions),
        "closed_positions": list(account.closed_positions),
    }


def test_result_integrity_valid_result_passes(tmp_path):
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
    result = run_broker_simulation(**base_kwargs(path))
    _validate_broker_simulation_result({k: v for k, v in result.items() if k != "performance"})
    assert result["performance"]


def test_result_integrity_inconsistent_successful_order_position_relationship(tmp_path):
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
    result = run_broker_simulation(**base_kwargs(path))
    tampered = dict(result)
    tampered["broker_orders"] = [dict(result["broker_orders"][0])]
    tampered["broker_orders"][0]["status"] = "REJECTED"
    with pytest.raises(BrokerSimulationResultIntegrityError) as excinfo:
        _validate_broker_simulation_result(tampered)
    err = excinfo.value
    assert err.stage == "result_validation"
    assert err.completed_result is tampered


def test_result_integrity_missing_exit_record_rejected(tmp_path):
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
    result = run_broker_simulation(**base_kwargs(path))
    tampered = dict(result)
    tampered["exits"] = []
    with pytest.raises(BrokerSimulationResultIntegrityError) as excinfo:
        _validate_broker_simulation_result(tampered)
    assert "exits" in str(excinfo.value).lower() or "closed_positions" in str(excinfo.value).lower()


def test_result_integrity_duplicated_exit_record_rejected(tmp_path):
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
    result = run_broker_simulation(**base_kwargs(path))
    tampered = dict(result)
    tampered["exits"] = [dict(result["exits"][0]), dict(result["exits"][0])]
    with pytest.raises(BrokerSimulationResultIntegrityError) as excinfo:
        _validate_broker_simulation_result(tampered)
    assert "duplicate" in str(excinfo.value).lower()


def test_result_integrity_exit_referencing_nonexistent_closed_position_rejected(tmp_path):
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
    result = run_broker_simulation(**base_kwargs(path))
    tampered = dict(result)
    tampered["exits"] = [dict(result["exits"][0])]
    tampered["exits"][0]["position_id"] = 999999
    with pytest.raises(BrokerSimulationResultIntegrityError) as excinfo:
        _validate_broker_simulation_result(tampered)
    assert "not present in closed_positions" in str(excinfo.value)


def test_result_integrity_malformed_result_structure_rejected():
    with pytest.raises(BrokerSimulationResultIntegrityError):
        _validate_broker_simulation_result(["not", "a", "dict"])
    with pytest.raises(BrokerSimulationResultIntegrityError):
        _validate_broker_simulation_result({"candles_processed": 1})


def test_result_integrity_analytics_not_called_on_failure(tmp_path, monkeypatch):
    import simulation.broker_simulation_service as bss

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
    calls = {"n": 0}

    def fake_perf(_result):
        calls["n"] += 1
        return {"should_not": "run"}

    monkeypatch.setattr("analytics.performance.summarize_performance", fake_perf)

    real_validate = bss._validate_broker_simulation_result

    def fail_validate(result):
        real_validate(result)
        raise bss.BrokerSimulationResultIntegrityError(
            "injected integrity failure",
            stage="result_validation",
            candles_processed=result["candles_processed"],
            orders_recorded=sum(1 for o in result["broker_orders"] if o.get("status") == "SIMULATED"),
            exits_recorded=len(result["exits"]),
            completed_result=result,
        )

    monkeypatch.setattr(bss, "_validate_broker_simulation_result", fail_validate)
    with pytest.raises(BrokerSimulationResultIntegrityError) as excinfo:
        run_broker_simulation(**base_kwargs(path))
    assert excinfo.value.stage == "result_validation"
    assert calls["n"] == 0


def test_result_integrity_validation_does_not_mutate_state(tmp_path):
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
    result = run_broker_simulation(**base_kwargs(path))
    pre_analytics_result = {k: v for k, v in result.items() if k != "performance"}
    account = pre_analytics_result["account"]
    before = _snapshot_account_state(account)
    open_ids = tuple(id(p) for p in account.open_positions)
    closed_ids = tuple(id(r) for r in account.closed_positions)
    broker_orders_id = id(pre_analytics_result["broker_orders"])
    exits_id = id(pre_analytics_result["exits"])

    _validate_broker_simulation_result(pre_analytics_result)

    after = _snapshot_account_state(account)
    assert after["balance"] == before["balance"]
    assert after["next_position_id"] == before["next_position_id"]
    assert after["quantity_mode"] == before["quantity_mode"]
    assert after["account_currency"] == before["account_currency"]
    assert after["open_position_ids"] == before["open_position_ids"]
    assert after["closed_position_ids"] == before["closed_position_ids"]
    assert [id(p) for p in account.open_positions] == list(open_ids)
    assert [id(r) for r in account.closed_positions] == list(closed_ids)
    assert id(pre_analytics_result["broker_orders"]) == broker_orders_id
    assert id(pre_analytics_result["exits"]) == exits_id
    for before_rec, after_rec in zip(before["closed_positions"], account.closed_positions):
        assert after_rec.get("pnl_money") == before_rec.get("pnl_money")
        assert after_rec.get("entry_commission_money") == before_rec.get("entry_commission_money")
        assert after_rec.get("exit_commission_money") == before_rec.get("exit_commission_money")
        assert after_rec.get("total_commission_money") == before_rec.get("total_commission_money")
        assert after_rec.get("net_pnl_money") == before_rec.get("net_pnl_money")


def test_result_integrity_rejected_orders_excluded_from_success_count(tmp_path):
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
    result = run_broker_simulation(**base_kwargs(path))
    tampered = dict(result)
    tampered["broker_orders"] = [dict(result["broker_orders"][0]), {
        "order_id": 9999,
        "status": "REJECTED",
        "position_id": None,
        "rejection_reason": "test",
    }]
    _validate_broker_simulation_result({k: v for k, v in tampered.items() if k != "performance"})


def test_result_integrity_production_path_detects_inconsistency(tmp_path, monkeypatch):
    import simulation.broker_simulation_service as bss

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

    perf_calls = {"n": 0}

    def fake_perf(_result):
        perf_calls["n"] += 1
        return {"should_not": "run"}

    monkeypatch.setattr("analytics.performance.summarize_performance", fake_perf)

    real_validate = bss._validate_broker_simulation_result
    validate_calls = {"n": 0}

    def tamper_then_validate(result):
        validate_calls["n"] += 1
        # Controlled inconsistency at validation boundary: remove an exit record
        # from a real constructed result before invoking the real validator.
        result["exits"] = []
        return real_validate(result)

    monkeypatch.setattr(bss, "_validate_broker_simulation_result", tamper_then_validate)

    with pytest.raises(BrokerSimulationResultIntegrityError) as excinfo:
        run_broker_simulation(**base_kwargs(path))

    err = excinfo.value
    assert validate_calls["n"] == 1
    assert err.stage == "result_validation"
    assert perf_calls["n"] == 0
    assert isinstance(err.completed_result, dict)
    assert err.completed_result["exits"] == []


def test_result_integrity_completed_result_preserves_non_dict_object():
    sentinel = ["not", "a", "dict"]
    with pytest.raises(BrokerSimulationResultIntegrityError) as excinfo:
        _validate_broker_simulation_result(sentinel)
    err = excinfo.value
    assert err.completed_result is sentinel


def test_result_integrity_accepts_legitimate_empty_simulation(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.0800, 1.0800],
            "high": [1.0801, 1.0801],
            "low": [1.0799, 1.0799],
            "close": [1.0800, 1.0800],
            "volume": [100, 120],
        },
    )
    result = run_broker_simulation(**base_kwargs(path))
    assert result["broker_orders"] == []
    assert result["exits"] == []
    assert result["account"].open_positions == []
    assert result["account"].closed_positions == []
    _validate_broker_simulation_result({k: v for k, v in result.items() if k != "performance"})
    assert result["performance"]["trade_statistics"]["total_closed_trades"] == 0


def test_result_integrity_accepts_legitimate_open_and_closed_positions(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T10:00:00Z",
                "2026-10-12T10:05:00Z",  # BUY 1.0790
                "2026-10-12T10:10:00Z",  # TP at 1.0800 closes first position
                "2026-10-12T10:15:00Z",  # BUY 1.0790 re-entry, remains open
            ],
            "open": [1.0800, 1.0799, 1.0798, 1.0795],
            "high": [1.0801, 1.0799, 1.0801, 1.0796],
            "low": [1.0799, 1.0789, 1.0795, 1.0789],
            "close": [1.0800, 1.0795, 1.0800, 1.0793],
            "volume": [100, 120, 110, 110],
        },
    )
    result = run_broker_simulation(**base_kwargs(path))
    assert len(result["account"].closed_positions) >= 1
    assert len(result["account"].open_positions) >= 1
    pre_analytics = {k: v for k, v in result.items() if k != "performance"}
    _validate_broker_simulation_result(pre_analytics)
    assert result["performance"]


# ---------------------------------------------------------------------------
# Stage 9 Phase 4.2: partial_result diagnostics
# ---------------------------------------------------------------------------


def test_partial_result_position_exit_failure_includes_diagnostics(tmp_path, monkeypatch):
    import simulation.broker_simulation_service as bss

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

    injected = RuntimeError("exit boom")

    def boom(*args, **kwargs):
        raise injected

    monkeypatch.setattr(bss, "manage_broker_position_exit", boom)
    with pytest.raises(BrokerSimulationError) as excinfo:
        run_broker_simulation(**base_kwargs(path))

    err = excinfo.value
    assert err.stage == "position_exit"
    pr = err.partial_result
    assert isinstance(pr, dict)
    assert pr["stage"] == "position_exit"
    assert pr["candles_processed"] == 1
    assert pr["successful_orders_recorded"] == 1
    assert pr["rejected_orders_recorded"] == 0
    assert len(pr["broker_orders"]) == 1
    assert pr["exits"] == []
    assert len(pr["signals"]) >= 1
    assert pr["account"] is not None
    assert pr["grid_levels"] is not None
    assert err.original_error is injected
    assert err.__cause__ is injected


def test_partial_result_order_placement_failure_includes_diagnostics(tmp_path, monkeypatch):
    import simulation.broker_simulation_service as bss

    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.0800, 1.0799], "high": [1.0801, 1.0799], "low": [1.0799, 1.0789], "close": [1.0800, 1.0795], "volume": [100, 120],
        },
    )

    def boom(*args, **kwargs):
        raise RuntimeError("order boom")

    monkeypatch.setattr(bss, "place_simulated_broker_order", boom)
    with pytest.raises(BrokerSimulationError) as excinfo:
        run_broker_simulation(**base_kwargs(path))

    err = excinfo.value
    assert err.stage == "order_placement"
    pr = err.partial_result
    assert isinstance(pr, dict)
    assert pr["stage"] == "order_placement"
    assert pr["candles_processed"] == 0
    assert pr["successful_orders_recorded"] == 0
    assert pr["rejected_orders_recorded"] == 0
    assert pr["broker_orders"] == []
    assert pr["exits"] == []
    assert len(pr["signals"]) == 1
    assert pr["account"] is not None


def test_partial_result_preserves_earlier_exit_after_later_failure(tmp_path, monkeypatch):
    import simulation.broker_simulation_service as bss

    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T10:00:00Z",
                "2026-10-12T10:05:00Z",  # BUY 1.0790
                "2026-10-12T10:10:00Z",  # TP exit on 1.0790
                "2026-10-12T10:15:00Z",
                "2026-10-12T10:20:00Z",  # fresh BUY 1.0780; injected order failure here
            ],
            "open":  [1.0800, 1.0799, 1.0795, 1.0785, 1.0783],
            "high":  [1.0801, 1.0799, 1.0805, 1.0786, 1.0784],
            "low":   [1.0799, 1.0789, 1.0792, 1.0782, 1.0779],
            "close": [1.0800, 1.0795, 1.0802, 1.0784, 1.0782],
            "volume": [100, 120, 110, 110, 110],
        },
    )

    real_place = bss.place_simulated_broker_order
    calls = {"n": 0}

    def place_then_boom(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return real_place(**kwargs)
        raise RuntimeError("later order boom")

    monkeypatch.setattr(bss, "place_simulated_broker_order", place_then_boom)
    with pytest.raises(BrokerSimulationError) as excinfo:
        run_broker_simulation(**base_kwargs(path))

    err = excinfo.value
    pr = err.partial_result
    assert err.stage == "order_placement"
    assert pr["successful_orders_recorded"] == 1
    assert len(pr["exits"]) == 1
    assert pr["exits"][0]["reason"] == "TAKE_PROFIT"
    assert pr["candles_processed"] == 3


def test_partial_result_signal_generation_failure_includes_stage(tmp_path, monkeypatch):
    import simulation.broker_simulation_service as bss

    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.0800, 1.0799], "high": [1.0801, 1.0799], "low": [1.0799, 1.0789], "close": [1.0800, 1.0795], "volume": [100, 120],
        },
    )

    def boom(*args, **kwargs):
        raise RuntimeError("signal boom")

    monkeypatch.setattr(bss, "get_ohlc_touch_candidate", boom)
    with pytest.raises(BrokerSimulationError) as excinfo:
        run_broker_simulation(**base_kwargs(path))

    err = excinfo.value
    assert err.stage == "signal_generation"
    pr = err.partial_result
    assert pr["stage"] == "signal_generation"
    assert pr["candles_processed"] == 0
    assert pr["successful_orders_recorded"] == 0
    assert pr["rejected_orders_recorded"] == 0
    assert pr["broker_orders"] == []
    assert pr["exits"] == []


def test_partial_result_daily_risk_failure_includes_stage(tmp_path, monkeypatch):
    import simulation.broker_simulation_service as bss

    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.0800, 1.0799], "high": [1.0801, 1.0799], "low": [1.0799, 1.0789], "close": [1.0800, 1.0795], "volume": [100, 120],
        },
    )

    def boom(*args, **kwargs):
        raise RuntimeError("daily risk boom")

    monkeypatch.setattr(bss, "_resolve_broker_entry_daily_risk_budget", boom)
    with pytest.raises(BrokerSimulationError) as excinfo:
        run_broker_simulation(**base_kwargs(path))

    err = excinfo.value
    assert err.stage == "daily_risk"
    pr = err.partial_result
    assert pr["stage"] == "daily_risk"
    assert pr["candles_processed"] == 0
    assert pr["successful_orders_recorded"] == 0
    assert pr["rejected_orders_recorded"] == 0
    assert len(pr["signals"]) == 1


def test_partial_result_early_unexpected_failure_before_account_creation(tmp_path, monkeypatch):
    import simulation.broker_simulation_service as bss

    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.0800, 1.0799], "high": [1.0801, 1.0799], "low": [1.0799, 1.0789], "close": [1.0800, 1.0795], "volume": [100, 120],
        },
    )

    def boom(*args, **kwargs):
        raise RuntimeError("account boom")

    monkeypatch.setattr(bss, "create_account", boom)
    with pytest.raises(BrokerSimulationError) as excinfo:
        run_broker_simulation(**base_kwargs(path))

    err = excinfo.value
    assert err.stage == "account_creation"
    pr = err.partial_result
    assert isinstance(pr, dict)
    assert pr["account"] is None
    assert pr["grid_levels"] is None
    assert pr["broker_orders"] == []
    assert pr["exits"] == []
    assert pr["signals"] == []
    assert pr["successful_orders_recorded"] == 0
    assert pr["rejected_orders_recorded"] == 0


def test_partial_result_order_counts_include_rejected_records(tmp_path, monkeypatch):
    import simulation.broker_simulation_service as bss

    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z", "2026-10-12T10:10:00Z", "2026-10-12T10:15:00Z"],
            "open": [1.0800, 1.0799, 1.0799, 1.0799],
            "high": [1.0801, 1.0799, 1.0799, 1.0799],
            "low": [1.0799, 1.0789, 1.0789, 1.0789],
            "close": [1.0800, 1.0795, 1.0795, 1.0795],
            "volume": [100, 120, 110, 110],
        },
    )
    real_place = bss.place_simulated_broker_order
    calls = {"n": 0}

    def reject_then_boom(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            order = real_place(**kwargs)
            order["status"] = "REJECTED"
            order["rejection_reason"] = "injected_test_rejection"
            order["position_id"] = None
            kwargs["account"].open_positions.clear()
            return order
        raise RuntimeError("boom after rejection")

    monkeypatch.setattr(bss, "place_simulated_broker_order", reject_then_boom)
    monkeypatch.setattr(bss, "is_level_touched", lambda *a, **k: False)
    monkeypatch.setattr(bss, "get_ohlc_touch_candidate", lambda *a, **k: {
        "action": "BUY", "price": 1.0790, "level": 1.0790, "touch_mode": "range"
    })
    with pytest.raises(BrokerSimulationError) as excinfo:
        run_broker_simulation(**base_kwargs(path))

    pr = excinfo.value.partial_result
    assert pr["successful_orders_recorded"] == 0
    assert pr["rejected_orders_recorded"] == 1
    assert len(pr["broker_orders"]) == 1


def test_partial_result_diagnostic_access_does_not_mutate_state(tmp_path, monkeypatch):
    import simulation.broker_simulation_service as bss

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

    def boom(*args, **kwargs):
        raise RuntimeError("exit boom")

    monkeypatch.setattr(bss, "manage_broker_position_exit", boom)
    with pytest.raises(BrokerSimulationError) as excinfo:
        run_broker_simulation(**base_kwargs(path))

    err = excinfo.value
    pr = err.partial_result
    account = pr["account"]
    before = _snapshot_account_state(account)
    orders_id = id(pr["broker_orders"])
    exits_id = id(pr["exits"])
    signals_id = id(pr["signals"])
    # Read-only access
    _ = (err.stage, err.orders_recorded, err.exits_recorded, pr["successful_orders_recorded"])
    after = _snapshot_account_state(account)
    assert after == before
    assert id(pr["broker_orders"]) == orders_id
    assert id(pr["exits"]) == exits_id
    assert id(pr["signals"]) == signals_id


def test_partial_result_none_for_analytics_and_integrity_failures(tmp_path, monkeypatch):
    import simulation.broker_simulation_service as bss

    path = write_market_file(
        tmp_path,
        {
            "time": ["2026-10-12T10:00:00Z", "2026-10-12T10:05:00Z"],
            "open": [1.0800, 1.0799], "high": [1.0801, 1.0799], "low": [1.0799, 1.0789], "close": [1.0800, 1.0795], "volume": [100, 120],
        },
    )

    def boom_perf(_result):
        raise RuntimeError("analytics boom")

    monkeypatch.setattr("analytics.performance.summarize_performance", boom_perf)
    with pytest.raises(BrokerSimulationAnalyticsError) as excinfo:
        run_broker_simulation(**base_kwargs(path))
    assert excinfo.value.completed_result is not None
    assert excinfo.value.partial_result is None

    monkeypatch.setattr("analytics.performance.summarize_performance", lambda r: {"ok": True})
    real_validate = bss._validate_broker_simulation_result

    def fail_validate(result):
        real_validate(result)
        raise bss.BrokerSimulationResultIntegrityError(
            "injected integrity failure",
            stage="result_validation",
            candles_processed=result["candles_processed"],
            orders_recorded=sum(1 for o in result["broker_orders"] if o.get("status") == "SIMULATED"),
            exits_recorded=len(result["exits"]),
            completed_result=result,
        )

    monkeypatch.setattr(bss, "_validate_broker_simulation_result", fail_validate)
    with pytest.raises(BrokerSimulationResultIntegrityError) as excinfo2:
        run_broker_simulation(**base_kwargs(path))
    assert excinfo2.value.completed_result is not None
    assert excinfo2.value.partial_result is None
