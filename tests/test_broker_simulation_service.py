from decimal import Decimal

import pandas as pd
import pytest

from config.broker_spec import EURUSDm_EXNESS_STANDARD_SPEC
from config.instrument import EURUSD_SPEC
from config.quantity import QuantityMode
from execution.order_manager import simulated_broker_orders, simulated_orders
from risk.monetary import MonetaryContext
from simulation.broker_simulation_service import run_broker_simulation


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
    assert set(result.keys()) == {
        "candles_processed", "grid_levels", "signals", "broker_orders", "exits", "account"
    }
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


def test_broker_simulation_daily_loss_updates_after_realized_exit(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T10:00:00Z",
                "2026-10-12T10:05:00Z",  # BUY 1.0790
                "2026-10-12T10:10:00Z",  # SL hit for 1.0790 (realized -1.00)
                "2026-10-12T10:15:00Z",  # setup, 1.0780 untouched
                "2026-10-12T10:20:00Z",  # fresh BUY 1.0780 candidate; daily loss should block
            ],
            "open": [1.0800, 1.0799, 1.0795, 1.0785, 1.0783],
            "high": [1.0801, 1.0799, 1.0796, 1.0786, 1.0784],
            "low": [1.0799, 1.0789, 1.0775, 1.0782, 1.0779],
            "close": [1.0800, 1.0795, 1.0785, 1.0784, 1.0782],
            "volume": [100, 120, 110, 110, 110],
        },
    )
    # initial daily_loss=9.0, realized SL -1.0 => 10.0, should reject next entry.
    result = run_broker_simulation(**base_kwargs(path, daily_loss=Decimal("9.0"), initial_balance=1000.0))
    assert any(e["reason"] == "STOP_LOSS" for e in result["exits"])
    rejected = [o for o in result["broker_orders"] if o["status"] == "REJECTED"]
    assert rejected
    assert any(o.get("rejection_reason") == "daily_loss_exceeded" for o in rejected)


def test_broker_simulation_decimal_daily_loss_precision_preserved(tmp_path, monkeypatch):
    import execution.order_manager as om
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
    # 0.02 lots * 10 pips = 2.0 USD risk; daily limit = 10.0 USD on 1000 balance.
    # This Decimal is just above 8.0 but float() rounds to 8.0, so a float path
    # would wrongly accept (8.0 + 2.0 == 10.0) while Decimal preserves rejection.
    precise_loss = Decimal("8.0000000000000001")
    assert precise_loss > Decimal("8")
    assert float(precise_loss) == 8.0
    captured = {}
    real = om.place_simulated_broker_order

    def spy(**kwargs):
        captured["daily_loss"] = kwargs.get("daily_loss")
        return real(**kwargs)

    monkeypatch.setattr(bss, "place_simulated_broker_order", spy)
    result = run_broker_simulation(
        **base_kwargs(path, daily_loss=precise_loss, initial_balance=1000.0, volume_lots=Decimal("0.02"))
    )
    assert isinstance(captured["daily_loss"], Decimal)
    assert captured["daily_loss"] == precise_loss
    assert result["broker_orders"][0]["rejection_reason"] == "daily_loss_exceeded"

    simulated_orders.clear()
    simulated_broker_orders.clear()
    control = run_broker_simulation(
        **base_kwargs(path, daily_loss=Decimal("8.0"), initial_balance=1000.0, volume_lots=Decimal("0.02"))
    )
    assert control["broker_orders"][0]["status"] == "SIMULATED"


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
    with pytest.raises(ValueError, match="no stop-loss"):
        run_broker_simulation(**base_kwargs(path))


def test_broker_simulation_daily_loss_boundary_rejects_entries_when_projected_loss_exceeds_limit(tmp_path):
    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T10:00:00Z",
                "2026-10-12T10:05:00Z",  # BUY 1.0790
                "2026-10-12T10:10:00Z",  # TP hit on 1.0790 (+1.0), no new downward touch
                "2026-10-12T10:15:00Z",  # BUY 1.0780
                "2026-10-12T10:20:00Z",  # SL hit on 1.0780 (-1.0)
                "2026-10-12T10:25:00Z",  # fresh downward touch candidate blocked by daily loss
            ],
            "open":  [1.0800, 1.0795, 1.0798, 1.0785, 1.0783, 1.0775],
            "high":  [1.0801, 1.0796, 1.0801, 1.0786, 1.0784, 1.0776],
            "low":   [1.0799, 1.0789, 1.0795, 1.0782, 1.0779, 1.0769],
            "close": [1.0800, 1.0793, 1.0800, 1.0784, 1.0781, 1.0772],
            "volume": [100] * 6,
        },
    )
    result = run_broker_simulation(**base_kwargs(path, daily_loss=Decimal("9.4"), initial_balance=1000.0))
    # 9.4 + 1.0 proposed risk > 10.0 daily limit, so entries rejected before any exit.
    assert result["exits"] == []
    assert any(o.get("rejection_reason") == "daily_loss_exceeded" for o in result["broker_orders"])


def test_broker_simulation_profit_reduces_daily_loss_before_later_losing_trade(tmp_path, monkeypatch):
    import execution.order_manager as om
    import simulation.broker_simulation_service as bss

    path = write_market_file(
        tmp_path,
        {
            "time": [
                "2026-10-12T10:00:00Z",
                "2026-10-12T10:05:00Z",  # BUY 1.0790
                "2026-10-12T10:10:00Z",  # TP hit on 1.0790 (+1.0)
                "2026-10-12T10:15:00Z",  # BUY 1.0800 after profit reduced daily loss
                "2026-10-12T10:20:00Z",  # TP hit on 1.0800 (+1.0)
                "2026-10-12T10:25:00Z",  # BUY 1.0780; later SL hit (-1.0)
            ],
            "open":  [1.0800, 1.0795, 1.0798, 1.0785, 1.0783, 1.0775],
            "high":  [1.0801, 1.0796, 1.0801, 1.0786, 1.0784, 1.0776],
            "low":   [1.0799, 1.0789, 1.0795, 1.0782, 1.0779, 1.0769],
            "close": [1.0800, 1.0793, 1.0800, 1.0784, 1.0781, 1.0772],
            "volume": [100] * 6,
        },
    )

    daily_losses_at_order = []
    real_place = om.place_simulated_broker_order

    def spy(**kwargs):
        daily_losses_at_order.append((kwargs["price"], kwargs["daily_loss"]))
        return real_place(**kwargs)

    monkeypatch.setattr(bss, "place_simulated_broker_order", spy)
    result = run_broker_simulation(**base_kwargs(path, daily_loss=Decimal("9.0"), initial_balance=1000.0))

    # Daily limit 10.0, 0.01 lot * 10 pips = 1.0 risk per entry.
    # Entry 1 @1.0790 sees 9.0; TP +1.0 reduces accumulated daily loss to 8.0.
    # Entry 2 @1.0800 is a SELL. Candle 10:15 opens at 1.0785, gapping below
    # TP 1.0790, so broker-aware gap fill uses BID open 1.0785 (favorable gap).
    # SELL P&L = (1.0800 - 1.0785) * 0.01 * 100000 = +1.5, reducing daily loss to 6.5.
    # Entry 3 @1.0780 sees 6.5 and SL -1.0 increases accumulated daily loss to 7.5.
    assert daily_losses_at_order == [
        (1.079, Decimal("9.0")),
        (1.08, Decimal("8.00000")),
        (1.078, Decimal("6.500000")),
    ]
    assert [e["reason"] for e in result["exits"]] == ["TAKE_PROFIT", "TAKE_PROFIT", "STOP_LOSS"]
    assert [e["pnl_money"] for e in result["exits"]] == [Decimal("1.00000"), Decimal("1.500000"), Decimal("-1.00000")]
    assert [e["exit_price"] for e in result["exits"]] == [1.08, 1.0785, 1.077]
    assert [o["status"] for o in result["broker_orders"]] == ["SIMULATED", "SIMULATED", "SIMULATED"]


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
    with pytest.raises(RuntimeError, match="exit boom"):
        run_broker_simulation(**base_kwargs(path))

    # manage_broker_position_exit is responsible for its own rollback/atomicity
    # and was replaced here with an injected failure before calling through.
    # The simulation should not fabricate results; prior account mutations are
    # governed by the lower-level exit contract (not whole-simulation atomicity).
    assert len(simulated_broker_orders) == 1
    assert simulated_broker_orders[0]["status"] == "SIMULATED"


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
    with pytest.raises(RuntimeError, match="order boom"):
        run_broker_simulation(**base_kwargs(path))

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

    with pytest.raises(RuntimeError, match="later order boom"):
        run_broker_simulation(**base_kwargs(path))

    # Documented behavior: whole simulation is not atomic. Earlier successful
    # broker exit committed through broker close path remains committed. The
    # later injected order failure occurs before appending a second order record.
    assert calls["n"] == 2
    assert len(simulated_broker_orders) == 1
    assert simulated_broker_orders[0]["status"] == "SIMULATED"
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
    assert simulated_broker_orders[-1] is second["broker_orders"][0]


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
