from datetime import datetime, timezone
from decimal import Decimal

import pytest

from brokers.mt5.account import get_account_snapshot
from brokers.mt5.config import MT5ConnectionConfig
from brokers.mt5.errors import MT5ConnectionError, MT5DataError, MT5ValidationError
from brokers.mt5.market_data import get_tick_snapshot
from brokers.mt5.symbols import get_symbol_snapshot, select_symbol
from brokers.mt5.terminal import _call, initialize_terminal, shutdown_terminal, terminal_initialized


class FakeMT5API:
    def __init__(self):
        self.initialized = False
        self.shutdown_calls = 0
        self.init_calls = []
        self.symbol_select_calls = []
        self._last_error = (1, "Success")
        self.account = {
            "login": 12345678,
            "server": "Exness-MT5Trial",
            "currency": "USD",
            "company": "Exness",
            "trade_mode": 0,
            "margin_mode": 2,
            "leverage": 2000,
        }
        self.symbol = {
            "name": "EURUSDm",
            "visible": True,
            "digits": 5,
            "point": 0.00001,
            "trade_tick_size": 0.00001,
            "trade_tick_value": 1.0,
            "trade_contract_size": 100000,
            "volume_min": 0.01,
            "volume_max": 200.0,
            "volume_step": 0.01,
            "currency_margin": "EUR",
            "currency_profit": "USD",
            "trade_mode": 4,
        }
        now = int(datetime.now(timezone.utc).timestamp())
        self.tick = {
            "bid": 1.10000,
            "ask": 1.10020,
            "time": now,
            "time_msc": now * 1000,
            "flags": 2,
        }

    def initialize(self, *args, **kwargs):
        self.init_calls.append((args, kwargs))
        self.initialized = True
        self._last_error = (1, "Success")
        return True

    def shutdown(self):
        self.shutdown_calls += 1
        self.initialized = False
        return None

    def last_error(self):
        return self._last_error

    def terminal_info(self):
        if not self.initialized:
            return None
        return {"connected": True}

    def account_info(self):
        return self.account

    def symbol_select(self, symbol, enable):
        self.symbol_select_calls.append((symbol, enable))
        if self.symbol and self.symbol.get("name") == symbol and enable:
            return True
        self._last_error = (2, "Symbol not found")
        return False

    def symbol_info(self, symbol):
        if self.symbol and self.symbol.get("name") == symbol:
            return self.symbol
        return None

    def symbol_info_tick(self, symbol):
        if self.symbol and self.symbol.get("name") == symbol:
            return self.tick
        return None

    def order_send(self, request):
        return {"retcode": 10009}


@pytest.fixture
def cfg():
    return MT5ConnectionConfig(expected_server="Exness-MT5Trial", expected_currency="USD", symbol="EURUSDm")


@pytest.fixture
def api():
    return FakeMT5API()


def test_initialize_success(api):
    assert initialize_terminal(api) is True
    assert api.init_calls


def test_initialize_failure_reports_last_error(api):
    api.initialize = lambda *a, **k: False
    api._last_error = (-10005, "IPC timeout")
    with pytest.raises(MT5ConnectionError) as exc:
        initialize_terminal(api)
    assert "IPC timeout" in str(exc.value)


def test_shutdown_success(api):
    initialize_terminal(api)
    shutdown_terminal(api)
    assert api.shutdown_calls == 1


def test_shutdown_failure(api):
    api.shutdown = lambda: False
    api._last_error = (99, "bad")
    with pytest.raises(MT5ConnectionError):
        shutdown_terminal(api)


def test_terminal_initialized_status(api):
    assert terminal_initialized(api) is False
    initialize_terminal(api)
    assert terminal_initialized(api) is True


def test_adapter_blocks_forbidden_trade_call(api):
    with pytest.raises(MT5ConnectionError, match="Forbidden trading operation"):
        _call(api, "order_send", {})


def test_account_snapshot_success_masks_login_and_validates(api, cfg):
    snap = get_account_snapshot(api, cfg)
    assert snap.login_masked == "****5678"
    assert "12345678" not in repr(snap)
    assert snap.currency == "USD"
    assert snap.server == "Exness-MT5Trial"


def test_account_snapshot_server_mismatch_fails(api, cfg):
    api.account["server"] = "Other-Server"
    with pytest.raises(MT5ValidationError, match="server does not match"):
        get_account_snapshot(api, cfg)


def test_account_snapshot_currency_mismatch_fails(api, cfg):
    api.account["currency"] = "EUR"
    with pytest.raises(MT5ValidationError, match="currency mismatch"):
        get_account_snapshot(api, cfg)


def test_account_snapshot_missing_info_fails(api, cfg):
    api.account_info = lambda: None
    api._last_error = (1, "no account")
    with pytest.raises(MT5DataError, match="account_info returned None"):
        get_account_snapshot(api, cfg)


def test_symbol_select_and_snapshot(api, cfg):
    snap = get_symbol_snapshot(api, cfg)
    assert api.symbol_select_calls == [("EURUSDm", True)]
    assert snap.symbol == "EURUSDm"
    assert snap.digits == 5
    assert snap.point == Decimal("0.00001")
    assert snap.trade_tick_size == Decimal("0.00001")
    assert snap.trade_tick_value == Decimal("1.0")
    assert snap.contract_size == Decimal("100000")
    assert snap.volume_min == Decimal("0.01")
    assert snap.volume_max == Decimal("200.0")
    assert snap.volume_step == Decimal("0.01")
    assert snap.currency_profit == "USD"


def test_symbol_select_failure(api):
    api._last_error = (1, "no symbol")
    api.symbol_select = lambda s, e: False
    with pytest.raises(MT5DataError, match="symbol_select failed"):
        select_symbol(api, "EURUSDm")


def test_symbol_missing_required_field_fails(api, cfg):
    del api.symbol["volume_step"]
    with pytest.raises(MT5ValidationError, match="volume_step is missing"):
        get_symbol_snapshot(api, cfg)


def test_symbol_zero_required_field_distinguished(api, cfg):
    api.symbol["trade_tick_value"] = 0
    with pytest.raises(MT5ValidationError, match="trade_tick_value must be > 0"):
        get_symbol_snapshot(api, cfg)


def test_symbol_invalid_volume_bounds_fail(api, cfg):
    api.symbol["volume_min"] = 1.0
    api.symbol["volume_max"] = 0.5
    with pytest.raises(MT5ValidationError, match="volume_min must be <= volume_max"):
        get_symbol_snapshot(api, cfg)


def test_tick_snapshot_success(api, cfg):
    snap = get_tick_snapshot(api, cfg)
    assert snap.symbol == "EURUSDm"
    assert snap.bid == Decimal("1.10000")
    assert snap.ask == Decimal("1.10020")
    assert snap.time is not None


def test_tick_missing_fails(api, cfg):
    api.symbol_info_tick = lambda s: None
    api._last_error = (2, "no tick")
    with pytest.raises(MT5DataError, match="symbol_info_tick returned None"):
        get_tick_snapshot(api, cfg)


def test_tick_rejects_crossed_quote(api, cfg):
    api.tick["bid"] = 1.10030
    api.tick["ask"] = 1.10020
    with pytest.raises(MT5ValidationError, match="Crossed quote"):
        get_tick_snapshot(api, cfg)


def test_tick_rejects_invalid_prices(api, cfg):
    api.tick["bid"] = 0.0
    with pytest.raises(MT5ValidationError, match="bid must be finite and > 0"):
        get_tick_snapshot(api, cfg)


def test_tick_rejects_stale(api):
    old = int(datetime(2020, 1, 1, tzinfo=timezone.utc).timestamp())
    api.tick["time"] = old
    api.tick["time_msc"] = old * 1000
    cfg = MT5ConnectionConfig(expected_server="Exness-MT5Trial", max_tick_age_seconds=10)
    with pytest.raises(MT5ValidationError, match="stale"):
        get_tick_snapshot(api, cfg)


def test_tick_missing_timestamp_with_freshness_check_fails(api):
    api.tick.pop("time", None)
    api.tick.pop("time_msc", None)
    cfg = MT5ConnectionConfig(expected_server="Exness-MT5Trial", max_tick_age_seconds=10)
    with pytest.raises(MT5ValidationError, match="timestamp missing"):
        get_tick_snapshot(api, cfg)


def test_importing_brokers_mt5_does_not_require_metatrader5_package():
    import importlib
    import sys

    sys.modules.pop("MetaTrader5", None)
    mod = importlib.import_module("brokers.mt5")
    assert hasattr(mod, "initialize_terminal")
