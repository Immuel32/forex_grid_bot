"""Read-only MetaTrader 5 adapter.

The adapter uses dependency injection and does not import the official
MetaTrader5 package at module import time.
"""

from .account import get_account_snapshot
from .config import MT5ConnectionConfig
from .errors import MT5AdapterError, MT5ConnectionError, MT5DataError, MT5ValidationError
from .market_data import get_tick_snapshot
from .models import AccountSnapshot, SymbolSnapshot, TickSnapshot
from .symbols import get_symbol_snapshot, select_symbol
from .provenance import (
    BrokerSpecHandoff,
    resolve_broker_spec_handoff,
    static_broker_spec_handoff,
    static_eurusd_exness_handoff,
    validated_snapshot_handoff,
)
from .terminal import initialize_terminal, shutdown_terminal, terminal_initialized

__all__ = [
    "AccountSnapshot",
    "BrokerSpecHandoff",
    "MT5AdapterError",
    "MT5ConnectionConfig",
    "MT5ConnectionError",
    "MT5DataError",
    "MT5ValidationError",
    "SymbolSnapshot",
    "TickSnapshot",
    "get_account_snapshot",
    "get_symbol_snapshot",
    "get_tick_snapshot",
    "initialize_terminal",
    "resolve_broker_spec_handoff",
    "select_symbol",
    "shutdown_terminal",
    "static_broker_spec_handoff",
    "static_eurusd_exness_handoff",
    "terminal_initialized",
    "validated_snapshot_handoff",
]
