from __future__ import annotations

from typing import Any

from .errors import MT5ConnectionError, MT5DataError


_FORBIDDEN_TRADE_METHODS = (
    "order_send",
    "order_check",
    "order_modify",
    "positions_get",
    "positions_total",
    "history_orders_get",
    "history_deals_get",
    "history_orders_total",
    "history_deals_total",
    "Buy",
    "Sell",
    "Close",
)


def _call(api: Any, method: str, *args, **kwargs):
    if method in _FORBIDDEN_TRADE_METHODS:
        raise MT5ConnectionError(f"Forbidden trading operation requested: {method}")
    func = getattr(api, method, None)
    if func is None or not callable(func):
        raise MT5DataError(f"MT5 API missing required method: {method}")
    return func(*args, **kwargs)


def _last_error(api: Any) -> object:
    func = getattr(api, "last_error", None)
    if func is None or not callable(func):
        return None
    try:
        return func()
    except Exception:
        return None


def ensure_read_only_api(api: Any) -> None:
    """Adapter safety check.

    The real MetaTrader5 module exposes trading methods; this adapter must never
    call them. We do not reject the presence of such methods, but we guard every
    call through _call() and block forbidden names.
    """
    return None


def initialize_terminal(api: Any, *, path: str | None = None, **kwargs) -> bool:
    ensure_read_only_api(api)
    try:
        if path is not None:
            result = _call(api, "initialize", path, **kwargs)
        else:
            result = _call(api, "initialize", **kwargs)
    except (MT5DataError, MT5ConnectionError):
        raise
    except Exception as exc:
        raise MT5ConnectionError(f"MT5 initialize raised an exception: {exc}") from exc

    if result is True:
        return True

    err = _last_error(api)
    raise MT5ConnectionError(f"MT5 initialize failed: result={result!r}, last_error={err!r}")


def terminal_initialized(api: Any) -> bool:
    try:
        result = _call(api, "terminal_info")
    except Exception as exc:
        raise MT5ConnectionError(f"MT5 terminal status check failed: {exc}") from exc
    return result is not None


def shutdown_terminal(api: Any) -> None:
    try:
        result = _call(api, "shutdown")
    except Exception as exc:
        raise MT5ConnectionError(f"MT5 shutdown raised an exception: {exc}") from exc

    if result not in (None, True):
        err = _last_error(api)
        raise MT5ConnectionError(f"MT5 shutdown failed: result={result!r}, last_error={err!r}")
