from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any

from .config import MT5ConnectionConfig
from .errors import MT5DataError, MT5ValidationError
from .models import TickSnapshot, utc_from_epoch
from .terminal import _call, _last_error


def _get_attr(obj: Any, name: str):
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def _tick_decimal(obj: Any, name: str) -> Decimal:
    value = _get_attr(obj, name)
    if value is None:
        raise MT5ValidationError(f"Tick field {name} is missing.")
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal, str)):
        raise MT5ValidationError(f"Tick field {name} must be numeric.")
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise MT5ValidationError(f"Tick field {name} must be numeric.") from exc
    if not dec.is_finite() or dec <= 0:
        raise MT5ValidationError(f"Tick field {name} must be finite and > 0.")
    return dec


def get_tick_snapshot(api: Any, config: MT5ConnectionConfig) -> TickSnapshot:
    if not isinstance(config, MT5ConnectionConfig):
        raise MT5ValidationError("config must be MT5ConnectionConfig.")

    tick = _call(api, "symbol_info_tick", config.symbol)
    if tick is None:
        err = _last_error(api)
        raise MT5DataError(f"MT5 symbol_info_tick returned None for {config.symbol!r}: last_error={err!r}")

    bid = _tick_decimal(tick, "bid")
    ask = _tick_decimal(tick, "ask")
    if ask < bid:
        raise MT5ValidationError(f"Crossed quote: ask {ask} < bid {bid}.")

    time_msc = _get_attr(tick, "time_msc")
    time_sec = _get_attr(tick, "time")

    dt = None
    if time_msc is not None:
        if isinstance(time_msc, bool) or not isinstance(time_msc, (int, float)):
            raise MT5ValidationError("Tick time_msc must be numeric or None.")
        if time_msc > 0:
            dt = datetime.fromtimestamp(float(time_msc) / 1000.0, tz=timezone.utc)
            time_msc = int(time_msc)
        else:
            time_msc = None
    if dt is None:
        dt = utc_from_epoch(time_sec)
        time_msc = None

    if config.max_tick_age_seconds is not None:
        if dt is None:
            raise MT5ValidationError("Tick timestamp missing; cannot verify freshness.")
        age = (datetime.now(timezone.utc) - dt).total_seconds()
        if age < 0:
            # Allow small clock skew? No: make explicit.
            raise MT5ValidationError("Tick timestamp is in the future; freshness cannot be verified.")
        if age > float(config.max_tick_age_seconds):
            raise MT5ValidationError(
                f"Tick is stale: age {age:.3f}s exceeds max {config.max_tick_age_seconds}s."
            )

    flags = _get_attr(tick, "flags")
    if flags is not None and (isinstance(flags, bool) or not isinstance(flags, int)):
        raise MT5ValidationError("Tick flags must be int or None.")

    return TickSnapshot(
        symbol=config.symbol,
        bid=bid,
        ask=ask,
        time=dt,
        time_msc=time_msc,
        flags=flags,
    )
