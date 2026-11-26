from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Any

from .config import MT5ConnectionConfig
from .errors import MT5DataError, MT5ValidationError
from .models import SymbolSnapshot
from .terminal import _call, _last_error


def _get_attr(obj: Any, name: str):
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def _required_decimal(obj: Any, name: str, *, positive: bool) -> Decimal:
    value = _get_attr(obj, name)
    if value is None:
        raise MT5ValidationError(f"Symbol field {name} is missing.")
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal, str)):
        raise MT5ValidationError(f"Symbol field {name} must be numeric.")
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise MT5ValidationError(f"Symbol field {name} must be numeric.") from exc
    if not dec.is_finite():
        raise MT5ValidationError(f"Symbol field {name} must be finite.")
    if positive and dec <= 0:
        raise MT5ValidationError(f"Symbol field {name} must be > 0.")
    if not positive and dec < 0:
        raise MT5ValidationError(f"Symbol field {name} must be >= 0.")
    return dec


def _optional_decimal(obj: Any, name: str, *, positive: bool = False, allow_zero: bool = True) -> Decimal | None:
    value = _get_attr(obj, name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal, str)):
        raise MT5ValidationError(f"Symbol field {name} must be numeric or None.")
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise MT5ValidationError(f"Symbol field {name} must be numeric or None.") from exc
    if not dec.is_finite():
        raise MT5ValidationError(f"Symbol field {name} must be finite.")
    if positive and dec < 0:
        raise MT5ValidationError(f"Symbol field {name} must be >= 0.")
    if positive and not allow_zero and dec == 0:
        raise MT5ValidationError(f"Symbol field {name} must be > 0.")
    if not positive and dec < 0:
        raise MT5ValidationError(f"Symbol field {name} must be >= 0.")
    return dec


def _required_int(obj: Any, name: str, *, min_value: int = 0) -> int:
    value = _get_attr(obj, name)
    if value is None:
        raise MT5ValidationError(f"Symbol field {name} is missing.")
    if isinstance(value, bool) or not isinstance(value, int):
        # Accept integral floats/strings from some wrappers only when exact.
        if isinstance(value, (float, Decimal)) and value == int(value):
            value = int(value)
        elif isinstance(value, str) and value.strip().lstrip("-").isdigit():
            value = int(value.strip())
        else:
            raise MT5ValidationError(f"Symbol field {name} must be an integer.")
    if value < min_value:
        raise MT5ValidationError(f"Symbol field {name} must be >= {min_value}.")
    return value


def _optional_str(obj: Any, name: str) -> str | None:
    value = _get_attr(obj, name)
    if value is None:
        return None
    if not isinstance(value, str):
        value = str(value)
    value = value.strip()
    return value or None


def _optional_int(obj: Any, name: str) -> int | None:
    value = _get_attr(obj, name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        if isinstance(value, (float, Decimal)) and value == int(value):
            return int(value)
        raise MT5ValidationError(f"Symbol field {name} must be int or None.")
    return value


def select_symbol(api: Any, symbol: str) -> bool:
    if not isinstance(symbol, str) or not symbol.strip():
        raise MT5ValidationError("symbol must be a non-empty string.")
    symbol = symbol.strip()
    result = _call(api, "symbol_select", symbol, True)
    if result is True:
        return True
    err = _last_error(api)
    raise MT5DataError(f"MT5 symbol_select failed for {symbol!r}: result={result!r}, last_error={err!r}")


def get_symbol_snapshot(api: Any, config: MT5ConnectionConfig) -> SymbolSnapshot:
    if not isinstance(config, MT5ConnectionConfig):
        raise MT5ValidationError("config must be MT5ConnectionConfig.")

    select_symbol(api, config.symbol)
    info = _call(api, "symbol_info", config.symbol)
    if info is None:
        err = _last_error(api)
        raise MT5DataError(f"MT5 symbol_info returned None for {config.symbol!r}: last_error={err!r}")

    symbol_name = _get_attr(info, "name") or config.symbol
    if not isinstance(symbol_name, str) or not symbol_name.strip():
        raise MT5ValidationError("Symbol name is missing or invalid.")
    symbol_name = symbol_name.strip()
    if symbol_name != config.symbol:
        # Avoid silently accepting a different symbol snapshot.
        raise MT5ValidationError(
            f"Symbol mismatch: expected {config.symbol!r}, got {symbol_name!r}."
        )

    visible_raw = _get_attr(info, "visible")
    visible = None
    if visible_raw is not None:
        if isinstance(visible_raw, bool):
            visible = visible_raw
        elif isinstance(visible_raw, int) and visible_raw in (0, 1):
            visible = bool(visible_raw)
        else:
            raise MT5ValidationError("Symbol field visible must be bool/int or None.")

    digits = _required_int(info, "digits", min_value=0)
    point = _required_decimal(info, "point", positive=True)
    trade_tick_size = _required_decimal(info, "trade_tick_size", positive=True)
    # trade_tick_value can be unavailable from some brokers/contexts; preserve as None.
    # Zero is distinct from missing and remains invalid for monetary tick valuation.
    trade_tick_value = _optional_decimal(info, "trade_tick_value", positive=True, allow_zero=False)
    contract_size = _required_decimal(info, "trade_contract_size", positive=True)
    volume_min = _required_decimal(info, "volume_min", positive=True)
    volume_max = _required_decimal(info, "volume_max", positive=True)
    volume_step = _required_decimal(info, "volume_step", positive=True)

    if volume_min > volume_max:
        raise MT5ValidationError("Symbol volume_min must be <= volume_max.")
    if volume_step > volume_max:
        raise MT5ValidationError("Symbol volume_step must be <= volume_max.")

    currency_margin = _optional_str(info, "currency_margin")
    currency_profit = _optional_str(info, "currency_profit")
    trade_mode = _optional_int(info, "trade_mode")

    return SymbolSnapshot(
        symbol=symbol_name,
        visible=visible,
        digits=digits,
        point=point,
        trade_tick_size=trade_tick_size,
        trade_tick_value=trade_tick_value,
        contract_size=contract_size,
        volume_min=volume_min,
        volume_max=volume_max,
        volume_step=volume_step,
        currency_margin=currency_margin,
        currency_profit=currency_profit,
        trade_mode=trade_mode,
    )
