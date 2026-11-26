from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal


@dataclass(frozen=True)
class AccountSnapshot:
    login_masked: str | None
    server: str
    currency: str
    company: str | None
    trade_mode: int | None
    margin_mode: int | None
    leverage: int | None


@dataclass(frozen=True)
class SymbolSnapshot:
    symbol: str
    visible: bool | None
    digits: int
    point: Decimal
    trade_tick_size: Decimal
    trade_tick_value: Decimal | None
    contract_size: Decimal
    volume_min: Decimal
    volume_max: Decimal
    volume_step: Decimal
    currency_margin: str | None
    currency_profit: str | None
    trade_mode: int | None


@dataclass(frozen=True)
class TickSnapshot:
    symbol: str
    bid: Decimal
    ask: Decimal
    time: datetime | None
    time_msc: int | None
    flags: int | None


def mask_login(login: object) -> str | None:
    if login is None:
        return None
    text = str(login)
    if not text:
        return None
    if len(text) <= 4:
        return "*" * len(text)
    return f"{'*' * (len(text) - 4)}{text[-4:]}"


def utc_from_epoch(seconds: object) -> datetime | None:
    if seconds is None:
        return None
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        return None
    if seconds <= 0:
        return None
    return datetime.fromtimestamp(float(seconds), tz=timezone.utc)
