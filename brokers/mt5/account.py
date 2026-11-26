from __future__ import annotations

from typing import Any

from .config import MT5ConnectionConfig
from .errors import MT5DataError, MT5ValidationError
from .models import AccountSnapshot, mask_login
from .terminal import _call, _last_error


def _get_attr(obj: Any, name: str):
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def get_account_snapshot(api: Any, config: MT5ConnectionConfig) -> AccountSnapshot:
    if not isinstance(config, MT5ConnectionConfig):
        raise MT5ValidationError("config must be MT5ConnectionConfig.")

    info = _call(api, "account_info")
    if info is None:
        err = _last_error(api)
        raise MT5DataError(f"MT5 account_info returned None: last_error={err!r}")

    currency = _get_attr(info, "currency")
    server = _get_attr(info, "server")
    login = _get_attr(info, "login")
    company = _get_attr(info, "company")
    trade_mode = _get_attr(info, "trade_mode")
    margin_mode = _get_attr(info, "margin_mode")
    leverage = _get_attr(info, "leverage")

    if not isinstance(server, str) or not server.strip():
        raise MT5ValidationError("Account server is missing or invalid.")
    if not isinstance(currency, str) or not currency.strip():
        raise MT5ValidationError("Account currency is missing or invalid.")

    server_norm = server.strip()
    currency_norm = currency.strip().upper()

    if server_norm != config.expected_server:
        raise MT5ValidationError("Account server does not match expected server.")
    if currency_norm != config.expected_currency:
        raise MT5ValidationError(
            f"Account currency mismatch: expected {config.expected_currency}, got {currency_norm}."
        )

    if company is not None and not isinstance(company, str):
        company = str(company)
    if isinstance(company, str):
        company = company.strip() or None

    for name, value in ("trade_mode", trade_mode), ("margin_mode", margin_mode), ("leverage", leverage):
        if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
            raise MT5ValidationError(f"Account field {name} must be int or None.")

    return AccountSnapshot(
        login_masked=mask_login(login),
        server=server_norm,
        currency=currency_norm,
        company=company,
        trade_mode=trade_mode,
        margin_mode=margin_mode,
        leverage=leverage,
    )
