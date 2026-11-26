from __future__ import annotations

import math
from decimal import Decimal, InvalidOperation, localcontext
from typing import Any, Mapping, Sequence


UNAVAILABLE_EQUITY_REASON = "equity history unavailable or insufficient"


def _to_decimal(value: Any, field_name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError(f"{field_name} must be a finite number.")
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise ValueError(f"{field_name} must be a finite number.") from exc
    if not dec.is_finite():
        raise ValueError(f"{field_name} must be a finite number.")
    return dec


def _decimal_or_none(value: Any, field_name: str) -> Decimal | None:
    if value is None:
        return None
    return _to_decimal(value, field_name)


def _money_str(value: Decimal | None) -> str | None:
    if value is None:
        return None
    return format(value, 'f')


def _to_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, Decimal):
        return float(value) if value.is_finite() else None
    return None


def _closed_trade_gross_pnl(trade: Mapping[str, Any]) -> Decimal | None:
    if not isinstance(trade, Mapping):
        raise ValueError("closed trade must be a mapping.")
    if "pnl_money" in trade and trade["pnl_money"] is not None:
        return _to_decimal(trade["pnl_money"], "pnl_money")
    if "pnl" in trade and trade["pnl"] is not None:
        return _to_decimal(trade["pnl"], "pnl")
    return None


def _closed_trade_commission(trade: Mapping[str, Any]) -> dict[str, Any]:
    entry_dec = _decimal_or_none(trade.get("entry_commission_money"), "entry_commission_money")
    exit_dec = _decimal_or_none(trade.get("exit_commission_money"), "exit_commission_money")
    total_dec = _decimal_or_none(trade.get("total_commission_money"), "total_commission_money")

    if entry_dec is not None and entry_dec < 0:
        raise ValueError("entry_commission_money must be non-negative.")
    if exit_dec is not None and exit_dec < 0:
        raise ValueError("exit_commission_money must be non-negative.")
    if total_dec is not None and total_dec < 0:
        raise ValueError("total_commission_money must be non-negative.")

    has_any = any(v is not None for v in (entry_dec, exit_dec, total_dec))
    derived_total = None
    status = "absent"
    if entry_dec is not None and exit_dec is not None:
        derived_total = entry_dec + exit_dec
        status = "complete_derived" if total_dec is None else "complete"
        if total_dec is not None and total_dec != derived_total:
            raise ValueError("total_commission_money does not match entry+exit commissions.")
    elif total_dec is not None:
        derived_total = total_dec
        status = "complete_total_only"
    elif has_any:
        status = "incomplete"
        derived_total = (entry_dec or Decimal("0")) + (exit_dec or Decimal("0"))

    return {
        "entry_commission_money": entry_dec,
        "exit_commission_money": exit_dec,
        "total_commission_money": derived_total,
        "reported_total_commission_money": total_dec,
        "status": status,
        "has_any": has_any,
        "has_complete": status in ("complete", "complete_derived", "complete_total_only"),
    }


def _closed_trade_net_pnl(trade: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(trade, Mapping):
        raise ValueError("closed trade must be a mapping.")
    gross = _closed_trade_gross_pnl(trade)
    comm = _closed_trade_commission(trade)
    explicit_net = _decimal_or_none(trade.get("net_pnl_money"), "net_pnl_money")
    if explicit_net is None:
        explicit_net = _decimal_or_none(trade.get("net_pnl"), "net_pnl")

    if explicit_net is not None:
        return {
            "net_pnl": explicit_net,
            "gross_pnl": gross,
            "status": "verified_net",
            "basis": "net_pnl_money/net_pnl",
            "commissions_complete": comm["has_complete"],
            "has_net": True,
            "legacy_unverified": False,
        }

    if gross is None:
        raise ValueError("closed trade is missing net/gross P&L.")

    if comm["has_complete"]:
        return {
            "net_pnl": gross - (comm["total_commission_money"] or Decimal("0")),
            "gross_pnl": gross,
            "status": "derived_from_gross_and_complete_commissions",
            "basis": "gross_minus_complete_commissions",
            "commissions_complete": True,
            "has_net": True,
            "legacy_unverified": False,
        }

    if not comm["has_any"] and "pnl" in trade and trade["pnl"] is not None and "pnl_money" not in trade:
        return {
            "net_pnl": gross,
            "gross_pnl": gross,
            "status": "legacy_gross_no_commission_model",
            "basis": "legacy_pnl_unverified_net",
            "commissions_complete": False,
            "has_net": True,
            "legacy_unverified": True,
        }

    return {
        "net_pnl": None,
        "gross_pnl": gross,
        "status": "unavailable_incomplete_commissions" if comm["has_any"] else "unavailable_no_net_or_commission_model",
        "basis": "unavailable",
        "commissions_complete": False,
        "has_net": False,
        "legacy_unverified": False,
    }


def _extract_closed_trades(simulation_result: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    if not isinstance(simulation_result, Mapping):
        raise ValueError("simulation_result must be a mapping.")
    account = simulation_result.get("account")
    if account is None:
        return []
    closed = getattr(account, "closed_positions", None)
    if closed is None and isinstance(account, Mapping):
        closed = account.get("closed_positions")
    if closed is None:
        return []
    if not isinstance(closed, Sequence) or isinstance(closed, (str, bytes, bytearray)):
        raise ValueError("closed_positions must be a sequence.")
    trades: list[Mapping[str, Any]] = []
    for trade in closed:
        if not isinstance(trade, Mapping):
            raise ValueError("closed trade must be a mapping.")
        trades.append(trade)
    return trades


def _safe_div(numerator: Decimal, denominator: Decimal) -> Decimal | None:
    if denominator == 0:
        return None
    with localcontext() as ctx:
        ctx.prec = 28
        return numerator / denominator


def calculate_trade_statistics(closed_trades: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    wins = losses = breakevens = 0
    gross_wins = gross_losses = gross_breakevens = 0
    net_basis_counts: dict[str, int] = {}
    net_classified = 0
    for trade in closed_trades:
        info = _closed_trade_net_pnl(trade)
        net_basis_counts[info["status"]] = net_basis_counts.get(info["status"], 0) + 1
        gross = info["gross_pnl"]
        if gross is not None:
            if gross > 0:
                gross_wins += 1
            elif gross < 0:
                gross_losses += 1
            else:
                gross_breakevens += 1
        net = info["net_pnl"]
        if net is not None:
            net_classified += 1
            if net > 0:
                wins += 1
            elif net < 0:
                losses += 1
            else:
                breakevens += 1
    total = len(closed_trades)
    win_rate = _safe_div(Decimal(wins), Decimal(net_classified)) if net_classified else None
    gross_win_rate = _safe_div(Decimal(gross_wins), Decimal(total)) if total else Decimal("0")
    return {
        "total_closed_trades": total,
        "winning_trades": wins,
        "losing_trades": losses,
        "breakeven_trades": breakevens,
        "win_rate": win_rate,
        "classification_basis": "net_realized_pnl" if net_classified == total and total > 0 else "net_when_available_mixed_or_unavailable",
        "net_classified_trades": net_classified,
        "gross_winning_trades": gross_wins,
        "gross_losing_trades": gross_losses,
        "gross_breakeven_trades": gross_breakevens,
        "gross_win_rate": gross_win_rate,
        "net_pnl_basis_counts": net_basis_counts,
    }


def calculate_profit_and_loss(closed_trades: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    gross_profit = Decimal("0")
    gross_loss = Decimal("0")
    gross_realized = Decimal("0")
    net_profit = Decimal("0")
    net_loss = Decimal("0")
    net_realized = Decimal("0")

    total_commissions = Decimal("0")
    entry_commissions = Decimal("0")
    exit_commissions = Decimal("0")
    commission_seen = False
    entry_seen = False
    exit_seen = False
    complete_commission_trades = 0
    incomplete_commission_trades = 0

    gross_available_trades = 0
    net_available_trades = 0
    legacy_unverified_trades = 0

    win_nets: list[Decimal] = []
    loss_nets: list[Decimal] = []

    for trade in closed_trades:
        info = _closed_trade_net_pnl(trade)
        gross = info["gross_pnl"]
        if gross is not None:
            gross_available_trades += 1
            gross_realized += gross
            if gross > 0:
                gross_profit += gross
            elif gross < 0:
                gross_loss += gross

        net = info["net_pnl"]
        if net is not None:
            net_available_trades += 1
            net_realized += net
            if net > 0:
                net_profit += net
                win_nets.append(net)
            elif net < 0:
                net_loss += net
                loss_nets.append(net)
        if info["legacy_unverified"]:
            legacy_unverified_trades += 1

        comm = _closed_trade_commission(trade)
        if comm["has_any"] or comm["has_complete"]:
            commission_seen = True
            total_commissions += comm["total_commission_money"] or Decimal("0")
            if comm["entry_commission_money"] is not None:
                entry_commissions += comm["entry_commission_money"]
                entry_seen = True
            if comm["exit_commission_money"] is not None:
                exit_commissions += comm["exit_commission_money"]
                exit_seen = True
            if comm["has_complete"]:
                complete_commission_trades += 1
            else:
                incomplete_commission_trades += 1

    total = len(closed_trades)
    commissions_complete = total == 0 or (commission_seen and incomplete_commission_trades == 0 and complete_commission_trades == total)
    if not commission_seen:
        commissions_complete = False
        # legacy/no-commission-model records are not "complete commissions"; they are absent/unverified.

    net_pnl_available = net_available_trades == total and total > 0
    net_pnl_fully_verified = net_pnl_available and legacy_unverified_trades == 0 and all(
        _closed_trade_net_pnl(t)["status"] in ("verified_net", "derived_from_gross_and_complete_commissions")
        for t in closed_trades
    )

    avg_win = _safe_div(sum(win_nets, Decimal("0")), Decimal(len(win_nets))) if win_nets else None
    avg_loss = _safe_div(sum(loss_nets, Decimal("0")), Decimal(len(loss_nets))) if loss_nets else None
    avg_trade = _safe_div(net_realized, Decimal(net_available_trades)) if net_available_trades else None

    if net_pnl_fully_verified:
        net_basis = "fully_verified"
    elif net_pnl_available and legacy_unverified_trades > 0 and legacy_unverified_trades == total:
        net_basis = "legacy_gross_no_recorded_commission_unverified_net"
    elif net_pnl_available and legacy_unverified_trades > 0:
        net_basis = "mixed_verified_and_legacy_unverified"
    elif net_available_trades > 0:
        net_basis = "partial_or_mixed"
    else:
        net_basis = "unavailable"

    return {
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
        "gross_realized_pnl": gross_realized,
        "net_profit": net_profit,
        "net_loss": net_loss,
        "net_realized_pnl": net_realized,
        "net_pnl_available": net_pnl_available,
        "net_pnl_fully_verified": net_pnl_fully_verified,
        "net_pnl_basis": net_basis,
        "total_commissions": total_commissions if commission_seen and incomplete_commission_trades == 0 else None,
        "total_commissions_status": "complete" if commission_seen and incomplete_commission_trades == 0 else ("incomplete" if commission_seen else "absent_or_unverified"),
        "entry_commissions": entry_commissions if entry_seen else None,
        "exit_commissions": exit_commissions if exit_seen else None,
        "commission_trades_complete": complete_commission_trades,
        "commission_trades_incomplete": incomplete_commission_trades,
        "commission_trades_seen": complete_commission_trades + incomplete_commission_trades,
        "commissions_complete": commissions_complete,
        "gross_trade_count": gross_available_trades,
        "net_trade_count": net_available_trades,
        "legacy_unverified_net_trade_count": legacy_unverified_trades,
        "average_winning_trade": avg_win,
        "average_losing_trade": avg_loss,
        "average_pnl_per_closed_trade": avg_trade,
    }


def _profit_factor_from_profit_loss(profit: Decimal, loss: Decimal) -> dict[str, Any]:
    profit = _to_decimal(profit, "profit")
    loss = _to_decimal(loss, "loss")
    if profit < 0:
        raise ValueError("profit must be non-negative.")
    if loss > 0:
        raise ValueError("loss must be non-positive.")
    denom = abs(loss)
    if denom == 0:
        if profit == 0:
            return {"value": None, "status": "undefined"}
        return {"value": None, "status": "unbounded"}
    with localcontext() as ctx:
        ctx.prec = 28
        return {"value": profit / denom, "status": "ok"}


def calculate_profit_factor(gross_profit: Decimal, gross_loss: Decimal) -> dict[str, Any]:
    """Backward-compatible gross profit factor from provided profit/loss inputs."""
    pf = _profit_factor_from_profit_loss(gross_profit, gross_loss)
    return {"profit_factor": pf["value"], "profit_factor_status": pf["status"]}


def calculate_profit_factors(pnl: Mapping[str, Any]) -> dict[str, Any]:
    gross_pf = _profit_factor_from_profit_loss(pnl.get("gross_profit", Decimal("0")), pnl.get("gross_loss", Decimal("0")))

    net_available = bool(pnl.get("net_pnl_available")) and int(pnl.get("net_trade_count", 0)) > 0
    net_verified = bool(pnl.get("net_pnl_fully_verified"))
    net_basis = pnl.get("net_pnl_basis")
    if net_available:
        net_pf = _profit_factor_from_profit_loss(pnl.get("net_profit", Decimal("0")), pnl.get("net_loss", Decimal("0")))
        net_status = net_pf["status"]
        if net_basis == "legacy_gross_no_recorded_commission_unverified_net":
            net_status = f"{net_status}_legacy_unverified_net"
        elif net_basis == "mixed_verified_and_legacy_unverified":
            net_status = f"{net_status}_mixed_net_basis"
        net_pf = {"value": net_pf["value"], "status": net_status}
    else:
        net_pf = {"value": None, "status": "unavailable"}

    # Backward-compatible `profit_factor` is retained as net-based alias when net is available.
    # It is explicitly labeled by profit_factor_basis; do not interpret as gross.
    if net_available:
        compat = net_pf
        compat_basis = "net_realized_pnl"
        compat_status = net_pf["status"]
    else:
        compat = gross_pf
        compat_basis = "gross_realized_pnl_fallback_net_unavailable"
        compat_status = gross_pf["status"]

    return {
        "gross_profit_factor": gross_pf["value"],
        "gross_profit_factor_status": gross_pf["status"],
        "net_profit_factor": net_pf["value"],
        "net_profit_factor_status": net_pf["status"],
        "profit_factor": compat["value"],
        "profit_factor_status": compat_status,
        "profit_factor_basis": compat_basis,
        "net_profit_factor_verified": net_verified,
    }


def calculate_expectancy(closed_trades: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    pnl = calculate_profit_and_loss(closed_trades)
    stats = calculate_trade_statistics(closed_trades)
    total = stats["total_closed_trades"]
    net_count = int(pnl.get("net_trade_count", 0))
    if total == 0 or net_count == 0:
        return {
            "expectancy_per_trade": None,
            "expectancy_status": "unavailable",
            "expectancy_basis": "net_realized_pnl",
            "expectancy_trade_count": net_count,
        }

    expectancy = pnl["average_pnl_per_closed_trade"]
    # Cross-check with net win-rate formula when averages exist and all trades are net-classified.
    if net_count == total and (pnl["average_winning_trade"] is not None or pnl["average_losing_trade"] is not None):
        win_rate = _safe_div(Decimal(stats["winning_trades"]), Decimal(total))
        loss_rate = _safe_div(Decimal(stats["losing_trades"]), Decimal(total))
        avg_win = pnl["average_winning_trade"] or Decimal("0")
        avg_loss = abs(pnl["average_losing_trade"] or Decimal("0"))
        with localcontext() as ctx:
            ctx.prec = 28
            alt = (win_rate * avg_win) - (loss_rate * avg_loss)
        if expectancy is not None and abs(expectancy - alt) > Decimal("0.0000001"):
            expectancy = expectancy

    status = "ok"
    basis = pnl.get("net_pnl_basis", "net_realized_pnl")
    if not pnl.get("net_pnl_available"):
        status = "partial_or_mixed"
    elif basis == "legacy_gross_no_recorded_commission_unverified_net":
        status = "ok_legacy_unverified_net"
    elif basis == "mixed_verified_and_legacy_unverified":
        status = "ok_mixed_net_basis"

    return {
        "expectancy_per_trade": expectancy,
        "expectancy_status": status,
        "expectancy_basis": "net_realized_pnl",
        "expectancy_trade_count": net_count,
        "net_pnl_basis": basis,
    }


def _extract_equity_history(simulation_result: Mapping[str, Any]) -> list[Decimal] | None:
    for key in ("equity_history", "equity_curve"):
        hist = simulation_result.get(key)
        if hist is None:
            continue
        if not isinstance(hist, Sequence) or isinstance(hist, (str, bytes, bytearray)):
            raise ValueError(f"{key} must be a sequence.")
        if len(hist) == 0:
            return None
        values: list[Decimal] = []
        for i, item in enumerate(hist):
            if isinstance(item, Mapping):
                if "equity" in item:
                    values.append(_to_decimal(item["equity"], "equity"))
                elif "balance" in item:
                    values.append(_to_decimal(item["balance"], "equity"))
                else:
                    raise ValueError("equity history item must contain equity or balance.")
            else:
                values.append(_to_decimal(item, f"{key}[{i}]"))
        return values

    account = simulation_result.get("account")
    if account is not None:
        hist = getattr(account, "equity_history", None)
        if hist is None and isinstance(account, Mapping):
            hist = account.get("equity_history")
        if hist is not None:
            if not isinstance(hist, Sequence) or isinstance(hist, (str, bytes, bytearray)):
                raise ValueError("equity_history must be a sequence.")
            if len(hist) == 0:
                return None
            values = []
            for i, item in enumerate(hist):
                if isinstance(item, Mapping) and "equity" in item:
                    values.append(_to_decimal(item["equity"], "equity"))
                elif isinstance(item, Mapping) and "balance" in item:
                    values.append(_to_decimal(item["balance"], "equity"))
                else:
                    values.append(_to_decimal(item, f"equity_history[{i}]"))
            return values
    return None


def calculate_drawdown(equity_history: Sequence[Decimal] | None) -> dict[str, Any]:
    if equity_history is None:
        return {
            "initial_equity": None,
            "final_equity": None,
            "highest_equity": None,
            "max_drawdown": None,
            "max_drawdown_percent": None,
            "drawdown_status": "unavailable",
            "drawdown_reason": UNAVAILABLE_EQUITY_REASON,
        }
    if len(equity_history) < 1:
        return {
            "initial_equity": None,
            "final_equity": None,
            "highest_equity": None,
            "max_drawdown": None,
            "max_drawdown_percent": None,
            "drawdown_status": "unavailable",
            "drawdown_reason": UNAVAILABLE_EQUITY_REASON,
        }

    peak = equity_history[0]
    max_dd = Decimal("0")
    max_dd_pct = Decimal("0")
    highest = equity_history[0]
    for eq in equity_history:
        if eq > peak:
            peak = eq
        if eq > highest:
            highest = eq
        dd = peak - eq
        if dd > max_dd:
            max_dd = dd
            if peak > 0:
                with localcontext() as ctx:
                    ctx.prec = 28
                    max_dd_pct = (dd / peak) * Decimal("100")
            else:
                max_dd_pct = Decimal("0")

    return {
        "initial_equity": equity_history[0],
        "final_equity": equity_history[-1],
        "highest_equity": highest,
        "max_drawdown": max_dd,
        "max_drawdown_percent": max_dd_pct,
        "drawdown_status": "ok",
        "drawdown_reason": None,
    }


def calculate_performance_metrics(simulation_result: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(simulation_result, Mapping):
        raise ValueError("simulation_result must be a mapping.")
    # Work on shallow copy of result metadata only; do not mutate input.
    closed_trades = list(_extract_closed_trades(simulation_result))
    stats = calculate_trade_statistics(closed_trades)
    pnl = calculate_profit_and_loss(closed_trades)
    pf = calculate_profit_factors(pnl)
    expectancy = calculate_expectancy(closed_trades)
    equity_history = _extract_equity_history(simulation_result)
    drawdown = calculate_drawdown(equity_history)

    basis_counts = stats.get("net_pnl_basis_counts", {})
    mixed_pnl_conventions = len([k for k, v in basis_counts.items() if v > 0]) > 1
    has_gross = any(_closed_trade_gross_pnl(t) is not None for t in closed_trades)
    has_net = any(_closed_trade_net_pnl(t)["has_net"] for t in closed_trades)

    return {
        "trade_statistics": stats,
        "profit_and_loss": pnl,
        "profit_factor": pf,
        "expectancy": expectancy,
        "drawdown": drawdown,
        "costs": {
            "entry_commissions": pnl["entry_commissions"],
            "exit_commissions": pnl["exit_commissions"],
            "total_commissions": pnl["total_commissions"],
            "total_commissions_status": pnl["total_commissions_status"],
            "commissions_complete": pnl["commissions_complete"],
            "commission_trades_complete": pnl["commission_trades_complete"],
            "commission_trades_incomplete": pnl["commission_trades_incomplete"],
            "included_in_net_performance": ["entry_commissions", "exit_commissions"] if pnl["net_pnl_fully_verified"] else [],
        },
        "metadata": {
            "closed_trade_count": stats["total_closed_trades"],
            "has_gross_pnl": has_gross,
            "has_net_pnl": has_net,
            "commissions_complete": pnl["commissions_complete"],
            "mixed_pnl_conventions": mixed_pnl_conventions,
            "net_pnl_basis": pnl["net_pnl_basis"],
            "profit_factor_basis": pf["profit_factor_basis"],
            "equity_drawdown_source": "equity_history" if equity_history is not None else "unavailable",
            "net_pnl_convention": "net uses net_pnl_money/net_pnl when present; else gross minus complete commissions; legacy pnl with no commission metadata is reported as legacy gross/no-recorded-commission unverified net; commissions are never subtracted twice",
        },
    }


def summarize_performance(simulation_result: Mapping[str, Any]) -> dict[str, Any]:
    """Public entry point: calculate performance metrics from a simulation result."""
    return calculate_performance_metrics(simulation_result)
