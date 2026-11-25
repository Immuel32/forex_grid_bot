import math
from decimal import Decimal, localcontext

from config.broker_spec import (
    BrokerSymbolSpec,
    floor_volume_to_step,
    is_volume_above_maximum,
    is_volume_below_minimum,
    is_volume_on_step,
    validate_volume_finite_and_positive,
)
from config.commission import (
    CommissionModel,
    calculate_entry_commission,
    calculate_exit_commission,
)
from config.settings import INITIAL_BALANCE
from portfolio.account_manager import Position
from config.spread import SpreadModel
from risk.monetary import (
    MonetaryContext,
    QuantityMode,
    calculate_pnl_money,
    calculate_spread_aware_pnl_money,
    calculate_spread_aware_trade_risk_money,
    calculate_trade_risk_money,
    validate_monetary_context,
)
from risk.risk_manager import (
    calculate_max_daily_loss,
    calculate_max_trade_risk,
    calculate_max_total_open_risk,
    calculate_open_risk,
    calculate_remaining_daily_budget,
    validate_broker_position_quantity_state,
    validate_legacy_position_quantity_state,
)


def calculate_position_size(
    entry_price: float,
    stop_loss_price: float,
    account_balance: float,
    open_positions: list[Position] | None = None,
    daily_loss: float = 0.0,
    starting_balance: float = INITIAL_BALANCE,
) -> float:
    """
    Calculate the maximum quantity allowed by individual, combined open-risk,
    and remaining daily-risk limits.

    Daily-risk budget is based on starting_balance; per-trade and total
    open-risk limits are based on account_balance.

    This is a simplified simulation calculation, not a broker-ready
    forex lot-size calculation.
    """

    # Reject NaN and infinity before performing any calculations.
    inputs = {
        "Entry price": entry_price,
        "Stop-loss price": stop_loss_price,
        "Account balance": account_balance,
        "Daily loss": daily_loss,
        "Starting balance": starting_balance,
    }

    for name, value in inputs.items():
        if not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number.")

    # All core inputs must also be positive (daily loss can be zero).
    if entry_price <= 0:
        raise ValueError("Entry price must be greater than zero.")

    if stop_loss_price <= 0:
        raise ValueError("Stop-loss price must be greater than zero.")

    if account_balance <= 0:
        raise ValueError("Account balance must be greater than zero.")

    if daily_loss < 0:
        raise ValueError("Daily loss cannot be negative.")

    if starting_balance <= 0:
        raise ValueError("Starting balance must be greater than zero.")

    # The entry and stop-loss prices must be different.
    stop_distance = abs(entry_price - stop_loss_price)

    if stop_distance == 0:
        raise ValueError("Entry and stop-loss prices must be different.")

    positions = open_positions or []
    # Legacy sizing only understands base-unit positions. Reject broker-mode or
    # malformed positions before any quantity is interpreted.
    for position in positions:
        validate_legacy_position_quantity_state(position)

    individual_risk_limit = calculate_max_trade_risk(account_balance)
    total_risk_limit = calculate_max_total_open_risk(account_balance)
    current_open_risk = calculate_open_risk(positions)

    remaining_open_risk = total_risk_limit - current_open_risk
    remaining_daily_risk = calculate_remaining_daily_budget(
        realized_daily_loss=daily_loss,
        open_positions=positions,
        starting_balance=starting_balance,
    )

    permitted_risk = min(
        individual_risk_limit,
        remaining_open_risk,
        remaining_daily_risk,
    )

    # Do not recommend a positive quantity if no risk budget remains.
    if permitted_risk <= 0.0:
        return 0.0

    # Candidate quantity from permitted risk and stop distance.
    quantity = permitted_risk / stop_distance

    # Post-calculation check using the same floating-point risk calculation
    # used by calculate_trade_risk (abs(entry-stop)*quantity).
    for _ in range(10000):
        if quantity <= 0.0:
            return 0.0
        calculated_risk = abs(entry_price - stop_loss_price) * quantity
        if calculated_risk <= permitted_risk:
            return quantity
        quantity = math.nextafter(quantity, 0.0)

    return 0.0


def _to_money_decimal(value, field_name: str) -> Decimal:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a finite number.")
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{field_name} must be a finite number.")
        dec = Decimal(str(value))
    else:
        try:
            dec = Decimal(str(value))
        except Exception as exc:
            raise ValueError(f"{field_name} must be a finite number.") from exc
    if not dec.is_finite():
        raise ValueError(f"{field_name} must be a finite number.")
    return dec


def _validate_positive_money(value, field_name: str) -> Decimal:
    dec = _to_money_decimal(value, field_name)
    if dec <= 0:
        raise ValueError(f"{field_name} must be greater than zero.")
    return dec


def calculate_broker_open_risk_money(
    positions: list[Position],
    ctx: MonetaryContext,
) -> Decimal:
    """Calculate combined planned monetary risk for broker-lot open positions.

    Uses canonical Position.volume_lots. For positions carrying spread metadata
    (reference_entry_bid + spread_at_entry), risk is computed via
    calculate_spread_aware_trade_risk_money() using the position's own spread.
    For positions without spread metadata, preserves the existing broker
    open-risk calculation exactly.

    Rejects invalid/mixed/corrupted broker position state and missing stop-loss.
    """
    ctx = validate_monetary_context(ctx)
    if ctx.mode is not QuantityMode.BROKER_LOTS_MT5:
        raise ValueError("calculate_broker_open_risk_money requires BROKER_LOTS_MT5 mode.")

    total = Decimal("0")
    for position in positions:
        validate_broker_position_quantity_state(position)

        if position.stop_loss_price is None:
            raise ValueError(
                f"Position {position.position_id} has no recorded stop-loss."
            )

        reference_entry_bid = getattr(position, "reference_entry_bid", None)
        spread_at_entry = getattr(position, "spread_at_entry", None)
        has_spread_metadata = reference_entry_bid is not None and spread_at_entry is not None

        # Broker sizing/execution uses canonical volume_lots exclusively. The
        # float quantity mirror is compatibility-only and must never drive risk.
        if has_spread_metadata:
            total += calculate_spread_aware_trade_risk_money(
                action=position.action,
                entry_bid=reference_entry_bid,
                stop_bid=position.stop_loss_price,
                quantity=position.volume_lots,
                ctx=ctx,
                spread_model=SpreadModel(spread_at_entry),
            )
        else:
            total += calculate_trade_risk_money(
                entry_price=position.entry_price,
                stop_loss_price=position.stop_loss_price,
                quantity=position.volume_lots,
                ctx=ctx,
            )
    return total


def _calculate_open_risk_money_broker(
    positions: list[Position],
    ctx: MonetaryContext,
) -> Decimal:
    """Backward-compatible internal alias for broker open-risk calculation."""
    return calculate_broker_open_risk_money(positions, ctx)


def _validate_broker_remaining_stop_price(value, field_name: str) -> Decimal:
    dec = _to_money_decimal(value, field_name)
    if dec <= 0:
        raise ValueError(f"{field_name} must be greater than zero.")
    return dec


def calculate_broker_position_remaining_stop_exposure_money(
    position: Position,
    current_price,
    ctx: MonetaryContext,
) -> Decimal:
    """Calculate remaining stop-loss exposure for one broker position.

    The daily equity drawdown already captures losses between entry and the
    current market mark. Full entry-to-stop risk would double-count that loss.
    This helper returns only the additional adverse exposure from the current
    BID/reference mark to the stop-loss:

        remaining_exposure = max(Decimal("0"),
                                 gross_pnl_at_current_mark - gross_pnl_at_stop)

    Estimated exit commission is the same reserved amount at the current mark
    and at the stop, so it cancels from this difference. Entry/exit commission
    are therefore not deducted here and commission accounting is unchanged.

    Uses canonical volume_lots only. For spread-aware positions, BID reference
    prices and SpreadModel(spread_at_entry) are used with existing BUY/SELL
    effective-price conventions. Read-only; no position/account mutation.
    """
    if not isinstance(position, Position):
        raise ValueError("Open position must be a Position.")

    ctx = validate_monetary_context(ctx)
    if ctx.mode is not QuantityMode.BROKER_LOTS_MT5:
        raise ValueError(
            "calculate_broker_position_remaining_stop_exposure_money requires BROKER_LOTS_MT5 mode."
        )

    validate_broker_position_quantity_state(position)

    if position.stop_loss_price is None:
        raise ValueError(
            f"Position {position.position_id} has no recorded stop-loss."
        )

    mark_dec = _validate_broker_remaining_stop_price(current_price, "current_price")
    stop_dec = _validate_broker_remaining_stop_price(
        position.stop_loss_price, "Stop-loss price"
    )

    reference_entry_bid = getattr(position, "reference_entry_bid", None)
    spread_at_entry = getattr(position, "spread_at_entry", None)
    has_spread_metadata = reference_entry_bid is not None and spread_at_entry is not None

    # Enforce existing stop-direction validation before exposure calculation.
    # P&L helpers do not validate stop direction; spread-aware risk helper does.
    # No-spread trade-risk helper uses abs(distance), so enforce direction explicitly.
    action_norm = str(getattr(position, "action", "")).upper()
    if action_norm not in ("BUY", "SELL"):
        raise ValueError("Action must be BUY or SELL.")

    if has_spread_metadata:
        spread_model = SpreadModel(spread_at_entry)
        calculate_spread_aware_trade_risk_money(
            action=action_norm,
            entry_bid=reference_entry_bid,
            stop_bid=stop_dec,
            quantity=position.volume_lots,
            ctx=ctx,
            spread_model=spread_model,
        )
    else:
        entry_dec = _validate_broker_remaining_stop_price(position.entry_price, "Entry price")
        if action_norm == "BUY" and stop_dec >= entry_dec:
            raise ValueError("BUY stop_loss_price must be below entry_price.")
        if action_norm == "SELL" and stop_dec <= entry_dec:
            raise ValueError("SELL stop_loss_price must be above entry_price.")
        calculate_trade_risk_money(
            entry_price=entry_dec,
            stop_loss_price=stop_dec,
            quantity=position.volume_lots,
            ctx=ctx,
        )

    with localcontext() as decimal_ctx:
        decimal_ctx.prec = 28
        if has_spread_metadata:
            gross_at_mark = calculate_spread_aware_pnl_money(
                action=position.action,
                entry_bid=reference_entry_bid,
                exit_bid=mark_dec,
                quantity=position.volume_lots,
                ctx=ctx,
                spread_model=SpreadModel(spread_at_entry),
            )
            gross_at_stop = calculate_spread_aware_pnl_money(
                action=position.action,
                entry_bid=reference_entry_bid,
                exit_bid=stop_dec,
                quantity=position.volume_lots,
                ctx=ctx,
                spread_model=SpreadModel(spread_at_entry),
            )
        else:
            gross_at_mark = calculate_pnl_money(
                action=position.action,
                entry_price=position.entry_price,
                exit_price=mark_dec,
                quantity=position.volume_lots,
                ctx=ctx,
            )
            gross_at_stop = calculate_pnl_money(
                action=position.action,
                entry_price=position.entry_price,
                exit_price=stop_dec,
                quantity=position.volume_lots,
                ctx=ctx,
            )

        remaining = gross_at_mark - gross_at_stop
        if not remaining.is_finite():
            raise ValueError("Remaining stop exposure result must be finite.")
        if remaining <= 0:
            return Decimal("0")
        return remaining


def calculate_broker_remaining_stop_exposure_money(
    positions: list[Position],
    current_price,
    ctx: MonetaryContext,
) -> Decimal:
    """Calculate total remaining stop-loss exposure across broker positions.

    Sums per-position remaining stop exposure. A position whose current mark is
    beyond its stop contributes zero (clamped) and never reduces aggregate
    exposure. Read-only; does not mutate positions or account state.
    """
    ctx = validate_monetary_context(ctx)
    if ctx.mode is not QuantityMode.BROKER_LOTS_MT5:
        raise ValueError(
            "calculate_broker_remaining_stop_exposure_money requires BROKER_LOTS_MT5 mode."
        )
    if not isinstance(positions, list):
        raise ValueError("positions must be a list.")

    with localcontext() as decimal_ctx:
        decimal_ctx.prec = 28
        total = Decimal("0")
        for position in positions:
            total += calculate_broker_position_remaining_stop_exposure_money(
                position, current_price, ctx
            )

    if not total.is_finite() or total < 0:
        raise ValueError("Remaining stop exposure result must be finite and non-negative.")
    return total


def _validate_account_currency_code(account_currency: str | None) -> str:
    """Validate and normalize an explicit 3-letter account currency code."""
    if not isinstance(account_currency, str):
        raise ValueError("account_currency must be a 3-letter alphabetic currency code.")
    normalized = account_currency.strip().upper()
    if len(normalized) != 3 or not normalized.isascii() or not normalized.isalpha():
        raise ValueError("account_currency must be a 3-letter alphabetic currency code.")
    return normalized


def calculate_position_size_lots(
    entry_price: float | Decimal,
    stop_loss_price: float | Decimal,
    account_balance: float | Decimal,
    open_positions: list[Position] | None = None,
    daily_loss: float | Decimal = 0.0,
    starting_balance: float | Decimal = INITIAL_BALANCE,
    broker_spec: BrokerSymbolSpec | None = None,
    monetary_context: MonetaryContext | None = None,
    action: str | None = None,
    spread_model: SpreadModel | None = None,
    commission_model: CommissionModel | None = None,
    account_currency: str | None = None,
    remaining_daily_risk_budget: float | Decimal | None = None,
) -> Decimal:
    """Calculate the maximum broker lot size allowed by risk budgets.

    Returns a Decimal lot volume floored to broker volume_step. If no safe,
    executable volume is available (including below-minimum result), returns
    Decimal("0"). Never rounds up.

    For no-spread behavior, this preserves the existing calculation exactly.
    For spread-aware sizing, `entry_price` and `stop_loss_price` are interpreted
    as BID reference prices and candidate risk uses
    `calculate_spread_aware_trade_risk_money()`.

    Commission-aware sizing (Stage 3.4.3c.1, optional/backward-compatible):
    when commission_model is provided, candidate cost is
    price_risk(L) + entry_commission(L) + exit_commission(L) for lot size L.
    No commission model preserves existing behavior exactly. Zero-rate models
    have zero commission cost. For non-zero commission, account_currency must be
    explicitly supplied and match commission_model.currency; no FX conversion or
    symbol-profit-currency inference is performed.

    Optional remaining_daily_risk_budget (Stage 3.4.3d.4.1):
    when supplied, it is treated as the remaining daily risk available to the
    proposed trade. The old daily-loss/starting-balance daily-limit path is not
    applied to this supplied budget, and full current-open-risk is not
    subtracted again from it. Individual and remaining total-open-risk limits
    remain enforced.
    """
    if monetary_context is None:
        if broker_spec is None:
            raise ValueError("broker_spec or monetary_context is required.")
        monetary_context = MonetaryContext(
            mode=QuantityMode.BROKER_LOTS_MT5,
            broker_spec=broker_spec,
        )

    monetary_context = validate_monetary_context(monetary_context)
    if monetary_context.mode is not QuantityMode.BROKER_LOTS_MT5:
        raise ValueError("calculate_position_size_lots requires BROKER_LOTS_MT5 mode.")

    spec = monetary_context.broker_spec
    if spec is None or not isinstance(spec, BrokerSymbolSpec):
        raise ValueError("broker_spec must be a BrokerSymbolSpec.")

    entry_dec = _validate_positive_money(entry_price, "Entry price")
    stop_dec = _validate_positive_money(stop_loss_price, "Stop-loss price")
    account_dec = _validate_positive_money(account_balance, "Account balance")
    starting_dec = _validate_positive_money(starting_balance, "Starting balance")
    daily_loss_dec = _to_money_decimal(daily_loss, "Daily loss")
    if daily_loss_dec < 0:
        raise ValueError("Daily loss cannot be negative.")

    remaining_daily_risk_budget_dec = None
    if remaining_daily_risk_budget is not None:
        remaining_daily_risk_budget_dec = _to_money_decimal(
            remaining_daily_risk_budget, "remaining_daily_risk_budget"
        )
        if remaining_daily_risk_budget_dec < 0:
            raise ValueError("remaining_daily_risk_budget must be greater than or equal to zero.")

    if (action is None) != (spread_model is None):
        raise ValueError("action and spread_model must be supplied together for spread-aware sizing.")

    spread_aware = spread_model is not None
    action_norm = None
    if spread_aware:
        if not isinstance(spread_model, SpreadModel):
            raise ValueError("spread_model must be a SpreadModel.")
        if not isinstance(action, str):
            raise ValueError("Action must be BUY or SELL.")
        action_norm = action.upper()
        if action_norm not in ("BUY", "SELL"):
            raise ValueError("Action must be BUY or SELL.")

    stop_distance = abs(entry_dec - stop_dec)
    if stop_distance == 0:
        raise ValueError("Entry and stop-loss prices must be different.")

    commission_aware = False
    commission_cost_per_lot = Decimal("0")
    if commission_model is not None:
        if not isinstance(commission_model, CommissionModel):
            raise ValueError("commission_model must be a CommissionModel.")
        # Reconstruct/validate defensively (CommissionModel is immutable/frozen).
        commission_model = CommissionModel(
            rate=commission_model.rate,
            currency=commission_model.currency,
            basis=commission_model.basis,
        )
        if commission_model.rate > 0:
            normalized_account_currency = _validate_account_currency_code(account_currency)
            if commission_model.currency != normalized_account_currency:
                raise ValueError("commission currency must match account currency.")
            commission_aware = True
            with localcontext() as commission_ctx:
                commission_ctx.prec = 28
                commission_cost_per_lot = (
                    calculate_entry_commission(Decimal("1"), commission_model)
                    + calculate_exit_commission(Decimal("1"), commission_model)
                )
            if not commission_cost_per_lot.is_finite() or commission_cost_per_lot < 0:
                raise ValueError("commission cost must be a finite non-negative number.")
        else:
            # Zero-rate commission has no cost. Missing account currency is allowed.
            commission_cost_per_lot = Decimal("0")
            commission_aware = False

    positions = open_positions or []

    # Risk policy limits are monetary USD amounts derived from existing settings.
    individual_risk_limit = _validate_positive_money(
        calculate_max_trade_risk(float(account_dec)),
        "Individual risk limit",
    ) if calculate_max_trade_risk(float(account_dec)) > 0 else Decimal("0")
    total_risk_limit = _validate_positive_money(
        calculate_max_total_open_risk(float(account_dec)),
        "Total open risk limit",
    ) if calculate_max_total_open_risk(float(account_dec)) > 0 else Decimal("0")

    # Convert budget inputs through existing functions for policy consistency.
    individual_risk_limit = _to_money_decimal(
        calculate_max_trade_risk(float(account_dec)),
        "Individual risk limit",
    )
    total_risk_limit = _to_money_decimal(
        calculate_max_total_open_risk(float(account_dec)),
        "Total open risk limit",
    )
    max_daily_loss = _to_money_decimal(
        calculate_max_daily_loss(float(starting_dec)),
        "Maximum daily loss",
    )

    current_open_risk = calculate_broker_open_risk_money(positions, monetary_context)

    remaining_open_risk = total_risk_limit - current_open_risk
    if remaining_daily_risk_budget_dec is None:
        remaining_daily_risk = max_daily_loss - daily_loss_dec - current_open_risk
    else:
        remaining_daily_risk = remaining_daily_risk_budget_dec

    with localcontext() as ctx:
        ctx.prec = 28
        permitted_risk = min(individual_risk_limit, remaining_open_risk, remaining_daily_risk)
        if permitted_risk <= 0:
            return Decimal("0")

        if spread_aware:
            # Spread-aware sizing: risk per lot depends on effective side-aware prices.
            risk_per_lot = calculate_spread_aware_trade_risk_money(
                action=action_norm,
                entry_bid=entry_dec,
                stop_bid=stop_dec,
                quantity=Decimal("1"),
                ctx=monetary_context,
                spread_model=spread_model,
            )
        else:
            risk_per_lot = stop_distance * spec.contract_size
        if risk_per_lot <= 0:
            return Decimal("0")

        total_risk_per_lot = risk_per_lot + commission_cost_per_lot
        if total_risk_per_lot <= 0:
            return Decimal("0")

        raw_lots = permitted_risk / total_risk_per_lot
        floored_lots = floor_volume_to_step(raw_lots, spec)

    # Invalid/below-min floored result is a safe no-trade outcome.
    try:
        validate_volume_finite_and_positive(floored_lots)
    except ValueError:
        return Decimal("0")

    if is_volume_below_minimum(floored_lots, spec):
        return Decimal("0")

    # Cap at maximum volume.
    candidate = floored_lots
    if is_volume_above_maximum(candidate, spec):
        candidate = spec.volume_max

    # Step down until final monetary risk fits all budgets and volume is valid.
    for _ in range(100000):
        try:
            validate_volume_finite_and_positive(candidate)
        except ValueError:
            return Decimal("0")
        if is_volume_below_minimum(candidate, spec):
            return Decimal("0")
        if is_volume_above_maximum(candidate, spec):
            candidate = spec.volume_max
        if not is_volume_on_step(candidate, spec):
            candidate = floor_volume_to_step(candidate, spec)
            continue

        if spread_aware:
            trade_risk = calculate_spread_aware_trade_risk_money(
                action=action_norm,
                entry_bid=entry_dec,
                stop_bid=stop_dec,
                quantity=candidate,
                ctx=monetary_context,
                spread_model=spread_model,
            )
        else:
            trade_risk = calculate_trade_risk_money(
                entry_price=entry_dec,
                stop_loss_price=stop_dec,
                quantity=candidate,
                ctx=monetary_context,
            )

        if commission_aware:
            with localcontext() as commission_ctx:
                commission_ctx.prec = 28
                entry_commission = calculate_entry_commission(candidate, commission_model)
                exit_commission = calculate_exit_commission(candidate, commission_model)
                total_candidate_risk = trade_risk + entry_commission + exit_commission
        else:
            total_candidate_risk = trade_risk

        if (
            total_candidate_risk <= individual_risk_limit
            and (current_open_risk + total_candidate_risk) <= total_risk_limit
            and (
                total_candidate_risk <= remaining_daily_risk_budget_dec
                if remaining_daily_risk_budget_dec is not None
                else (daily_loss_dec + current_open_risk + total_candidate_risk) <= max_daily_loss
            )
        ):
            return candidate

        candidate = candidate - spec.volume_step

    return Decimal("0")
