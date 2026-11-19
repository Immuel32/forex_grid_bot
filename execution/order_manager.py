import math
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP, getcontext, localcontext
from itertools import count

from config.instrument import EURUSD_SPEC, InstrumentSpec, is_price_on_tick, normalize_price
from config.settings import INITIAL_BALANCE
from portfolio.account_manager import Account, open_position
from risk.position_sizer import calculate_position_size
from risk.risk_manager import (
    can_open_trade,
    calculate_max_trade_risk,
    calculate_max_total_open_risk,
    calculate_open_risk,
    calculate_remaining_daily_budget,
)

# Generate a unique ID for each simulated order.
_order_id_counter = count(1)

# Store simulated orders while the program is running.
simulated_orders = []

# EUR/USD pip size. Ten pips equals 0.0010.
PIP_SIZE = 0.0001
GRID_SPACING_PIPS = 10

getcontext().prec = 50


def _normalize_price_to_tick_decimal(price, instrument: InstrumentSpec) -> Decimal:
    """Return a canonical tick-normalized price representation for comparisons/recording."""
    if isinstance(price, Decimal):
        price_dec = price
    else:
        price_dec = Decimal(str(price))

    tick = instrument.tick_size
    quant = Decimal("1").scaleb(-instrument.price_digits)
    with localcontext() as ctx:
        ctx.prec = 28
        ctx.rounding = ROUND_HALF_UP
        ticks = (price_dec / tick).to_integral_value(rounding=ROUND_HALF_UP)
        return (ticks * tick).quantize(quant, rounding=ROUND_HALF_UP)


def _fit_quantity_to_constraints(
    quantity: float,
    requested_quantity: float | None,
    entry_price: float,
    stop_loss_price: float,
    daily_loss: float,
    starting_balance: float,
    account_balance: float,
    open_positions,
) -> float:
    """Fit quantity down to satisfy explicit cap, nominal budgets, and approval."""
    if quantity <= 0.0:
        return 0.0

    stop_distance = abs(entry_price - stop_loss_price)
    if stop_distance <= 0.0:
        return 0.0

    stop_distance_dec = abs(Decimal(str(entry_price)) - Decimal(str(stop_loss_price)))
    if stop_distance_dec <= 0:
        return 0.0

    # Explicit quantity is a hard cap and must never be exceeded.
    if requested_quantity is not None:
        quantity = min(quantity, requested_quantity)

    # Use nominal budget-derived cap (Decimal precision) as a starting bound.
    try:
        remaining_daily = calculate_remaining_daily_budget(
            realized_daily_loss=daily_loss,
            open_positions=open_positions,
            starting_balance=starting_balance,
        )
        remaining_daily_dec = Decimal(str(remaining_daily))
        if remaining_daily_dec > 0:
            budget_cap_qty = float(remaining_daily_dec / stop_distance_dec)
            if math.isfinite(budget_cap_qty) and budget_cap_qty > 0:
                quantity = min(quantity, budget_cap_qty)
    except Exception:
        return 0.0

    if requested_quantity is not None:
        quantity = min(quantity, requested_quantity)

    for _ in range(10000):
        if quantity <= 0.0:
            return 0.0

        if requested_quantity is not None and quantity > requested_quantity:
            quantity = requested_quantity

        try:
            remaining_daily = calculate_remaining_daily_budget(
                realized_daily_loss=daily_loss,
                open_positions=open_positions,
                starting_balance=starting_balance,
            )
            individual_limit = calculate_max_trade_risk(account_balance)
            total_limit = calculate_max_total_open_risk(account_balance)
            current_open_risk = calculate_open_risk(open_positions)
            remaining_open = total_limit - current_open_risk
        except Exception:
            return 0.0

        permitted_risk = min(individual_limit, remaining_open, remaining_daily)
        if permitted_risk <= 0.0:
            return 0.0

        monetary_risk = abs(entry_price - stop_loss_price) * quantity

        # Float risk checks consistent with calculate_trade_risk.
        if monetary_risk > permitted_risk or monetary_risk > remaining_daily:
            quantity = math.nextafter(quantity, 0.0)
            continue

        if not can_open_trade(
            daily_loss=daily_loss,
            entry_price=entry_price,
            stop_loss_price=stop_loss_price,
            quantity=quantity,
            starting_balance=starting_balance,
            account_balance=account_balance,
            open_positions=open_positions,
        ):
            quantity = math.nextafter(quantity, 0.0)
            continue

        # Final guarantees before returning/opening (same quantity recorded/opened).
        if requested_quantity is not None and quantity > requested_quantity:
            quantity = math.nextafter(requested_quantity, 0.0)
            continue
        final_risk = abs(entry_price - stop_loss_price) * quantity
        if final_risk > permitted_risk or final_risk > remaining_daily:
            quantity = math.nextafter(quantity, 0.0)
            continue

        return quantity

    return 0.0


def place_simulated_order(
    action: str,
    price: float,
    quantity: float | None = None,
    daily_loss: float = 0.0,
    account: Account | None = None,
    starting_balance: float = INITIAL_BALANCE,
    instrument: InstrumentSpec = EURUSD_SPEC,
    grid_spacing_pips: float = GRID_SPACING_PIPS,
) -> dict:
    """Validate an order, check its risk, and simulate its execution."""

    if account is None:
        raise ValueError("Account is required.")

    action = action.upper()

    # Validate the proposed order before processing it.
    if action not in ("BUY", "SELL"):
        raise ValueError("Action must be BUY or SELL.")

    if not math.isfinite(price):
        raise ValueError("Order price must be a finite number.")

    if price <= 0:
        raise ValueError("Order price must be greater than zero.")

    requested_quantity = quantity
    if requested_quantity is not None:
        if not math.isfinite(requested_quantity):
            raise ValueError("Quantity must be a finite number.")
        if requested_quantity <= 0:
            raise ValueError("Quantity must be greater than zero.")

    if not math.isfinite(daily_loss):
        raise ValueError("Daily loss must be a finite number.")

    if daily_loss < 0:
        raise ValueError("Daily loss cannot be negative.")

    if not math.isfinite(starting_balance) or starting_balance <= 0:
        raise ValueError("Starting balance must be a finite number greater than zero.")

    if not math.isfinite(grid_spacing_pips) or grid_spacing_pips <= 0:
        raise ValueError("Grid spacing must be a finite number greater than zero.")

    # Determine canonical accepted execution price only for on-tick inputs.
    # Off-tick prices are rejected (no silent rounding to a different fill price).
    execution_price = price
    price_on_tick = is_price_on_tick(price, instrument)
    if price_on_tick:
        execution_price = float(_normalize_price_to_tick_decimal(price, instrument))

    # Calculate the stop-loss from the (accepted/canonical) execution price and grid spacing.
    stop_distance_pips = Decimal(str(grid_spacing_pips)) * instrument.pip_size
    price_dec = Decimal(str(execution_price))

    if action == "BUY":
        raw_stop_loss = price_dec - stop_distance_pips
    else:
        raw_stop_loss = price_dec + stop_distance_pips

    stop_loss_price = normalize_price(raw_stop_loss, instrument)

    if stop_loss_price <= 0:
        raise ValueError("Stop-loss price must be greater than zero.")

    # A grid level cannot open another position while one remains open at that level.
    # Use canonical instrument-aware tick-level identity for occupancy comparisons.
    level_occupied = False
    if price_on_tick:
        requested_level = _normalize_price_to_tick_decimal(execution_price, instrument)
        level_occupied = any(
            _normalize_price_to_tick_decimal(position.entry_price, instrument)
            == requested_level
            for position in account.open_positions
        )

    effective_quantity = requested_quantity if requested_quantity is not None else 0.0
    approved = False
    position_id = None

    if not price_on_tick:
        # Reject off-tick entry at the execution boundary before sizing/risk approval.
        # Preserve existing rejection recording semantics (requested price/quantity shape).
        effective_quantity = 0.0 if requested_quantity is None else requested_quantity
        approved = False
    elif level_occupied:
        # Preserve occupancy-first rejection before sizing/risk approval.
        effective_quantity = 0.0 if requested_quantity is None else requested_quantity
        approved = False
    else:
        safe_quantity = calculate_position_size(
            entry_price=execution_price,
            stop_loss_price=stop_loss_price,
            account_balance=account.balance,
            open_positions=account.open_positions,
            daily_loss=daily_loss,
            starting_balance=starting_balance,
        )

        if safe_quantity <= 0.0:
            effective_quantity = 0.0
            approved = False
        else:
            if requested_quantity is None:
                candidate_quantity = safe_quantity
            else:
                candidate_quantity = min(requested_quantity, safe_quantity)

            effective_quantity = _fit_quantity_to_constraints(
                quantity=candidate_quantity,
                requested_quantity=requested_quantity,
                entry_price=execution_price,
                stop_loss_price=stop_loss_price,
                daily_loss=daily_loss,
                starting_balance=starting_balance,
                account_balance=account.balance,
                open_positions=account.open_positions,
            )

            if effective_quantity <= 0.0:
                approved = False
            else:
                stop_distance = abs(execution_price - stop_loss_price)
                remaining_daily = calculate_remaining_daily_budget(
                    realized_daily_loss=daily_loss,
                    open_positions=account.open_positions,
                    starting_balance=starting_balance,
                )
                monetary_risk = stop_distance * effective_quantity
                if requested_quantity is not None and effective_quantity > requested_quantity:
                    approved = False
                elif monetary_risk > remaining_daily:
                    approved = False
                else:
                    approved = can_open_trade(
                        daily_loss=daily_loss,
                        entry_price=execution_price,
                        stop_loss_price=stop_loss_price,
                        quantity=effective_quantity,
                        starting_balance=starting_balance,
                        account_balance=account.balance,
                        open_positions=account.open_positions,
                    )

    if approved:
        # Create an open position in the simulated account using the accepted
        # canonical execution price (same as risk/order/stop-loss calculations).
        position = open_position(
            account=account,
            action=action,
            entry_price=execution_price,
            quantity=effective_quantity,
            stop_loss_price=stop_loss_price,
        )

        position_id = position.position_id

    # Record whether the order was accepted or rejected.
    # Accepted records store the canonical execution price; rejected records preserve
    # the requested price per existing contract (including off-tick rejections).
    recorded_price = execution_price if approved else price
    order = {
        "order_id": next(_order_id_counter),
        "action": action,
        "price": recorded_price,
        "quantity": effective_quantity,
        "stop_loss": stop_loss_price,
        "status": "SIMULATED" if approved else "REJECTED",
        "position_id": position_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    simulated_orders.append(order)

    return order
