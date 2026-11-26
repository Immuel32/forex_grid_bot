import math
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP, getcontext, localcontext
from itertools import count

from config.broker_spec import (
    BrokerSymbolSpec,
    is_volume_above_maximum,
    is_volume_below_minimum,
    is_volume_on_step,
    validate_volume_finite_and_positive,
)
from brokers.mt5.provenance import BrokerSpecHandoff, resolve_broker_spec_handoff
from config.commission import (
    CommissionModel,
    calculate_entry_commission,
    calculate_exit_commission,
)
from config.instrument import (
    EURUSD_SPEC,
    InstrumentSpec,
    is_price_on_tick,
    normalize_price,
    normalize_price_decimal,
)
from config.quantity import QuantityMode
from config.settings import INITIAL_BALANCE
from portfolio.account_manager import (
    Account,
    open_broker_position,
    open_position,
    validate_account_quantity_mode,
)
from config.spread import SpreadModel
from risk.monetary import (
    MonetaryContext,
    calculate_spread_aware_trade_risk_money,
    calculate_trade_risk_money,
    validate_monetary_context,
)
from risk.position_sizer import (
    calculate_broker_open_risk_money,
    calculate_position_size,
    calculate_position_size_lots,
)
from risk.risk_manager import (
    calculate_max_daily_loss,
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

# Store broker-aware simulated orders separately from legacy simulated orders.
simulated_broker_orders = []

# EUR/USD pip size. Ten pips equals 0.0010.
PIP_SIZE = 0.0001
GRID_SPACING_PIPS = 10

getcontext().prec = 50


def clear_simulated_broker_orders() -> None:
    """Clear broker-aware simulated orders for test isolation."""
    simulated_broker_orders.clear()


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _record_broker_order(
    *,
    action: str,
    price,
    volume_lots,
    stop_loss,
    status: str,
    position_id: int | None,
    rejection_reason: str | None = None,
    order_sink: list | None = None,
) -> dict:
    order = {
        "order_id": next(_order_id_counter),
        "quantity_mode": QuantityMode.BROKER_LOTS_MT5.value,
        "volume_lots": volume_lots,
        "action": action,
        "price": price,
        "stop_loss": stop_loss,
        "status": status,
        "position_id": position_id,
        "timestamp": _utc_timestamp(),
    }
    if rejection_reason is not None:
        order["rejection_reason"] = rejection_reason
    target = simulated_broker_orders if order_sink is None else order_sink
    target.append(order)
    return order


def _reject_broker_order(
    *,
    action: str,
    price,
    volume_lots,
    stop_loss,
    rejection_reason: str,
    order_sink: list | None = None,
) -> dict:
    return _record_broker_order(
        action=action,
        price=price,
        volume_lots=volume_lots,
        stop_loss=stop_loss,
        status="REJECTED",
        position_id=None,
        rejection_reason=rejection_reason,
        order_sink=order_sink,
    )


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


def _normalize_broker_action(action) -> str:
    if not isinstance(action, str):
        raise ValueError("Action must be BUY or SELL.")
    normalized = action.upper()
    if normalized not in ("BUY", "SELL"):
        raise ValueError("Action must be BUY or SELL.")
    return normalized


def _is_finite_number(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _validate_broker_volume_lots_explicit(volume_lots, broker_spec: BrokerSymbolSpec) -> Decimal:
    """Validate explicit broker volume without rounding/flooring."""
    if isinstance(volume_lots, bool) or not isinstance(volume_lots, (int, float, Decimal)):
        raise ValueError("volume_lots must be a finite number.")
    volume_dec = validate_volume_finite_and_positive(volume_lots)
    if is_volume_below_minimum(volume_dec, broker_spec):
        raise ValueError(
            f"volume_lots {volume_dec} is below broker minimum {broker_spec.volume_min}."
        )
    if is_volume_above_maximum(volume_dec, broker_spec):
        raise ValueError(
            f"volume_lots {volume_dec} is above broker maximum {broker_spec.volume_max}."
        )
    if not is_volume_on_step(volume_dec, broker_spec):
        raise ValueError(
            f"volume_lots {volume_dec} is not aligned to broker step {broker_spec.volume_step}."
        )
    return volume_dec


def place_simulated_broker_order(
    *,
    action,
    price,
    account,
    broker_spec=None,
    broker_spec_handoff: BrokerSpecHandoff | None = None,
    quantity_mode=QuantityMode.BROKER_LOTS_MT5,
    volume_lots=None,
    daily_loss=0.0,
    starting_balance=INITIAL_BALANCE,
    instrument: InstrumentSpec = EURUSD_SPEC,
    grid_spacing_pips: float = GRID_SPACING_PIPS,
    spread_model: SpreadModel | None = None,
    commission_model: CommissionModel | None = None,
    account_currency: str | None = None,
    remaining_daily_risk_budget: Decimal | float | int | None = None,
    order_sink: list | None = None,
) -> dict:
    """Validate a broker-aware simulated order request and create a broker record.

    Stage 3.3.3b.3: optional spread_model enables spread-aware execution plumbing.
    - No-spread behavior (spread_model=None) is preserved exactly.
    - Spread-aware BUY entry fill = bid_to_ask(reference BID); SELL fill remains BID.
    - Stop-loss remains BID reference trigger; grid occupancy remains BID-based.
    - Spread-derived off-tick ASK prices are rejected deterministically.

    Stage 8 additive provenance handoff:
    - broker_spec_handoff may carry BrokerSymbolSpec + provenance.
    - broker_spec remains accepted for compatibility.
    - Conflicting spec/handoff inputs are rejected. No silent fallback.
    """
    # Best-effort normalization for record fields.
    record_action = action.upper() if isinstance(action, str) else str(action)
    record_price = price
    record_volume = None
    record_stop_loss = None
    account_mode_before = getattr(account, "quantity_mode", None) if isinstance(account, Account) else None

    def reject(reason: str) -> dict:
        if isinstance(account, Account):
            # Stage 3.2b.3b.1 must not mutate account state.
            account.quantity_mode = account_mode_before
        return _reject_broker_order(
            action=record_action if record_action in ("BUY", "SELL") else "INVALID",
            price=record_price,
            volume_lots=record_volume,
            stop_loss=record_stop_loss,
            rejection_reason=reason,
            order_sink=order_sink,
        )

    try:
        normalized_action = _normalize_broker_action(action)
    except ValueError:
        return reject("invalid_action")
    record_action = normalized_action

    if not isinstance(account, Account):
        return reject("invalid_account_type")

    try:
        resolved_handoff = resolve_broker_spec_handoff(
            broker_spec=broker_spec,
            broker_spec_handoff=broker_spec_handoff,
        )
    except Exception:
        return reject("invalid_broker_spec")

    if resolved_handoff is not None:
        broker_spec = resolved_handoff.spec

    if not isinstance(broker_spec, BrokerSymbolSpec):
        return reject("invalid_broker_spec")

    if quantity_mode is not QuantityMode.BROKER_LOTS_MT5:
        return reject("invalid_quantity_mode")

    try:
        monetary_context = validate_monetary_context(
            MonetaryContext(mode=quantity_mode, broker_spec=broker_spec)
        )
    except ValueError:
        return reject("invalid_monetary_context")
    _ = monetary_context

    if not isinstance(instrument, InstrumentSpec):
        return reject("invalid_instrument")

    if not _is_finite_number(price):
        return reject("invalid_price")
    if price <= 0:
        return reject("invalid_price")

    try:
        if isinstance(daily_loss, bool) or not isinstance(daily_loss, (int, float, Decimal)):
            raise ValueError("invalid_daily_loss")
        if isinstance(daily_loss, Decimal):
            daily_loss_dec = daily_loss
        else:
            if not math.isfinite(daily_loss):
                raise ValueError("invalid_daily_loss")
            daily_loss_dec = Decimal(str(daily_loss))
        if not daily_loss_dec.is_finite() or daily_loss_dec < 0:
            raise ValueError("invalid_daily_loss")
    except Exception:
        return reject("invalid_daily_loss")

    if not _is_finite_number(starting_balance) or starting_balance <= 0:
        return reject("invalid_starting_balance")

    remaining_daily_risk_budget_dec = None
    if remaining_daily_risk_budget is not None:
        if isinstance(remaining_daily_risk_budget, bool) or not isinstance(
            remaining_daily_risk_budget, (int, float, Decimal)
        ):
            return reject("invalid_remaining_daily_risk_budget")
        if isinstance(remaining_daily_risk_budget, Decimal):
            remaining_daily_risk_budget_dec = remaining_daily_risk_budget
        else:
            if not math.isfinite(remaining_daily_risk_budget):
                return reject("invalid_remaining_daily_risk_budget")
            remaining_daily_risk_budget_dec = Decimal(str(remaining_daily_risk_budget))
        if (
            not remaining_daily_risk_budget_dec.is_finite()
            or remaining_daily_risk_budget_dec < 0
        ):
            return reject("invalid_remaining_daily_risk_budget")

    if not _is_finite_number(grid_spacing_pips) or grid_spacing_pips <= 0:
        return reject("invalid_grid_spacing")

    if spread_model is not None and not isinstance(spread_model, SpreadModel):
        return reject("invalid_spread_model")
    spread_aware = spread_model is not None
    spread_dec = spread_model.spread if spread_aware else None

    if commission_model is not None and not isinstance(commission_model, CommissionModel):
        return reject("invalid_commission_model")
    if account_currency is not None:
        if not isinstance(account_currency, str):
            return reject("invalid_account_currency")
        account_currency_norm = account_currency.strip().upper()
        if len(account_currency_norm) != 3 or not account_currency_norm.isascii() or not account_currency_norm.isalpha():
            return reject("invalid_account_currency")
    else:
        account_currency_norm = None

    commission_aware = False
    commission_currency_norm = None
    if commission_model is not None:
        try:
            commission_model = CommissionModel(
                rate=commission_model.rate,
                currency=commission_model.currency,
                basis=commission_model.basis,
            )
        except Exception:
            return reject("invalid_commission_model")
        commission_currency_norm = commission_model.currency
        if account_currency_norm is not None and commission_currency_norm != account_currency_norm:
            # Currency mismatch never creates monetary cost, but account/commission metadata
            # must be consistent. Reject before mutation for all rates.
            return reject("commission_currency_mismatch")
        if commission_model.rate > 0:
            if account_currency_norm is None:
                # Non-zero commission requires explicit account currency; do not infer
                # from broker symbol profit currency.
                return reject("missing_account_currency")
            commission_aware = True
        else:
            # Zero-rate commission has zero monetary cost. Missing account currency is allowed.
            commission_aware = False

    # Explicit volume is validated strictly and never rounded/floored.
    # volume_lots=None means automatic sizing requested (not performed in this stage).
    if volume_lots is not None:
        try:
            record_volume = _validate_broker_volume_lots_explicit(volume_lots, broker_spec)
        except ValueError:
            return reject("invalid_volume_lots")

    # Account-mode validation must happen before any broker execution decision.
    # validate_account_quantity_mode may establish mode for legacy-compatible
    # unset-mode accounts; reject() restores account.quantity_mode.
    try:
        account_mode = validate_account_quantity_mode(account)
    except ValueError as exc:
        rejection_reason = "invalid_account_mode"
        msg = str(exc)
        # Corrupted broker position/risk state should be classified consistently
        # as invalid_risk_state, while genuine account-mode/mixed-mode problems
        # remain invalid_account_mode.
        if "mixed position quantity modes" in msg:
            rejection_reason = "invalid_account_mode"
        elif "invalid quantity_mode" in msg:
            rejection_reason = "invalid_account_mode"
        elif account_mode_before is QuantityMode.BROKER_LOTS_MT5 or (
            account_mode_before is None
            and any(
                getattr(position, "quantity_mode", None) is QuantityMode.BROKER_LOTS_MT5
                for position in getattr(account, "open_positions", [])
            )
        ):
            rejection_reason = "invalid_risk_state"
        return reject(rejection_reason)
    if account_mode is QuantityMode.LEGACY_BASE_UNITS:
        return reject("legacy_account_mode")
    if account_mode is not None and account_mode is not QuantityMode.BROKER_LOTS_MT5:
        account.quantity_mode = account_mode_before
        return reject("invalid_account_mode")

    # Deterministic tick validation: reject off-tick entry prices.
    try:
        price_on_tick = is_price_on_tick(price, instrument)
    except Exception:
        return reject("invalid_price")
    if not price_on_tick:
        return reject("off_tick_price")

    reference_entry_bid_dec = _normalize_price_to_tick_decimal(price, instrument)

    if spread_aware and normalized_action == "BUY":
        try:
            execution_price_dec = spread_model.bid_to_ask(reference_entry_bid_dec)
        except Exception:
            return reject("invalid_spread_model")
        try:
            ask_on_tick = is_price_on_tick(execution_price_dec, instrument)
        except Exception:
            return reject("invalid_execution_price")
        if not ask_on_tick:
            return reject("off_tick_execution_price")
    else:
        # Keep canonical value equal to reference BID; separate object allows
        # defensive consistency checks to be exercised deterministically in tests.
        execution_price_dec = Decimal(reference_entry_bid_dec)

    # Stop-loss is an intentionally computed BID reference trigger. Normalize
    # using the existing ROUND_HALF_UP policy, then validate post-normalization.
    try:
        stop_distance_pips = Decimal(str(grid_spacing_pips)) * instrument.pip_size
        if normalized_action == "BUY":
            raw_stop_loss = reference_entry_bid_dec - stop_distance_pips
        else:
            raw_stop_loss = reference_entry_bid_dec + stop_distance_pips
        stop_loss_dec = normalize_price_decimal(raw_stop_loss, instrument)
    except Exception:
        return reject("invalid_stop_loss")

    if not stop_loss_dec.is_finite() or stop_loss_dec <= 0:
        return reject("invalid_stop_loss")
    try:
        stop_on_tick = is_price_on_tick(stop_loss_dec, instrument)
    except Exception:
        return reject("invalid_stop_loss")
    if not stop_on_tick:
        return reject("invalid_stop_loss")
    if normalized_action == "BUY" and stop_loss_dec >= reference_entry_bid_dec:
        return reject("invalid_stop_loss")
    if normalized_action == "SELL" and stop_loss_dec <= reference_entry_bid_dec:
        return reject("invalid_stop_loss")

    if spread_aware and normalized_action == "SELL":
        try:
            effective_stop_ask_dec = spread_model.bid_to_ask(stop_loss_dec)
            effective_stop_on_tick = is_price_on_tick(effective_stop_ask_dec, instrument)
        except Exception:
            return reject("invalid_stop_loss")
        if not effective_stop_on_tick:
            return reject("off_tick_execution_price")

    # Stage 3.3.4: final execution-price consistency validation before sizing/risk.
    # Use Decimal comparisons; never repair off-tick derived execution prices.
    if spread_aware:
        if spread_dec is None or not isinstance(spread_dec, Decimal) or not spread_dec.is_finite() or spread_dec < 0:
            return reject("invalid_spread_model")
        if spread_dec != spread_model.spread:
            return reject("invalid_spread_model")
        expected_entry = (
            spread_model.bid_to_ask(reference_entry_bid_dec)
            if normalized_action == "BUY"
            else reference_entry_bid_dec
        )
        if execution_price_dec != expected_entry:
            return reject("invalid_execution_price")
        # Metadata/spread-aware stop semantics are validated by the account boundary.
    else:
        if execution_price_dec != reference_entry_bid_dec:
            return reject("invalid_price")

    # Explicit float conversion boundary: public/storage/legacy helper interfaces.
    reference_entry_bid = float(reference_entry_bid_dec)
    execution_price = float(execution_price_dec)
    stop_loss_price = float(stop_loss_dec)
    record_price = execution_price
    record_stop_loss = stop_loss_price

    try:
        requested_level = reference_entry_bid_dec
        level_occupied = False
        for position in account.open_positions:
            pos_ref_bid = getattr(position, "reference_entry_bid", None)
            pos_spread = getattr(position, "spread_at_entry", None)
            if pos_ref_bid is not None and pos_spread is not None:
                level_price = _normalize_price_to_tick_decimal(pos_ref_bid, instrument)
            else:
                level_price = _normalize_price_to_tick_decimal(position.entry_price, instrument)
            if level_price == requested_level:
                level_occupied = True
                break
    except Exception:
        return reject("invalid_occupancy_state")
    if level_occupied:
        return reject("occupied_level")

    # Stage 3.2b.3b.3a/3.4.3c.2: automatic broker-lot sizing integration.
    # volume_lots=None requests sizing from calculate_position_size_lots().
    # Commission-aware sizing is passed through to the sizer; explicit volume
    # is validated below against the complete candidate cost.
    if volume_lots is None:
        try:
            with localcontext() as sizing_ctx:
                sizing_ctx.prec = 28
                sizing_kwargs = dict(
                    entry_price=reference_entry_bid_dec,
                    stop_loss_price=stop_loss_dec,
                    account_balance=account.balance,
                    open_positions=account.open_positions,
                    daily_loss=daily_loss_dec,
                    starting_balance=starting_balance,
                    monetary_context=monetary_context,
                )
                if spread_aware:
                    sizing_kwargs["action"] = normalized_action
                    sizing_kwargs["spread_model"] = spread_model
                if commission_model is not None:
                    sizing_kwargs["commission_model"] = commission_model
                    sizing_kwargs["account_currency"] = account_currency_norm
                if remaining_daily_risk_budget_dec is not None:
                    sizing_kwargs["remaining_daily_risk_budget"] = remaining_daily_risk_budget_dec
                sized_volume = calculate_position_size_lots(**sizing_kwargs)
        except (ValueError, TypeError):
            # Expected sizing/input/state validation failure from sizer or its
            # risk/monetary dependencies. Reject safely with no mutation.
            return reject("invalid_risk_state")
        except Exception:
            # Unexpected programming/runtime error: restore account mode and
            # propagate; do not misclassify as an ordinary risk rejection.
            if isinstance(account, Account):
                account.quantity_mode = account_mode_before
            raise

        try:
            record_volume = _validate_broker_volume_lots_explicit(sized_volume, broker_spec)
        except ValueError:
            # Zero, below-minimum, or invalid sizing result means no safe executable volume.
            return reject("no_executable_volume")

        # Keep account mode stable before final execution/mutation path below.
        if isinstance(account, Account):
            account.quantity_mode = account_mode_before

    # Risk budget calculations use Decimal and must not widen policy limits.
    with localcontext() as decimal_ctx:
        decimal_ctx.prec = 28
        try:
            individual_limit = Decimal(str(calculate_max_trade_risk(float(account.balance))))
            total_limit = Decimal(str(calculate_max_total_open_risk(float(account.balance))))
            daily_limit = Decimal(str(calculate_max_daily_loss(float(starting_balance))))
            if not individual_limit.is_finite() or individual_limit < 0:
                raise ValueError("invalid individual limit")
            if not total_limit.is_finite() or total_limit < 0:
                raise ValueError("invalid total limit")
            if not daily_limit.is_finite() or daily_limit < 0:
                raise ValueError("invalid daily limit")
        except Exception:
            return reject("invalid_risk_state")

        try:
            if spread_aware:
                proposed_price_risk = calculate_spread_aware_trade_risk_money(
                    action=normalized_action,
                    entry_bid=reference_entry_bid_dec,
                    stop_bid=stop_loss_dec,
                    quantity=record_volume,
                    ctx=monetary_context,
                    spread_model=spread_model,
                )
            else:
                proposed_price_risk = calculate_trade_risk_money(
                    execution_price_dec,
                    stop_loss_dec,
                    record_volume,
                    monetary_context,
                )
            current_open_risk = calculate_broker_open_risk_money(
                account.open_positions,
                monetary_context,
            )

            if commission_aware:
                entry_commission = calculate_entry_commission(record_volume, commission_model)
                exit_commission = calculate_exit_commission(record_volume, commission_model)
                proposed_total_risk = proposed_price_risk + entry_commission + exit_commission
            else:
                proposed_total_risk = proposed_price_risk
        except Exception:
            return reject("invalid_risk_state")

        if not proposed_price_risk.is_finite() or proposed_price_risk < 0:
            return reject("invalid_risk_state")
        if not current_open_risk.is_finite() or current_open_risk < 0:
            return reject("invalid_risk_state")
        if not proposed_total_risk.is_finite() or proposed_total_risk < 0:
            return reject("invalid_risk_state")

        # Commission-aware validation is pre-mutation only. Actual entry commission
        # deduction remains in open_broker_position's atomic account-opening path.
        if proposed_total_risk > individual_limit:
            return reject("per_trade_risk_exceeded")
        if (current_open_risk + proposed_total_risk) > total_limit:
            return reject("total_open_risk_exceeded")
        if remaining_daily_risk_budget_dec is not None:
            if proposed_total_risk > remaining_daily_risk_budget_dec:
                return reject("daily_loss_exceeded")
        elif (daily_loss_dec + current_open_risk + proposed_total_risk) > daily_limit:
            return reject("daily_loss_exceeded")

    # Risk-approved explicit request: open broker position, then record order.
    # Rollback assumptions (current open_broker_position contract):
    # - validates inputs before mutation
    # - mutates only account.open_positions.append(new_position),
    #   account.next_position_id += 1, and account.quantity_mode assignment
    # - does not mutate existing Position objects, closed_positions, or balance
    # Therefore a shallow snapshot of account fields and list objects is sufficient
    # to roll back a failed open/record step without deep-copying positions.
    snapshot = {
        "balance": account.balance,
        "next_position_id": account.next_position_id,
        "quantity_mode": account.quantity_mode,
        "open_positions": list(account.open_positions),
        "closed_positions": list(account.closed_positions),
    }

    def _rollback_account_to_snapshot() -> None:
        account.balance = snapshot["balance"]
        account.next_position_id = snapshot["next_position_id"]
        account.quantity_mode = account_mode_before
        account.open_positions = snapshot["open_positions"]
        account.closed_positions = snapshot["closed_positions"]

    try:
        open_kwargs = dict(
            account=account,
            action=normalized_action,
            entry_price=execution_price_dec,
            volume_lots=record_volume,
            stop_loss_price=stop_loss_price,
            broker_spec=broker_spec,
        )
        if spread_aware:
            open_kwargs["reference_entry_bid"] = reference_entry_bid_dec
            open_kwargs["spread_at_entry"] = spread_dec
        if commission_model is not None:
            open_kwargs["commission_model"] = commission_model
        if account_currency_norm is not None:
            open_kwargs["account_currency"] = account_currency_norm
        position = open_broker_position(**open_kwargs)
    except (ValueError, TypeError):
        _rollback_account_to_snapshot()
        return _reject_broker_order(
            action=normalized_action,
            price=execution_price,
            volume_lots=record_volume,
            stop_loss=stop_loss_price,
            rejection_reason="position_open_failed",
            order_sink=order_sink,
        )
    except Exception:
        # Unexpected error: rollback to prevent partial mutation, then propagate.
        _rollback_account_to_snapshot()
        raise

    try:
        order = _record_broker_order(
            action=normalized_action,
            price=execution_price,
            volume_lots=record_volume,
            stop_loss=stop_loss_price,
            status="SIMULATED",
            position_id=position.position_id,
            order_sink=order_sink,
        )
    except Exception:
        # Unexpected record-creation/insertion error after successful open:
        # rollback account state, then propagate. Do not leave an orphaned open
        # position or a partial successful execution.
        _rollback_account_to_snapshot()
        raise

    if resolved_handoff is not None:
        # Additive, non-breaking provenance metadata.
        order["broker_spec_provenance"] = resolved_handoff.provenance
        order["broker_spec_broker_verified"] = resolved_handoff.broker_verified
        order["broker_spec_source"] = resolved_handoff.source

    if order.get("volume_lots") != position.volume_lots:
        # Defensive consistency guard: internal inconsistency, not an expected
        # broker rejection. Roll back account and remove appended successful record
        # before propagating.
        _rollback_account_to_snapshot()
        target = simulated_broker_orders if order_sink is None else order_sink
        if target and target[-1] is order:
            target.pop()
        raise RuntimeError(
            "Broker order record volume_lots does not match opened position volume_lots."
        )

    return order
