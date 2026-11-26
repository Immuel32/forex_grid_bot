import math
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP, localcontext

from config.broker_spec import BrokerSymbolSpec
from brokers.mt5.provenance import BrokerSpecHandoff, resolve_broker_spec_handoff
from config.commission import CommissionModel
from config.instrument import EURUSD_SPEC, InstrumentSpec
from config.quantity import QuantityMode
from config.settings import INITIAL_BALANCE, MAX_DAILY_LOSS_PERCENT
from config.spread import SpreadModel
from execution.order_manager import place_simulated_broker_order, simulated_broker_orders
from market.data_service import load_market_data
from simulation.errors import (
    BrokerSimulationAnalyticsError,
    BrokerSimulationError,
    BrokerSimulationResultIntegrityError,
)
from portfolio.account_manager import (
    Account,
    Position,
    _validate_account_balance_decimal,
    _validate_account_currency,
    calculate_broker_liquidation_equity_money,
    create_account,
)
from risk.monetary import MonetaryContext, QuantityMode as MonetaryQuantityMode, validate_monetary_context
from risk.position_sizer import calculate_broker_remaining_stop_exposure_money
from strategy.grid_strategy import (
    GridSettings,
    calculate_grid_levels,
    get_ohlc_touch_candidate,
    is_level_touched,
)
from backtesting.backtest_engine import calculate_exit_prices, manage_broker_position_exit


@dataclass(frozen=True)
class _DailyLiquidationSnapshotState:
    day_key: date
    day_start_equity: Decimal


class _BrokerSimulationDailyRiskError(ValueError):
    """Fail-closed daily-risk budget calculation error for new entries."""


def _normalize_to_tick_decimal(value, instrument: InstrumentSpec) -> Decimal:
    """Normalize a price to the instrument tick grid for deterministic comparisons."""
    if isinstance(value, Decimal):
        price_dec = value
    else:
        price_dec = Decimal(str(value))
    tick = instrument.tick_size
    quant = Decimal("1").scaleb(-instrument.price_digits)
    with localcontext() as ctx:
        ctx.prec = 28
        ctx.rounding = ROUND_HALF_UP
        ticks = (price_dec / tick).to_integral_value(rounding=ROUND_HALF_UP)
        normalized = (ticks * tick).quantize(quant, rounding=ROUND_HALF_UP)
    return normalized


def _validate_utc_candle_day_key(candle_time) -> date:
    if not isinstance(candle_time, datetime):
        raise ValueError("Candle time must be a UTC-aware datetime.")
    if candle_time.tzinfo is None or candle_time.utcoffset() != timezone.utc.utcoffset(None):
        raise ValueError("Candle time must be UTC-aware.")
    return candle_time.date()


def _validate_boundary_bid_open(value) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError("Candle open must be a finite positive number.")
    if isinstance(value, Decimal):
        dec = value
    else:
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("Candle open must be a finite positive number.")
        dec = Decimal(str(value))
    if not dec.is_finite() or dec <= 0:
        raise ValueError("Candle open must be a finite positive number.")
    return dec


def _calculate_daily_snapshot_liquidation_equity(
    account, boundary_bid_open, monetary_context: MonetaryContext
) -> Decimal:
    open_positions = getattr(account, "open_positions", None)
    if not isinstance(open_positions, list):
        raise ValueError("Account open_positions must be a list.")
    if len(open_positions) == 0:
        # No open positions: liquidation equity equals balance. Do not call the
        # broker liquidation helper because it requires an established
        # BROKER_LOTS_MT5 account mode, and the first snapshot may occur before
        # the first broker position is opened.
        return _validate_account_balance_decimal(account)

    equity = calculate_broker_liquidation_equity_money(
        account, boundary_bid_open, monetary_context
    )
    if not isinstance(equity, Decimal) or not equity.is_finite():
        raise ValueError("Liquidation equity result must be finite.")
    return equity


def _resolve_broker_entry_daily_risk_budget(
    *,
    account,
    boundary_bid_open,
    monetary_context: MonetaryContext,
    daily_snapshot: _DailyLiquidationSnapshotState,
) -> Decimal | None:
    """Compute remaining daily risk budget for new broker entries.

    Fail-closed: invalid snapshot/state/mark/metadata returns None and caller
    must block new entries for that candle. Does not mutate account state.
    Negative budgets are returned as computed Decimal and must be blocked by the
    caller (never passed to order manager APIs that reject negatives).
    Unexpected programming/internal errors propagate.
    """
    try:
        if not isinstance(daily_snapshot, _DailyLiquidationSnapshotState):
            raise _BrokerSimulationDailyRiskError("Invalid daily liquidation snapshot state.")
        if not isinstance(daily_snapshot.day_key, date):
            raise _BrokerSimulationDailyRiskError("Invalid daily liquidation snapshot day key.")
        if not isinstance(daily_snapshot.day_start_equity, Decimal) or not daily_snapshot.day_start_equity.is_finite():
            raise _BrokerSimulationDailyRiskError("Invalid daily liquidation snapshot equity.")

        boundary_bid_open_dec = _validate_boundary_bid_open(boundary_bid_open)
        monetary_context = validate_monetary_context(monetary_context)
        if monetary_context.mode is not MonetaryQuantityMode.BROKER_LOTS_MT5:
            raise _BrokerSimulationDailyRiskError("Broker simulation requires BROKER_LOTS_MT5 monetary context.")

        open_positions = getattr(account, "open_positions", None)
        if not isinstance(open_positions, list):
            raise _BrokerSimulationDailyRiskError("Account open_positions must be a list.")

        for position in open_positions:
            if getattr(position, "quantity_mode", None) is not QuantityMode.BROKER_LOTS_MT5:
                raise _BrokerSimulationDailyRiskError("Broker simulation requires BROKER_LOTS_MT5 positions only.")

        liquidation_equity = _calculate_daily_snapshot_liquidation_equity(
            account, boundary_bid_open_dec, monetary_context
        )
        if not isinstance(liquidation_equity, Decimal) or not liquidation_equity.is_finite():
            raise _BrokerSimulationDailyRiskError("Invalid liquidation equity.")

        with localcontext() as decimal_ctx:
            decimal_ctx.prec = 28
            day_start_equity = daily_snapshot.day_start_equity
            daily_drawdown = day_start_equity - liquidation_equity
            if not daily_drawdown.is_finite():
                raise _BrokerSimulationDailyRiskError("Invalid daily drawdown.")
            daily_drawdown = max(Decimal("0"), daily_drawdown)

            daily_loss_limit = (
                day_start_equity * Decimal(str(MAX_DAILY_LOSS_PERCENT)) / Decimal("100")
            )
            if not daily_loss_limit.is_finite() or daily_loss_limit < 0:
                raise _BrokerSimulationDailyRiskError("Invalid daily loss limit.")

            if len(open_positions) == 0:
                remaining_stop_exposure = Decimal("0")
            else:
                # Uses canonical volume_lots/BID reference semantics; validates stop
                # direction/metadata and fails closed on corrupted commission/position state.
                remaining_stop_exposure = calculate_broker_remaining_stop_exposure_money(
                    open_positions,
                    boundary_bid_open_dec,
                    monetary_context,
                )
            if not isinstance(remaining_stop_exposure, Decimal) or not remaining_stop_exposure.is_finite() or remaining_stop_exposure < 0:
                raise _BrokerSimulationDailyRiskError("Invalid remaining stop exposure.")

            remaining_daily_risk_budget = daily_loss_limit - daily_drawdown - remaining_stop_exposure
            if not remaining_daily_risk_budget.is_finite():
                raise _BrokerSimulationDailyRiskError("Invalid remaining daily risk budget.")
            return remaining_daily_risk_budget
    except (_BrokerSimulationDailyRiskError, ValueError, TypeError, ArithmeticError, InvalidOperation):
        # Fail-closed for new entries only on expected validation/data/corruption
        # or arithmetic-conversion issues. Do not silently fall back to the old
        # gross-realized daily-loss gate. Unexpected programming/internal errors
        # propagate so they are visible during development/verification.
        return None


def _validate_broker_simulation_inputs(
    *,
    volume_lots,
    daily_loss,
    initial_balance,
    broker_spec,
    monetary_context,
    commission_model,
    account_currency,
):
    if not isinstance(broker_spec, BrokerSymbolSpec):
        raise ValueError("broker_spec must be a BrokerSymbolSpec.")

    if monetary_context is None:
        monetary_context = MonetaryContext(
            mode=QuantityMode.BROKER_LOTS_MT5,
            broker_spec=broker_spec,
        )

    monetary_context = validate_monetary_context(monetary_context)
    if monetary_context.mode is not QuantityMode.BROKER_LOTS_MT5:
        raise ValueError("monetary_context must be BROKER_LOTS_MT5.")
    if monetary_context.broker_spec is not broker_spec:
        # Require same spec instance/value-equivalent contract? Use equality by fields
        # through explicit comparison to avoid mismatched symbol/spec context.
        if monetary_context.broker_spec != broker_spec:
            raise ValueError("monetary_context.broker_spec must match broker_spec.")

    if volume_lots is not None:
        if not isinstance(volume_lots, Decimal):
            raise ValueError("volume_lots must be a Decimal or None.")
        if not volume_lots.is_finite() or volume_lots <= 0:
            raise ValueError("volume_lots must be a finite Decimal greater than zero.")
        # Explicit volume must be broker-valid; no silent rounding.
        from config.broker_spec import (
            is_volume_above_maximum,
            is_volume_below_minimum,
            is_volume_on_step,
        )

        if is_volume_below_minimum(volume_lots, broker_spec):
            raise ValueError("volume_lots is below broker minimum.")
        if is_volume_above_maximum(volume_lots, broker_spec):
            raise ValueError("volume_lots is above broker maximum.")
        if not is_volume_on_step(volume_lots, broker_spec):
            raise ValueError("volume_lots is not aligned to broker volume_step.")

    if isinstance(daily_loss, bool) or not isinstance(daily_loss, (int, float, Decimal)):
        raise ValueError("Daily loss must be a finite number.")
    if isinstance(daily_loss, Decimal):
        daily_loss_dec = daily_loss
    else:
        if not math.isfinite(daily_loss):
            raise ValueError("Daily loss must be a finite number.")
        daily_loss_dec = Decimal(str(daily_loss))
    if not daily_loss_dec.is_finite():
        raise ValueError("Daily loss must be a finite number.")
    if daily_loss_dec < 0:
        raise ValueError("Daily loss cannot be negative.")

    if isinstance(initial_balance, bool) or not isinstance(initial_balance, (int, float)):
        raise ValueError("Initial balance must be a finite number.")
    if not math.isfinite(initial_balance):
        raise ValueError("Initial balance must be a finite number.")
    if initial_balance <= 0:
        raise ValueError("Initial balance must be greater than zero.")

    normalized_account_currency = _validate_account_currency(account_currency)

    validated_commission_model = None
    if commission_model is not None:
        if not isinstance(commission_model, CommissionModel):
            raise ValueError("commission_model must be a CommissionModel.")
        validated_commission_model = CommissionModel(
            rate=commission_model.rate,
            currency=commission_model.currency,
            basis=commission_model.basis,
        )
        if (
            normalized_account_currency is not None
            and validated_commission_model.currency != normalized_account_currency
        ):
            # Metadata consistency rule: mismatch never creates monetary cost, but
            # explicit account/currency metadata must be consistent before mutation.
            raise ValueError("commission currency must match account currency.")
        if (
            validated_commission_model.rate > 0
            and normalized_account_currency is None
        ):
            raise ValueError("account_currency is required for non-zero commission.")

    return monetary_context, daily_loss_dec, validated_commission_model, normalized_account_currency


def _is_successful_broker_order(order: object) -> bool:
    return isinstance(order, dict) and order.get("status") == "SIMULATED"


def _result_integrity_error(
    message: str,
    *,
    candles_processed: object,
    orders_recorded: object,
    exits_recorded: object,
    completed_result: object,
    original_error: Exception | None = None,
) -> BrokerSimulationResultIntegrityError:
    def _safe_int(value: object) -> int:
        return value if isinstance(value, int) and not isinstance(value, bool) else 0

    return BrokerSimulationResultIntegrityError(
        message,
        stage="result_validation",
        candles_processed=_safe_int(candles_processed),
        orders_recorded=_safe_int(orders_recorded),
        exits_recorded=_safe_int(exits_recorded),
        original_error=original_error,
        completed_result=completed_result,
    )


def _validate_broker_simulation_result(result: object) -> None:
    """Read-only structural/accounting-record validation for successful results.

    This validator must not mutate account/portfolio state, recalculate financial
    values, or call analytics/broker dependencies.
    """
    if not isinstance(result, dict):
        raise _result_integrity_error(
            "Broker simulation result must be a dict.",
            candles_processed=0,
            orders_recorded=0,
            exits_recorded=0,
            completed_result=result,
        )

    required_keys = (
        "candles_processed",
        "grid_levels",
        "signals",
        "broker_orders",
        "exits",
        "account",
    )
    missing = [key for key in required_keys if key not in result]
    if missing:
        raise _result_integrity_error(
            f"Broker simulation result missing required fields: {', '.join(missing)}.",
            candles_processed=result.get("candles_processed", 0),
            orders_recorded=0,
            exits_recorded=0,
            completed_result=result,
        )

    candles_processed = result.get("candles_processed")
    grid_levels = result.get("grid_levels")
    signals = result.get("signals")
    broker_orders = result.get("broker_orders")
    exits = result.get("exits")
    account = result.get("account")

    if not isinstance(candles_processed, int) or isinstance(candles_processed, bool) or candles_processed < 0:
        raise _result_integrity_error(
            "Broker simulation result candles_processed must be a non-negative int.",
            candles_processed=0,
            orders_recorded=0,
            exits_recorded=0,
            completed_result=result,
        )

    for name, value in (
        ("grid_levels", grid_levels),
        ("signals", signals),
        ("broker_orders", broker_orders),
        ("exits", exits),
    ):
        if not isinstance(value, list):
            raise _result_integrity_error(
                f"Broker simulation result {name} must be a list.",
                candles_processed=candles_processed,
                orders_recorded=0,
                exits_recorded=0,
                completed_result=result,
            )

    if not isinstance(account, Account):
        raise _result_integrity_error(
            "Broker simulation result account must be an Account.",
            candles_processed=candles_processed,
            orders_recorded=0,
            exits_recorded=0,
            completed_result=result,
        )

    open_positions = getattr(account, "open_positions", None)
    closed_positions = getattr(account, "closed_positions", None)
    if not isinstance(open_positions, list):
        raise _result_integrity_error(
            "Broker simulation account open_positions must be a list.",
            candles_processed=candles_processed,
            orders_recorded=0,
            exits_recorded=0,
            completed_result=result,
        )
    if not isinstance(closed_positions, list):
        raise _result_integrity_error(
            "Broker simulation account closed_positions must be a list.",
            candles_processed=candles_processed,
            orders_recorded=0,
            exits_recorded=0,
            completed_result=result,
        )

    simulated_orders: list[dict] = []
    for idx, order in enumerate(broker_orders):
        if not isinstance(order, dict):
            raise _result_integrity_error(
                f"Broker simulation broker_orders[{idx}] must be a dict.",
                candles_processed=candles_processed,
                orders_recorded=0,
                exits_recorded=len(exits),
                completed_result=result,
            )
        status = order.get("status")
        if not isinstance(status, str):
            raise _result_integrity_error(
                f"Broker simulation broker_orders[{idx}] status must be a str.",
                candles_processed=candles_processed,
                orders_recorded=0,
                exits_recorded=len(exits),
                completed_result=result,
            )
        if status == "SIMULATED":
            simulated_orders.append(order)

    orders_recorded = len(simulated_orders)
    exits_recorded = len(exits)

    simulated_position_ids: list[int] = []
    for idx, order in enumerate(simulated_orders):
        position_id = order.get("position_id")
        if not isinstance(position_id, int) or isinstance(position_id, bool):
            raise _result_integrity_error(
                f"SIMULATED broker_orders[{idx}] position_id must be an int.",
                candles_processed=candles_processed,
                orders_recorded=orders_recorded,
                exits_recorded=exits_recorded,
                completed_result=result,
            )
        simulated_position_ids.append(position_id)
    if len(set(simulated_position_ids)) != len(simulated_position_ids):
        raise _result_integrity_error(
            "SIMULATED broker orders contain duplicate position_id values.",
            candles_processed=candles_processed,
            orders_recorded=orders_recorded,
            exits_recorded=exits_recorded,
            completed_result=result,
        )

    open_position_ids: list[int] = []
    for idx, position in enumerate(open_positions):
        if not isinstance(position, Position):
            raise _result_integrity_error(
                f"Account open_positions[{idx}] must be a Position.",
                candles_processed=candles_processed,
                orders_recorded=orders_recorded,
                exits_recorded=exits_recorded,
                completed_result=result,
            )
        position_id = getattr(position, "position_id", None)
        if not isinstance(position_id, int) or isinstance(position_id, bool):
            raise _result_integrity_error(
                f"Account open_positions[{idx}] position_id must be an int.",
                candles_processed=candles_processed,
                orders_recorded=orders_recorded,
                exits_recorded=exits_recorded,
                completed_result=result,
            )
        if getattr(position, "quantity_mode", None) is not QuantityMode.BROKER_LOTS_MT5:
            raise _result_integrity_error(
                f"Account open_positions[{idx}] must be BROKER_LOTS_MT5.",
                candles_processed=candles_processed,
                orders_recorded=orders_recorded,
                exits_recorded=exits_recorded,
                completed_result=result,
            )
        open_position_ids.append(position_id)
    if len(set(open_position_ids)) != len(open_position_ids):
        raise _result_integrity_error(
            "Account open_positions contain duplicate position_id values.",
            candles_processed=candles_processed,
            orders_recorded=orders_recorded,
            exits_recorded=exits_recorded,
            completed_result=result,
        )

    closed_position_ids: list[int] = []
    for idx, record in enumerate(closed_positions):
        if not isinstance(record, dict):
            raise _result_integrity_error(
                f"Account closed_positions[{idx}] must be a dict.",
                candles_processed=candles_processed,
                orders_recorded=orders_recorded,
                exits_recorded=exits_recorded,
                completed_result=result,
            )
        position_id = record.get("position_id")
        if not isinstance(position_id, int) or isinstance(position_id, bool):
            raise _result_integrity_error(
                f"Account closed_positions[{idx}] position_id must be an int.",
                candles_processed=candles_processed,
                orders_recorded=orders_recorded,
                exits_recorded=exits_recorded,
                completed_result=result,
            )
        quantity_mode = record.get("quantity_mode")
        if quantity_mode != QuantityMode.BROKER_LOTS_MT5.value:
            raise _result_integrity_error(
                f"Account closed_positions[{idx}] quantity_mode must be BROKER_LOTS_MT5.",
                candles_processed=candles_processed,
                orders_recorded=orders_recorded,
                exits_recorded=exits_recorded,
                completed_result=result,
            )
        closed_position_ids.append(position_id)
    if len(set(closed_position_ids)) != len(closed_position_ids):
        raise _result_integrity_error(
            "Account closed_positions contain duplicate position_id values.",
            candles_processed=candles_processed,
            orders_recorded=orders_recorded,
            exits_recorded=exits_recorded,
            completed_result=result,
        )

    open_id_set = set(open_position_ids)
    closed_id_set = set(closed_position_ids)
    if open_id_set.intersection(closed_id_set):
        raise _result_integrity_error(
            "Account position_id appears in both open_positions and closed_positions.",
            candles_processed=candles_processed,
            orders_recorded=orders_recorded,
            exits_recorded=exits_recorded,
            completed_result=result,
        )

    exit_position_ids: list[int] = []
    for idx, exit_record in enumerate(exits):
        if not isinstance(exit_record, dict):
            raise _result_integrity_error(
                f"Broker simulation exits[{idx}] must be a dict.",
                candles_processed=candles_processed,
                orders_recorded=orders_recorded,
                exits_recorded=exits_recorded,
                completed_result=result,
            )
        position_id = exit_record.get("position_id")
        if not isinstance(position_id, int) or isinstance(position_id, bool):
            raise _result_integrity_error(
                f"Broker simulation exits[{idx}] position_id must be an int.",
                candles_processed=candles_processed,
                orders_recorded=orders_recorded,
                exits_recorded=exits_recorded,
                completed_result=result,
            )
        for field in ("exit_price", "reason", "pnl_money", "time"):
            if field not in exit_record:
                raise _result_integrity_error(
                    f"Broker simulation exits[{idx}] missing required field '{field}'.",
                    candles_processed=candles_processed,
                    orders_recorded=orders_recorded,
                    exits_recorded=exits_recorded,
                    completed_result=result,
                )
        exit_position_ids.append(position_id)
    if len(set(exit_position_ids)) != len(exit_position_ids):
        raise _result_integrity_error(
            "Broker simulation exits contain duplicate position_id values.",
            candles_processed=candles_processed,
            orders_recorded=orders_recorded,
            exits_recorded=exits_recorded,
            completed_result=result,
        )

    exit_id_set = set(exit_position_ids)
    unknown_exit_ids = exit_id_set.difference(closed_id_set)
    if unknown_exit_ids:
        raise _result_integrity_error(
            "Broker simulation exits reference position_id values not present in closed_positions.",
            candles_processed=candles_processed,
            orders_recorded=orders_recorded,
            exits_recorded=exits_recorded,
            completed_result=result,
        )

    if len(exits) != len(closed_positions):
        raise _result_integrity_error(
            "Broker simulation exits count does not match account closed_positions count.",
            candles_processed=candles_processed,
            orders_recorded=orders_recorded,
            exits_recorded=exits_recorded,
            completed_result=result,
        )

    closed_without_exit = closed_id_set.difference(exit_id_set)
    if closed_without_exit:
        raise _result_integrity_error(
            "Account closed_positions contain position_id values missing from exits.",
            candles_processed=candles_processed,
            orders_recorded=orders_recorded,
            exits_recorded=exits_recorded,
            completed_result=result,
        )

    simulated_id_set = set(simulated_position_ids)
    account_position_ids = open_id_set.union(closed_id_set)
    if account_position_ids != simulated_id_set:
        raise _result_integrity_error(
            "SIMULATED broker order position IDs do not match account open/closed position IDs.",
            candles_processed=candles_processed,
            orders_recorded=orders_recorded,
            exits_recorded=exits_recorded,
            completed_result=result,
        )

    if orders_recorded != len(open_positions) + len(closed_positions):
        raise _result_integrity_error(
            "Successful SIMULATED order count does not match account open+closed position count.",
            candles_processed=candles_processed,
            orders_recorded=orders_recorded,
            exits_recorded=exits_recorded,
            completed_result=result,
        )


def run_broker_simulation(
    file_path: str,
    broker_spec: BrokerSymbolSpec | None = None,
    monetary_context: MonetaryContext | None = None,
    volume_lots: Decimal | None = None,
    daily_loss: Decimal | float = 0.0,
    initial_balance: float = INITIAL_BALANCE,
    instrument: InstrumentSpec = EURUSD_SPEC,
    grid_settings: GridSettings | None = None,
    spread: Decimal | float | str | None = None,
    commission_model: CommissionModel | None = None,
    account_currency: str | None = None,
    broker_spec_handoff: BrokerSpecHandoff | None = None,
) -> dict:
    """Run a broker-aware grid simulation for BROKER_LOTS_MT5 positions.

    Single-symbol, single-context simulation. Broker volume_lots is authoritative;
    no legacy quantity/PnL/order/close paths are used.

    `spread` is an optional fixed Decimal/price-unit spread (BID->ASK). When
    provided, execution and risk use spread-aware semantics while grid levels,
    signals, TP grid references, and SL triggers remain BID-based.

    `commission_model` and `account_currency` are optional and backward-compatible.
    When supplied, they are validated and propagated through the real broker order
    lifecycle; non-zero commission requires explicit account currency and matching
    commission currency before any account/position mutation.

    Compatibility/semantics (Stage 3.4.3d.4.x):
    - `daily_loss` is accepted for API compatibility and input validation, but it
      does NOT drive the broker daily-risk entry gate. The gate uses the
      liquidation-equity/remaining-stop-exposure budget computed per candle.
    - `signals` contains detected strategy entry candidates that passed local
      candidate/protection checks; it is not a count of successfully submitted
      broker orders. Budget-gated or rejected candidates may appear in `signals`
      without a corresponding SIMULATED broker order.
    - Daily-risk budget is computed post-rollover, post-exit, pre-entry using the
      current candle BID open: DD=max(0, DS-LE), DL=DS*MAX_DAILY_LOSS_PERCENT/100,
      RSE=calculate_broker_remaining_stop_exposure_money(...),
      remaining_daily_risk_budget=DL-DD-RSE. Negative budgets block new entries;
      invalid expected runtime/data inputs fail closed for entries only.

    Failure containment: unexpected execution exceptions are wrapped in
    BrokerSimulationError with stage/diagnostics and exception chaining. Analytics
    failures raise BrokerSimulationAnalyticsError carrying the completed
    pre-analytics result. Failed runs are not transactional; run-local state may be
    partially mutated before the exception, but run-local order sink isolation
    prevents contamination of global broker order records.
    """
    stage = "input_validation"
    candles_processed = 0
    run_broker_orders: list[dict] = []
    signals_found: list[dict] = []
    exits_found: list[dict] = []
    account = None
    grid_levels = None

    def _successful_orders_count() -> int:
        return sum(1 for o in run_broker_orders if _is_successful_broker_order(o))

    def _wrap_unexpected(exc: Exception) -> BrokerSimulationError:
        successful_orders_recorded = _successful_orders_count()
        rejected_orders_recorded = sum(
            1 for o in run_broker_orders if isinstance(o, dict) and o.get("status") == "REJECTED"
        )
        partial_result = {
            "stage": stage,
            "candles_processed": candles_processed,
            "signals": signals_found,
            "broker_orders": run_broker_orders,
            "exits": exits_found,
            "account": account,
            "grid_levels": grid_levels,
            "successful_orders_recorded": successful_orders_recorded,
            "rejected_orders_recorded": rejected_orders_recorded,
        }
        return BrokerSimulationError(
            f"Broker simulation failed during {stage}: {exc}",
            stage=stage,
            candles_processed=candles_processed,
            orders_recorded=successful_orders_recorded,
            exits_recorded=len(exits_found),
            original_error=exc,
            partial_result=partial_result,
        )

    try:
        try:
            resolved_handoff = resolve_broker_spec_handoff(
                broker_spec=broker_spec,
                broker_spec_handoff=broker_spec_handoff,
            )
        except Exception as exc:
            # Preserve established validation contract for handoff/spec conflicts.
            raise ValueError("Conflicting or invalid broker spec handoff inputs.") from exc
        if resolved_handoff is not None:
            broker_spec = resolved_handoff.spec

        (
            monetary_context,
            daily_loss_dec,
            commission_model,
            normalized_account_currency,
        ) = _validate_broker_simulation_inputs(
            volume_lots=volume_lots,
            daily_loss=daily_loss,
            initial_balance=initial_balance,
            broker_spec=broker_spec,
            monetary_context=monetary_context,
            commission_model=commission_model,
            account_currency=account_currency,
        )

        if not isinstance(instrument, InstrumentSpec):
            raise ValueError("instrument must be an InstrumentSpec.")

        if grid_settings is None:
            grid_settings = GridSettings(grid_spacing_pips=10, number_of_levels=3)
        if not isinstance(grid_settings, GridSettings):
            raise ValueError("grid_settings must be a GridSettings.")

        spread_dec = None
        if spread is not None:
            if isinstance(spread, SpreadModel):
                spread_dec = spread.spread
            else:
                spread_dec = Decimal(str(spread))
            if not spread_dec.is_finite() or spread_dec < 0:
                raise ValueError("spread must be a finite non-negative number.")

        stage = "market_data"
        data = load_market_data(file_path)
        if len(data) < 2:
            raise ValueError("At least two candles are required.")

        stage = "account_creation"
        account = create_account(
            initial_balance,
            account_currency=normalized_account_currency,
        )

        stage = "grid_construction"
        first_price = float(data.iloc[0]["close"])
        grid_levels = calculate_grid_levels(
            center_price=first_price,
            settings=grid_settings,
            instrument=instrument,
        )

        # Legacy gross-realized daily-loss tracking is intentionally not used as the
        # broker simulation entry gate in Stage 3.4.3d.4.2. The new gate uses
        # liquidation-equity drawdown + remaining stop exposure budgets.
        stage = "daily_snapshot"
        first_row = data.iloc[0]
        first_day_key = _validate_utc_candle_day_key(first_row["time"])
        first_boundary_bid_open = _validate_boundary_bid_open(first_row["open"])
        daily_snapshot = _DailyLiquidationSnapshotState(
            day_key=first_day_key,
            day_start_equity=_calculate_daily_snapshot_liquidation_equity(
                account, first_boundary_bid_open, monetary_context
            ),
        )

        stage = "candle_processing"
        for index in range(1, len(data)):
            previous_row = data.iloc[index - 1]
            candle = data.iloc[index]

            candle_day_key = _validate_utc_candle_day_key(candle["time"])
            if candle_day_key != daily_snapshot.day_key:
                boundary_bid_open = _validate_boundary_bid_open(candle["open"])
                daily_snapshot = _DailyLiquidationSnapshotState(
                    day_key=candle_day_key,
                    day_start_equity=_calculate_daily_snapshot_liquidation_equity(
                        account, boundary_bid_open, monetary_context
                    ),
                )

            previous_candle = {
                "open": float(previous_row["open"]),
                "high": float(previous_row["high"]),
                "low": float(previous_row["low"]),
                "close": float(previous_row["close"]),
            }
            current_candle = {
                "open": float(candle["open"]),
                "high": float(candle["high"]),
                "low": float(candle["low"]),
                "close": float(candle["close"]),
            }
            candle_time = candle["time"].isoformat()
            candle_high = current_candle["high"]
            candle_low = current_candle["low"]

            # 1. Process exits before entries.
            stage = "position_exit"
            closed_levels_this_candle = set()
            for position in list(account.open_positions):
                if getattr(position, "quantity_mode", None) is not QuantityMode.BROKER_LOTS_MT5:
                    raise ValueError("Broker simulation requires BROKER_LOTS_MT5 positions only.")

                if position.stop_loss_price is None:
                    raise ValueError(f"Position {position.position_id} has no stop-loss.")

                # Spread-aware broker positions: grid TP/SL are BID-reference levels.
                # Use exact reference_entry_bid metadata to avoid rounded float entry fills.
                exit_ref_bid = getattr(position, "reference_entry_bid", None)
                if exit_ref_bid is None or getattr(position, "spread_at_entry", None) is None:
                    exit_ref_bid = position.entry_price
                exit_prices = calculate_exit_prices(
                    action=position.action,
                    entry_price=exit_ref_bid,
                    grid_spacing_pips=grid_settings.grid_spacing_pips,
                    instrument=instrument,
                )

                exit_result = manage_broker_position_exit(
                    account=account,
                    position_id=position.position_id,
                    take_profit=exit_prices["take_profit"],
                    candle_high=candle_high,
                    candle_low=candle_low,
                    ctx=monetary_context,
                    candle_open=current_candle["open"],
                )

                if exit_result is not None:
                    closed_ref_bid = getattr(position, "reference_entry_bid", None)
                    if closed_ref_bid is None or getattr(position, "spread_at_entry", None) is None:
                        closed_ref_bid = position.entry_price
                    closed_levels_this_candle.add(
                        _normalize_to_tick_decimal(closed_ref_bid, instrument)
                    )
                    exits_found.append({**exit_result, "time": candle_time})

            # 2. Entry candidate generation using conservative OHLC model.
            stage = "signal_generation"
            candidate = get_ohlc_touch_candidate(
                previous_candle=previous_candle,
                current_candle=current_candle,
                grid_levels=grid_levels,
                instrument=instrument,
            )
            if candidate is None:
                candles_processed = index
                stage = "candle_processing"
                continue

            candidate_price = candidate["price"]
            candidate_action = candidate["action"]
            candidate_level_n = _normalize_to_tick_decimal(candidate_price, instrument)

            # 3. Entry protections.
            # Spread-aware broker simulation: candidate price is BID grid reference.
            # No-spread path remains unchanged.
            entry_tp_ref = candidate_price
            exit_levels = calculate_exit_prices(
                action=candidate_action,
                entry_price=entry_tp_ref,
                grid_spacing_pips=grid_settings.grid_spacing_pips,
                instrument=instrument,
            )
            if is_level_touched(
                candle_low, candle_high, exit_levels["take_profit"], instrument=instrument
            ) or is_level_touched(
                candle_low, candle_high, exit_levels["stop_loss"], instrument=instrument
            ):
                candles_processed = index
                stage = "candle_processing"
                continue

            if candidate_level_n in closed_levels_this_candle:
                candles_processed = index
                stage = "candle_processing"
                continue

            # 4. Signal candidate before daily budget gate. Budget gate may block
            # submission (fail-closed) but must not prevent exit processing.
            signals_found.append(
                {"action": candidate_action, "price": candidate_price, "time": candle_time}
            )

            # 5. Stage 3.4.3d.4.2: daily liquidation-equity + remaining stop-exposure gate.
            # Uses current candle BID open (post-rollover, post-exit, pre-entry).
            # Do not use close; do not reuse old gross-realized daily-loss gate.
            stage = "daily_risk"
            boundary_bid_open_for_budget = _validate_boundary_bid_open(candle["open"])
            remaining_daily_risk_budget = _resolve_broker_entry_daily_risk_budget(
                account=account,
                boundary_bid_open=boundary_bid_open_for_budget,
                monetary_context=monetary_context,
                daily_snapshot=daily_snapshot,
            )
            if remaining_daily_risk_budget is None:
                candles_processed = index
                stage = "candle_processing"
                continue
            if remaining_daily_risk_budget < 0:
                # Negative budget blocks new entries safely. Do not pass negative to
                # order manager (its validator rejects negatives as invalid input).
                candles_processed = index
                stage = "candle_processing"
                continue

            # 6. Submit broker order.
            stage = "order_placement"
            order_kwargs = dict(
                action=candidate_action,
                price=candidate_price,
                account=account,
                broker_spec=broker_spec,
                volume_lots=volume_lots,
                daily_loss=Decimal("0"),
                starting_balance=initial_balance,
                instrument=instrument,
                grid_spacing_pips=grid_settings.grid_spacing_pips,
                remaining_daily_risk_budget=remaining_daily_risk_budget,
                order_sink=run_broker_orders,
            )
            if resolved_handoff is not None:
                order_kwargs["broker_spec_handoff"] = resolved_handoff
            if spread_dec is not None:
                order_kwargs["spread_model"] = SpreadModel(spread_dec)
            if commission_model is not None:
                order_kwargs["commission_model"] = commission_model
            if normalized_account_currency is not None:
                order_kwargs["account_currency"] = normalized_account_currency
            place_simulated_broker_order(**order_kwargs)
            candles_processed = index
            stage = "candle_processing"

        stage = "result_construction"
        broker_orders = run_broker_orders
        result = {
            "candles_processed": len(data),
            "grid_levels": grid_levels,
            "signals": signals_found,
            "broker_orders": broker_orders,
            "exits": exits_found,
            "account": account,
        }
        if resolved_handoff is not None:
            result["broker_spec_provenance"] = {
                "provenance": resolved_handoff.provenance,
                "broker_verified": resolved_handoff.broker_verified,
                "source": resolved_handoff.source,
            }

        stage = "result_validation"
        try:
            _validate_broker_simulation_result(result)
        except BrokerSimulationResultIntegrityError:
            raise
        except Exception as exc:
            raise BrokerSimulationResultIntegrityError(
                f"Broker simulation result validation failed: {exc}",
                stage="result_validation",
                candles_processed=len(data),
                orders_recorded=_successful_orders_count(),
                exits_recorded=len(exits_found),
                original_error=exc,
                completed_result=result,
            ) from exc

        stage = "analytics"
        from analytics.performance import summarize_performance

        try:
            result["performance"] = summarize_performance(result)
        except Exception as exc:
            raise BrokerSimulationAnalyticsError(
                f"Broker simulation analytics failed: {exc}",
                stage="analytics",
                candles_processed=len(data),
                orders_recorded=_successful_orders_count(),
                exits_recorded=len(exits_found),
                original_error=exc,
                completed_result=result,
            ) from exc

        return result
    except BrokerSimulationError:
        raise
    except (ValueError, TypeError) as exc:
        # Preserve established public preflight/validation contract, while wrapping
        # unexpected execution-time failures with structured diagnostics.
        if stage in {"input_validation", "market_data", "account_creation", "grid_construction", "daily_snapshot"}:
            raise
        raise _wrap_unexpected(exc) from exc
    except Exception as exc:
        raise _wrap_unexpected(exc) from exc
