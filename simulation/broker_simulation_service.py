import math
from decimal import Decimal, ROUND_HALF_UP, localcontext

from config.broker_spec import BrokerSymbolSpec
from config.instrument import EURUSD_SPEC, InstrumentSpec
from config.quantity import QuantityMode
from config.settings import INITIAL_BALANCE
from config.spread import SpreadModel
from execution.order_manager import place_simulated_broker_order, simulated_broker_orders
from market.data_service import load_market_data
from portfolio.account_manager import create_account
from risk.monetary import MonetaryContext, validate_monetary_context
from strategy.grid_strategy import (
    GridSettings,
    calculate_grid_levels,
    get_ohlc_touch_candidate,
    is_level_touched,
)
from backtesting.backtest_engine import calculate_exit_prices, manage_broker_position_exit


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


def _validate_broker_simulation_inputs(
    *,
    volume_lots,
    daily_loss,
    initial_balance,
    broker_spec,
    monetary_context,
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

    return monetary_context, daily_loss_dec


def run_broker_simulation(
    file_path: str,
    broker_spec: BrokerSymbolSpec,
    monetary_context: MonetaryContext | None = None,
    volume_lots: Decimal | None = None,
    daily_loss: Decimal | float = 0.0,
    initial_balance: float = INITIAL_BALANCE,
    instrument: InstrumentSpec = EURUSD_SPEC,
    grid_settings: GridSettings | None = None,
    spread: Decimal | float | str | None = None,
) -> dict:
    """Run a broker-aware grid simulation for BROKER_LOTS_MT5 positions.

    Single-symbol, single-context simulation. Broker volume_lots is authoritative;
    no legacy quantity/PnL/order/close paths are used.

    `spread` is an optional fixed Decimal/price-unit spread (BID->ASK). When
    provided, execution and risk use spread-aware semantics while grid levels,
    signals, TP grid references, and SL triggers remain BID-based.
    """
    monetary_context, daily_loss_dec = _validate_broker_simulation_inputs(
        volume_lots=volume_lots,
        daily_loss=daily_loss,
        initial_balance=initial_balance,
        broker_spec=broker_spec,
        monetary_context=monetary_context,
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

    data = load_market_data(file_path)
    if len(data) < 2:
        raise ValueError("At least two candles are required.")

    account = create_account(initial_balance)

    first_price = float(data.iloc[0]["close"])
    grid_levels = calculate_grid_levels(
        center_price=first_price,
        settings=grid_settings,
        instrument=instrument,
    )

    starting_broker_order_count = len(simulated_broker_orders)
    signals_found = []
    exits_found = []
    current_daily_loss = max(Decimal("0"), daily_loss_dec)

    for index in range(1, len(data)):
        previous_row = data.iloc[index - 1]
        candle = data.iloc[index]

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
                current_daily_loss = max(Decimal("0"), current_daily_loss - exit_result["pnl_money"])

        # 2. Entry candidate generation using conservative OHLC model.
        candidate = get_ohlc_touch_candidate(
            previous_candle=previous_candle,
            current_candle=current_candle,
            grid_levels=grid_levels,
            instrument=instrument,
        )
        if candidate is None:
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
            continue

        if candidate_level_n in closed_levels_this_candle:
            continue

        # 4. Submit broker order.
        signals_found.append(
            {"action": candidate_action, "price": candidate_price, "time": candle_time}
        )
        order_kwargs = dict(
            action=candidate_action,
            price=candidate_price,
            account=account,
            broker_spec=broker_spec,
            volume_lots=volume_lots,
            daily_loss=current_daily_loss,
            starting_balance=initial_balance,
            instrument=instrument,
            grid_spacing_pips=grid_settings.grid_spacing_pips,
        )
        if spread_dec is not None:
            order_kwargs["spread_model"] = SpreadModel(spread_dec)
        place_simulated_broker_order(**order_kwargs)

    broker_orders = simulated_broker_orders[starting_broker_order_count:]
    return {
        "candles_processed": len(data),
        "grid_levels": grid_levels,
        "signals": signals_found,
        "broker_orders": broker_orders,
        "exits": exits_found,
        "account": account,
    }
