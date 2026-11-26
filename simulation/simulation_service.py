import math
from decimal import Decimal, ROUND_HALF_UP, localcontext

from config.instrument import EURUSD_SPEC, InstrumentSpec
from config.settings import INITIAL_BALANCE
from market.data_service import load_market_data
from portfolio.account_manager import create_account
from strategy.grid_strategy import (
    GridSettings,
    calculate_grid_levels,
    get_ohlc_touch_candidate,
    is_level_touched,
)
from execution.order_manager import (
    place_simulated_order,
    simulated_orders,
)
from backtesting.backtest_engine import (
    calculate_exit_prices,
    manage_position_exit,
)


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


def run_simulation(
    file_path: str,
    quantity: float | None = None,
    daily_loss: float = 0.0,
    initial_balance: float = INITIAL_BALANCE,
    instrument: InstrumentSpec = EURUSD_SPEC,
) -> dict:
    """Run the grid strategy against historical candle data."""

    # Validate inputs before processing market data.
    if quantity is not None:
        if not math.isfinite(quantity):
            raise ValueError("Quantity must be a finite number.")
        if quantity <= 0:
            raise ValueError("Quantity must be greater than zero.")

    if not math.isfinite(daily_loss):
        raise ValueError("Daily loss must be a finite number.")

    if daily_loss < 0:
        raise ValueError("Daily loss cannot be negative.")

    if not math.isfinite(initial_balance):
        raise ValueError("Initial balance must be a finite number.")

    if initial_balance <= 0:
        raise ValueError("Initial balance must be greater than zero.")

    # Load and validate the historical market data.
    data = load_market_data(file_path)

    if len(data) < 2:
        raise ValueError("At least two candles are required.")

    # Create a fresh simulated account.
    account = create_account(initial_balance)

    # Use the first candle's close as the grid reference.
    first_price = float(data.iloc[0]["close"])

    grid_settings = GridSettings(
        grid_spacing_pips=10,
        number_of_levels=3,
    )

    grid_levels = calculate_grid_levels(
        center_price=first_price,
        settings=grid_settings,
        instrument=instrument,
    )

    # Track only orders created during this simulation.
    starting_order_count = len(simulated_orders)

    signals_found = []
    exits_found = []

    # Preserve any daily loss that existed before this simulation.
    initial_daily_loss = daily_loss

    # Process each candle after the first using OHLC conservative touch rules.
    # For each candle: exits -> realized daily loss -> entry eligibility/candidate
    # evaluation (gap/direction/fresh-touch/single-candidate via strategy helpers,
    # then TP/SL uncertainty and same-candle re-entry guards) -> risk/occupancy
    # checked order submission.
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

        # Step 1: Process exits first using candle high/low.
        # Record normalized levels of positions closed during this candle so they
        # cannot be reopened in the same candle (same-candle re-entry protection).
        closed_levels_this_candle = set()
        for position in list(account.open_positions):
            if position.stop_loss_price is None:
                raise ValueError(
                    f"Position {position.position_id} has no stop-loss."
                )

            exit_prices = calculate_exit_prices(
                action=position.action,
                entry_price=position.entry_price,
                grid_spacing_pips=grid_settings.grid_spacing_pips,
                instrument=instrument,
            )

            exit_result = manage_position_exit(
                account=account,
                position_id=position.position_id,
                take_profit=exit_prices["take_profit"],
                stop_loss=position.stop_loss_price,
                candle_high=candle_high,
                candle_low=candle_low,
            )

            if exit_result is not None:
                closed_levels_this_candle.add(
                    _normalize_to_tick_decimal(position.entry_price, instrument)
                )
                exits_found.append({
                    **exit_result,
                    "time": candle_time,
                })

        # Step 2: Recalculate daily loss after position closures.
        realized_pnl = account.balance - initial_balance
        current_daily_loss = max(
            0.0,
            initial_daily_loss - realized_pnl,
        )

        # Steps 3-6: Strategy-level OHLC candidate selection.
        # Helpers enforce gap suppression, direction/ambiguity, fresh actionable
        # touch, and single-candidate suppression using previous/current candles.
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

        # Step 7: Suppress entry if candidate TP or SL is touched in this candle.
        exit_levels = calculate_exit_prices(
            action=candidate_action,
            entry_price=candidate_price,
            grid_spacing_pips=grid_settings.grid_spacing_pips,
            instrument=instrument,
        )
        if is_level_touched(
            candle_low,
            candle_high,
            exit_levels["take_profit"],
            instrument=instrument,
        ) or is_level_touched(
            candle_low,
            candle_high,
            exit_levels["stop_loss"],
            instrument=instrument,
        ):
            continue

        # Step 8: Do not reopen a level closed during this same candle.
        if candidate_level_n in closed_levels_this_candle:
            continue

        # Step 9: Submit candidate through existing risk/occupancy/order pipeline.
        signal_record = {
            "action": candidate_action,
            "price": candidate_price,
            "time": candle_time,
        }
        signals_found.append(signal_record)

        place_simulated_order(
            action=candidate_action,
            price=candidate_price,
            quantity=quantity,
            daily_loss=current_daily_loss,
            account=account,
            starting_balance=initial_balance,
            instrument=instrument,
            grid_spacing_pips=grid_settings.grid_spacing_pips,
        )

    # Include only orders created during this simulation.
    orders = simulated_orders[starting_order_count:]

    result = {
        "candles_processed": len(data),
        "grid_levels": grid_levels,
        "signals": signals_found,
        "orders": orders,
        "exits": exits_found,
        "account": account,
    }
    from analytics.performance import summarize_performance

    result["performance"] = summarize_performance(result)
    return result
