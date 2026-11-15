import math

from config.instrument import EURUSD_SPEC, InstrumentSpec
from config.settings import INITIAL_BALANCE
from market.data_service import load_market_data
from portfolio.account_manager import create_account
from strategy.grid_strategy import (
    GridSettings,
    calculate_grid_levels,
    generate_grid_signals,
)
from execution.order_manager import (
    place_simulated_order,
    simulated_orders,
)
from backtesting.backtest_engine import (
    calculate_exit_prices,
    manage_position_exit,
)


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

    # Process each candle after the first.
    for index in range(1, len(data)):
        candle = data.iloc[index]

        candle_time = candle["time"].isoformat()
        candle_high = float(candle["high"])
        candle_low = float(candle["low"])

        # Step 1: Manage positions that existed before this candle.
        # Copy the list because closing a position modifies the original.
        for position in list(account.open_positions):

            if position.stop_loss_price is None:
                raise ValueError(
                    f"Position {position.position_id} has no stop-loss."
                )

            # Calculate the corresponding take-profit price.
            exit_prices = calculate_exit_prices(
                action=position.action,
                entry_price=position.entry_price,
                grid_spacing_pips=grid_settings.grid_spacing_pips,
                instrument=instrument,
            )

            # Use the position's recorded stop-loss.
            exit_result = manage_position_exit(
                account=account,
                position_id=position.position_id,
                take_profit=exit_prices["take_profit"],
                stop_loss=position.stop_loss_price,
                candle_high=candle_high,
                candle_low=candle_low,
            )

            if exit_result is not None:
                # Include the historical time and exit reason in the report.
                exits_found.append({
                    **exit_result,
                    "time": candle_time,
                })

        # Step 2: Recalculate daily loss after position closures.
        # Profits reduce the accumulated loss; losses increase it.
        realized_pnl = account.balance - initial_balance

        current_daily_loss = max(
            0.0,
            initial_daily_loss - realized_pnl,
        )

        # Step 3: Generate signals from consecutive closing prices.
        previous_price = float(data.iloc[index - 1]["close"])
        current_price = float(candle["close"])

        signals = generate_grid_signals(
            previous_price=previous_price,
            current_price=current_price,
            grid_levels=grid_levels,
        )

        # Step 4: Submit signals to the risk-checked order manager.
        for signal in signals:
            signal_record = {
                **signal,
                "time": candle_time,
            }

            signals_found.append(signal_record)

            place_simulated_order(
                action=signal["action"],
                price=signal["price"],
                quantity=quantity,
                daily_loss=current_daily_loss,
                account=account,
                starting_balance=initial_balance,
                instrument=instrument,
                grid_spacing_pips=grid_settings.grid_spacing_pips,
            )

    # Include only orders created during this simulation.
    orders = simulated_orders[starting_order_count:]

    return {
        "candles_processed": len(data),
        "grid_levels": grid_levels,
        "signals": signals_found,
        "orders": orders,
        "exits": exits_found,
        "account": account,
    }
