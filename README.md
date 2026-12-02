# Forex Grid Bot

## Overview
Forex Grid Bot is a Python project I built to explore grid-trading logic, risk controls, and broker-aware simulation design in a safe, testable way. It focuses on deterministic simulation and backend-style domain modeling rather than live trading.

The current `main.py` entry point is a small demo: it loads a sample EUR/USD CSV file and prints basic market analysis. The more advanced grid, execution, risk, and broker-aware simulation logic lives in the modules and is mainly exercised through pytest-style tests.

## Why I Built This
I wanted a project that pushed me beyond simple scripts into backend concerns I care about: input validation, state transitions, financial precision, risk limits, and testable business rules. A trading simulation was a useful domain for practicing those skills while keeping live execution disabled.

## Main Features
- **Simulation-first defaults**: `LIVE_TRADING_ENABLED = False` and `TRADING_MODE = "simulation"` (`config/settings.py`).
- **CSV market data validation**: OHLCV schema, value, timestamp, and candle-consistency checks before analysis or simulation (`market/data_service.py`).
- **Grid strategy logic**: Decimal/tick-normalized grid generation and conservative OHLC touch/candidate helpers (`strategy/grid_strategy.py`, `config/instrument.py`).
- **Legacy simulation path**: candle-by-candle simulation with exits before entries, TP/SL same-candle suppression, same-candle re-entry protection, and risk-aware order handling (`simulation/simulation_service.py`).
- **Broker-aware simulation path**: a separate broker-lot simulation with explicit broker spec/monetary context, optional spread and commission models, daily liquidation/risk budgeting, and structured diagnostics (`simulation/broker_simulation_service.py`, `simulation/errors.py`).
- **Risk and monetary controls**: daily/per-trade/total-open risk limits, position sizing, and Decimal-based monetary calculations (`risk/risk_manager.py`, `risk/position_sizer.py`, `risk/monetary.py`).
- **Read-only MT5 adapter primitives**: dependency-injected terminal/account/symbol/tick snapshot and validation code, with guards blocking trading operations (`brokers/mt5/`). This is adapter/validation code, not live trading execution.
- **Test suite**: pytest-style tests across strategy, execution, risk, monetary, spread/commission, simulation, MT5 adapter validation, and analytics (`tests/`).

## Architecture
```text
forex_grid_bot/
├── analytics/        # Performance/trade-stat summaries
├── backtesting/      # Exit pricing and exit trigger/management
├── brokers/mt5/      # Read-only MT5 adapter primitives and validation
├── config/           # Settings, instrument/broker specs, spread/commission models
├── data/             # Sample EUR/USD CSV
├── docs/adr/         # Architecture decision record(s)
├── execution/        # Legacy and broker-aware simulated order handling
├── market/           # CSV loading/validation and basic analysis
├── portfolio/        # Account/position state and lifecycle
├── risk/             # Risk rules, monetary math, sizing
├── simulation/       # Legacy/broker-aware simulation services and errors
├── strategy/         # Grid generation and OHLC candidate logic
├── tests/            # Pytest-style tests
└── main.py           # Basic market-analysis demo
```

**Key boundaries:**
- `config/settings.py` holds safety and risk defaults; live trading is disabled.
- `market/` validates and analyzes input data.
- `strategy/` generates grid/candidate signals; it does not place orders.
- `execution/`, `portfolio/`, `risk/`, and `backtesting/` handle simulated order, position, risk, and exit behavior.
- `simulation/` orchestrates legacy and broker-aware flows.
- `brokers/mt5/` provides read-only, dependency-injected MT5 data/validation primitives. It does not import the official MetaTrader5 package at module import time and blocks forbidden trading methods.

## Simulation Flows
- **Legacy simulation (`simulation/simulation_service.py`)**: loads CSV data, builds grid levels from the first candle close, processes candles sequentially, evaluates exits before entries, applies conservative OHLC candidate rules, suppresses TP/SL same-candle entries and same-candle re-entry on closed levels, then submits orders through risk/occupancy checks. It returns signals, orders, exits, account state, and performance.
- **Broker-aware simulation (`simulation/broker_simulation_service.py`)**: extends the simulation with an explicit `BrokerSymbolSpec` and `MonetaryContext`, optional fixed spread and commission models, broker lot sizing/risk checks, daily liquidation snapshot budgeting, and structured diagnostics/integrity validation. Legacy base-unit and broker-lot paths are kept separate.

Design assumptions and limitations for spread-aware execution are documented in `docs/adr/0001-stage-3.3-spread-aware-execution.md`.

## Risk Management
- Configured limits: `MAX_DAILY_LOSS_PERCENT`, `MAX_RISK_PER_TRADE_PERCENT`, and `MAX_TOTAL_OPEN_RISK_PERCENT` (`config/settings.py`).
- Risk checks and sizing enforce daily, per-trade, and total-open constraints (`risk/risk_manager.py`, `risk/position_sizer.py`).
- Exit evaluation is conservative: when take-profit and stop-loss are touched in the same candle, stop-loss is prioritized (`backtesting/backtest_engine.py`).
- Validation is intentionally fail-closed in many paths: invalid inputs or state raise errors or produce rejected/diagnostic outcomes.

These controls are part of a simulation project and are not evidence of safe or profitable live trading.

## Installation and Setup
This project includes a `pyproject.toml` for editable installation. No supported Python version is declared yet; verify compatibility in a clean environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

`pandas` is installed as a runtime dependency and `pytest` is included in the `dev` extra.

**Python version note:** No supported Python version is declared in-repo yet. The supported version should be established by running the test workflow in CI across candidate CPython versions, then documenting the verified result.

## Configuration
Key defaults in `config/settings.py`:

```python
SYMBOL = "EURUSD"
INITIAL_BALANCE = 10.00
MAX_DAILY_LOSS_PERCENT = 1.0
MAX_RISK_PER_TRADE_PERCENT = 0.5
MAX_TOTAL_OPEN_RISK_PERCENT = 1.0
LIVE_TRADING_ENABLED = False
TRADING_MODE = "simulation"
```

Relevant spec/model files:
- `config/instrument.py` - `InstrumentSpec` / `EURUSD_SPEC` for pip size, tick size, price digits, and normalization.
- `config/broker_spec.py` - `BrokerSymbolSpec` and `EURUSDm_EXNESS_STANDARD_SPEC`. The configuration includes explicitly defined Exness EURUSDm instrument parameters. Tick size and tick value are intentionally omitted because they have not been independently verified. This configuration does not establish a live broker connection.
- `config/spread.py` - fixed, configurable Decimal spread model; spread is a simulation parameter, not an actual Exness spread claim.
- `config/commission.py` - generic commission model/basis.

## Running the Demo
```bash
python main.py
```

This prints the configured symbol, balance, and mode; loads `data/eurusd_sample.csv`; and reports candle count, latest close, trend, and price change. It does not place live trades, connect to a broker account, or run the full simulation CLI.

## Running Tests
```bash
python -m pytest -q
```

## Current Limitations
- **No live trading**: live execution is not implemented or enabled.
- **No live broker connection claim**: MT5 code is read-only adapter/validation logic; no live broker connection is claimed or verified by this review.
- **No profitability claims**: no backtest profitability, live performance, or deployment results are claimed.
- **Limited CLI**: `main.py` is a basic analysis demo; simulation APIs are code-level.
- **Reproducibility gaps**: `pyproject.toml` provides dependency and installation metadata, but no supported Python version is declared yet, CI is not configured, and dependencies are not lock/constraint-pinned.
- **Model assumptions**: broker-aware spread execution uses documented assumptions (for example, BID OHLC interpretation and fixed configurable spread) with limitations described in the ADR.

## Future Improvements
- Add dependency lock/constraint files after clean-environment verification.
- Establish supported Python versions via CI matrix and document the verified result.
- Add a minimal CI workflow running `python -m pytest -q`.
- Add a small CLI for running legacy/broker-aware simulations with explicit parameters.
- Improve docs with example simulation outputs generated from code when verified.
