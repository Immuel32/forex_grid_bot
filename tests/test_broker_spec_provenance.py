from decimal import Decimal

import pytest

from brokers.mt5.errors import MT5ValidationError
from brokers.mt5.models import SymbolSnapshot
from brokers.mt5.provenance import (
    BrokerSpecHandoff,
    resolve_broker_spec_handoff,
    static_broker_spec_handoff,
    validated_snapshot_handoff,
)
from config.broker_spec import EURUSDm_EXNESS_STANDARD_SPEC


def make_snapshot(**overrides):
    data = dict(
        symbol="EURUSDm",
        visible=True,
        digits=5,
        point=Decimal("0.00001"),
        trade_tick_size=Decimal("0.00001"),
        trade_tick_value=Decimal("1.0"),
        contract_size=Decimal("100000"),
        volume_min=Decimal("0.01"),
        volume_max=Decimal("200"),
        volume_step=Decimal("0.01"),
        currency_margin="EUR",
        currency_profit="USD",
        trade_mode=4,
    )
    data.update(overrides)
    return SymbolSnapshot(**data)


def test_static_config_handoff_provenance():
    handoff = static_broker_spec_handoff(EURUSDm_EXNESS_STANDARD_SPEC)
    assert handoff.provenance == "static_config"
    assert handoff.broker_verified is False
    assert handoff.source == "unknown"
    assert handoff.spec == EURUSDm_EXNESS_STANDARD_SPEC


def test_validated_snapshot_handoff_provenance():
    handoff = validated_snapshot_handoff(make_snapshot(), base_currency="EUR", quote_currency="USD", source="mock")
    assert handoff.provenance == "validated_snapshot"
    assert handoff.broker_verified is False
    assert handoff.source == "mock"
    assert handoff.spec.symbol == "EURUSDm"


def test_invalid_snapshot_cannot_produce_validated_handoff():
    with pytest.raises(MT5ValidationError):
        validated_snapshot_handoff(make_snapshot(volume_step=Decimal("0")), base_currency="EUR", quote_currency="USD")


def test_missing_required_conversion_inputs_rejected():
    with pytest.raises(MT5ValidationError, match="base_currency is required"):
        validated_snapshot_handoff(make_snapshot(), base_currency="", quote_currency="USD")


def test_ordinary_direct_construction_is_rejected():
    with pytest.raises(MT5ValidationError, match="cannot be constructed directly"):
        BrokerSpecHandoff(spec=EURUSDm_EXNESS_STANDARD_SPEC, provenance="static_config")


def test_forged_validated_snapshot_provenance_is_rejected():
    with pytest.raises(MT5ValidationError, match="cannot be constructed directly"):
        BrokerSpecHandoff(
            spec=EURUSDm_EXNESS_STANDARD_SPEC,
            provenance="validated_snapshot",
            broker_verified=False,
            source="mock",
        )


def test_forged_mt5_live_source_is_rejected():
    with pytest.raises(MT5ValidationError):
        BrokerSpecHandoff(
            spec=EURUSDm_EXNESS_STANDARD_SPEC,
            provenance="validated_snapshot",
            broker_verified=False,
            source="mt5_live",
        )
    with pytest.raises(MT5ValidationError, match="mt5_live is not supported"):
        validated_snapshot_handoff(
            make_snapshot(),
            base_currency="EUR",
            quote_currency="USD",
            source="mt5_live",
        )


def test_broker_verified_remains_false_for_supported_paths():
    static = static_broker_spec_handoff(EURUSDm_EXNESS_STANDARD_SPEC)
    validated = validated_snapshot_handoff(make_snapshot(), base_currency="EUR", quote_currency="USD", source="mock")
    assert static.broker_verified is False
    assert validated.broker_verified is False


def test_arbitrary_unvalidated_snapshot_cannot_bypass_factory_type():
    with pytest.raises(MT5ValidationError, match="snapshot must be SymbolSnapshot"):
        validated_snapshot_handoff({"symbol": "EURUSDm"}, base_currency="EUR", quote_currency="USD")  # type: ignore[arg-type]


def test_resolve_handoff_rejects_conflicting_inputs():
    handoff = static_broker_spec_handoff(EURUSDm_EXNESS_STANDARD_SPEC)
    other = EURUSDm_EXNESS_STANDARD_SPEC.__class__(
        symbol="EURUSDm",
        contract_size=Decimal("100000"),
        volume_min=Decimal("0.01"),
        volume_max=Decimal("100"),
        volume_step=Decimal("0.01"),
        base_currency="EUR",
        quote_currency="USD",
        profit_currency="USD",
    )
    with pytest.raises(MT5ValidationError, match="Conflicting broker_spec and broker_spec_handoff"):
        resolve_broker_spec_handoff(broker_spec=other, broker_spec_handoff=handoff)

from datetime import datetime, timezone

import pandas as pd

from config.instrument import EURUSD_SPEC
from config.quantity import QuantityMode
from execution.order_manager import place_simulated_broker_order, simulated_broker_orders, simulated_orders
from portfolio.account_manager import create_account
from risk.monetary import MonetaryContext
from simulation.broker_simulation_service import run_broker_simulation


@pytest.fixture(autouse=True)
def clear_orders():
    simulated_orders.clear()
    simulated_broker_orders.clear()


def _market_df():
    return pd.DataFrame({
        "time": [datetime(2024, 1, 1, tzinfo=timezone.utc), datetime(2024, 1, 1, 0, 1, tzinfo=timezone.utc)],
        "open": [1.1000, 1.0990],
        "high": [1.1010, 1.1000],
        "low": [1.0990, 1.0980],
        "close": [1.1000, 1.0990],
        "volume": [100, 100],
    })


def test_existing_static_spec_broker_simulation_remains_functional_and_unlabeled(tmp_path, monkeypatch):
    import simulation.broker_simulation_service as svc

    monkeypatch.setattr(svc, "load_market_data", lambda path: _market_df())
    result = run_broker_simulation(
        file_path="ignored.csv",
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
        monetary_context=MonetaryContext(mode=QuantityMode.BROKER_LOTS_MT5, broker_spec=EURUSDm_EXNESS_STANDARD_SPEC),
        volume_lots=Decimal("0.01"),
        initial_balance=1000.0,
    )
    assert "broker_spec_provenance" not in result
    assert "broker_orders" in result
    assert isinstance(result["broker_orders"], list)


def test_broker_simulation_preserves_selected_provenance(tmp_path, monkeypatch):
    import simulation.broker_simulation_service as svc

    handoff = static_broker_spec_handoff(EURUSDm_EXNESS_STANDARD_SPEC)
    monkeypatch.setattr(svc, "load_market_data", lambda path: _market_df())
    result = run_broker_simulation(
        file_path="ignored.csv",
        broker_spec_handoff=handoff,
        monetary_context=MonetaryContext(mode=QuantityMode.BROKER_LOTS_MT5, broker_spec=EURUSDm_EXNESS_STANDARD_SPEC),
        volume_lots=Decimal("0.01"),
        initial_balance=1000.0,
    )
    assert result["broker_spec_provenance"]["provenance"] == "static_config"
    assert result["broker_spec_provenance"]["broker_verified"] is False
    for o in result["broker_orders"]:
        if o["status"] == "SIMULATED":
            assert o.get("broker_spec_provenance") == "static_config"


def test_broker_simulation_rejects_conflicting_spec_and_handoff(tmp_path, monkeypatch):
    import simulation.broker_simulation_service as svc

    handoff = static_broker_spec_handoff(EURUSDm_EXNESS_STANDARD_SPEC)
    other = EURUSDm_EXNESS_STANDARD_SPEC.__class__(
        symbol="EURUSDm", contract_size=Decimal("100000"), volume_min=Decimal("0.01"),
        volume_max=Decimal("100"), volume_step=Decimal("0.01"), base_currency="EUR", quote_currency="USD", profit_currency="USD",
    )
    monkeypatch.setattr(svc, "load_market_data", lambda path: _market_df())
    with pytest.raises(ValueError, match="Conflicting or invalid broker spec handoff inputs"):
        run_broker_simulation(file_path="ignored.csv", broker_spec=other, broker_spec_handoff=handoff)


def test_order_manager_preserves_selected_provenance_and_rejects_conflict_before_mutation():
    account = create_account(1000.0)
    handoff = static_broker_spec_handoff(EURUSDm_EXNESS_STANDARD_SPEC)
    order = place_simulated_broker_order(
        action="BUY",
        price=1.10000,
        account=account,
        broker_spec_handoff=handoff,
        volume_lots=Decimal("0.01"),
        instrument=EURUSD_SPEC,
        daily_loss=0.0,
        starting_balance=1000.0,
    )
    assert order["status"] == "SIMULATED"
    assert order["broker_spec_provenance"] == "static_config"
    assert order["broker_spec_broker_verified"] is False
    assert "broker_spec_source" in order

    other = EURUSDm_EXNESS_STANDARD_SPEC.__class__(
        symbol="EURUSDm", contract_size=Decimal("100000"), volume_min=Decimal("0.01"),
        volume_max=Decimal("100"), volume_step=Decimal("0.01"), base_currency="EUR", quote_currency="USD", profit_currency="USD",
    )
    clean_account = create_account(1000.0)
    before_balance = clean_account.balance
    before_open = list(clean_account.open_positions)
    before_closed = list(clean_account.closed_positions)
    before_next_id = clean_account.next_position_id
    before_orders = len(simulated_broker_orders)
    rejected = place_simulated_broker_order(
        action="BUY", price=1.10000, account=clean_account, broker_spec=other, broker_spec_handoff=handoff,
        volume_lots=Decimal("0.01"), instrument=EURUSD_SPEC,
        daily_loss=0.0,
        starting_balance=1000.0,
    )
    assert rejected["status"] == "REJECTED"
    assert rejected["rejection_reason"] == "invalid_broker_spec"
    assert clean_account.balance == before_balance
    assert clean_account.open_positions == before_open
    assert clean_account.closed_positions == before_closed
    assert clean_account.next_position_id == before_next_id
    assert len(simulated_broker_orders) == before_orders + 1  # only rejection record


def test_spec_only_order_call_does_not_add_provenance_metadata():
    account = create_account(1000.0)
    order = place_simulated_broker_order(
        action="BUY",
        price=1.10000,
        account=account,
        broker_spec=EURUSDm_EXNESS_STANDARD_SPEC,
        volume_lots=Decimal("0.01"),
        instrument=EURUSD_SPEC,
        daily_loss=0.0,
        starting_balance=1000.0,
    )
    assert order["status"] == "SIMULATED"
    assert "broker_spec_provenance" not in order
    assert "broker_spec_broker_verified" not in order
    assert "broker_spec_source" not in order
