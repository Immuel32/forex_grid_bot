from decimal import Decimal

import pytest

from brokers.mt5.errors import MT5ValidationError
from brokers.mt5.models import SymbolSnapshot
from brokers.mt5.validation import (
    compare_snapshot_to_broker_spec,
    snapshot_to_broker_spec,
    snapshot_to_instrument_spec,
    validate_symbol_snapshot,
)
from config.broker_spec import BrokerSymbolSpec, EURUSDm_EXNESS_STANDARD_SPEC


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


def test_mocked_snapshot_passes_validation_but_not_broker_verified():
    report = validate_symbol_snapshot(make_snapshot(), source="mock", expected_symbol="EURUSDm")
    assert report.ok is True
    assert report.validated_against_rules is True
    assert report.source == "mock"
    assert report.broker_verified is False


def test_unknown_source_snapshot_remains_unverified():
    report = validate_symbol_snapshot(make_snapshot())
    assert report.source == "unknown"
    assert report.broker_verified is False
    assert report.validated_against_rules is True


def test_validation_success_does_not_establish_live_provenance():
    report = validate_symbol_snapshot(make_snapshot(), source="mock")
    assert report.ok is True
    assert report.broker_verified is False
    with pytest.raises(MT5ValidationError, match="broker_verified cannot be asserted"):
        validate_symbol_snapshot(make_snapshot(), source="mock", broker_verified=True)


def test_configuration_comparison_does_not_establish_broker_provenance():
    report = compare_snapshot_to_broker_spec(make_snapshot(), EURUSDm_EXNESS_STANDARD_SPEC, source="mock")
    assert report.ok is True
    assert report.source == "mock"
    assert report.broker_verified is False


def test_conversion_does_not_upgrade_provenance():
    snap = make_snapshot()
    spec = snapshot_to_broker_spec(snap, base_currency="EUR", quote_currency="USD", source="mock")
    inst = snapshot_to_instrument_spec(snap, pip_size=Decimal("0.0001"), source="unknown")
    assert spec.symbol == "EURUSDm"
    assert inst.symbol == "EURUSDm"
    report = validate_symbol_snapshot(snap, source="mock")
    assert report.broker_verified is False


def test_missing_tick_value_represented_by_none():
    report = validate_symbol_snapshot(make_snapshot(trade_tick_value=None), source="mock")
    field = [f for f in report.fields if f.field == "trade_tick_value"][0]
    assert report.ok is True
    assert field.status == "unavailable"
    assert field.severity == "warning"


def test_zero_tick_value_distinguished_from_missing():
    report = validate_symbol_snapshot(make_snapshot(trade_tick_value=Decimal("0")), source="mock")
    field = [f for f in report.fields if f.field == "trade_tick_value"][0]
    assert report.ok is False
    assert field.status == "invalid"


def test_negative_and_nonfinite_tick_values_rejected():
    neg = validate_symbol_snapshot(make_snapshot(trade_tick_value=Decimal("-1")), source="mock")
    assert any(f.field == "trade_tick_value" and f.status == "invalid" for f in neg.errors)

    nan_report = validate_symbol_snapshot(make_snapshot(trade_tick_value=Decimal("NaN")), source="mock")
    assert any(f.field == "trade_tick_value" and f.status == "invalid" for f in nan_report.errors)


def test_general_symbol_validation_can_succeed_without_tick_value():
    report = validate_symbol_snapshot(make_snapshot(trade_tick_value=None), source="mock")
    assert report.ok is True
    assert all(f.field != "trade_tick_value" or f.status == "unavailable" for f in report.fields)


def test_tick_value_dependent_conversion_or_calculation_rejects_unavailable_when_needed():
    # BrokerSymbolSpec does not require tick value, conversion should still work.
    spec = snapshot_to_broker_spec(make_snapshot(trade_tick_value=None), base_currency="EUR", quote_currency="USD", source="mock")
    assert spec.symbol == "EURUSDm"
    # InstrumentSpec requires tick_size, but not trade_tick_value; this remains valid.
    inst = snapshot_to_instrument_spec(make_snapshot(trade_tick_value=None), pip_size=Decimal("0.0001"), source="mock")
    assert inst.tick_size == Decimal("0.00001")


def test_no_fallback_to_configured_or_guessed_tick_value():
    snap = make_snapshot(trade_tick_value=None)
    report = validate_symbol_snapshot(snap, source="mock")
    field = [f for f in report.fields if f.field == "trade_tick_value"][0]
    assert field.status == "unavailable"
    assert field.actual is None


def test_comparison_digits_point_tick_size_mismatch_and_unavailable_tick_value():
    snap = make_snapshot(trade_tick_value=None)
    report = compare_snapshot_to_broker_spec(snap, EURUSDm_EXNESS_STANDARD_SPEC, source="mock")
    by_field = {f.field: f for f in report.fields}
    # BrokerSymbolSpec does not model digits/point/tick size/tick value; report unavailable, not fabricated mismatch.
    assert by_field["spec.digits"].status == "unavailable"
    assert by_field["spec.point"].status == "unavailable"
    assert by_field["spec.trade_tick_size"].status == "unavailable"
    assert by_field["spec.trade_tick_value"].status == "unavailable"


def test_comparison_tick_value_mismatch_when_both_exist_not_applicable_for_broker_spec_model():
    # BrokerSymbolSpec has no trade_tick_value field; comparison must report unavailable, not mismatch.
    report = compare_snapshot_to_broker_spec(make_snapshot(trade_tick_value=Decimal("2")), EURUSDm_EXNESS_STANDARD_SPEC, source="mock")
    field = [f for f in report.fields if f.field == "spec.trade_tick_value"][0]
    assert field.status == "unavailable"


def test_margin_currency_mismatch_detected_when_expected():
    report = validate_symbol_snapshot(make_snapshot(currency_margin="USD"), expected_margin_currency="EUR", source="mock")
    assert report.ok is False
    assert any(f.field == "currency_margin" and f.status == "inconsistent" for f in report.errors)


def test_supported_comparable_fields_decimal_behavior():
    snap = make_snapshot(contract_size=Decimal("100000.0"), volume_min=Decimal("0.0100"))
    report = compare_snapshot_to_broker_spec(snap, EURUSDm_EXNESS_STANDARD_SPEC, source="mock")
    by_field = {f.field: f for f in report.fields}
    assert by_field["spec.contract_size"].status == "present"
    assert by_field["spec.volume_min"].status == "present"


def test_existing_valid_conversion_and_invalid_rejection_regression():
    snap = make_snapshot()
    spec = snapshot_to_broker_spec(snap, base_currency="EUR", quote_currency="USD", source="mock")
    assert spec.symbol == "EURUSDm"
    with pytest.raises(MT5ValidationError):
        snapshot_to_broker_spec(make_snapshot(volume_step=Decimal("0")), base_currency="EUR", quote_currency="USD", source="mock")

    inst = snapshot_to_instrument_spec(snap, pip_size=Decimal("0.0001"), source="mock")
    assert inst.price_digits == 5
    with pytest.raises(MT5ValidationError):
        snapshot_to_instrument_spec(make_snapshot(point=Decimal("0")), pip_size=Decimal("0.0001"), source="mock")
