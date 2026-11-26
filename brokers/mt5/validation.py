from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Literal

from config.broker_spec import BrokerSymbolSpec
from config.instrument import InstrumentSpec

from .errors import MT5ValidationError
from .models import SymbolSnapshot


Severity = Literal["error", "warning"]
FieldStatus = Literal["present", "missing", "invalid", "inconsistent", "unavailable"]
ProvenanceSource = Literal["mock", "mt5_live", "unknown"]


@dataclass(frozen=True)
class FieldValidationResult:
    field: str
    status: FieldStatus
    message: str
    severity: Severity = "error"
    expected: object = None
    actual: object = None


@dataclass(frozen=True)
class SymbolValidationReport:
    symbol: str
    ok: bool
    fields: tuple[FieldValidationResult, ...] = field(default_factory=tuple)
    # Provenance is conservative. Validation/comparison never upgrades to live broker proof.
    source: ProvenanceSource = "unknown"
    broker_verified: bool = False
    validated_against_rules: bool = False

    @property
    def errors(self) -> tuple[FieldValidationResult, ...]:
        return tuple(f for f in self.fields if f.severity == "error" and f.status in {"missing", "invalid", "inconsistent"})

    @property
    def warnings(self) -> tuple[FieldValidationResult, ...]:
        return tuple(f for f in self.fields if f.severity == "warning" and f.status != "present")

    def summary(self) -> dict[str, object]:
        return {
            "symbol": self.symbol,
            "ok": self.ok,
            "validated_against_rules": self.validated_against_rules,
            "source": self.source,
            "broker_verified": self.broker_verified,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "errors": [f.message for f in self.errors],
            "warnings": [f.message for f in self.warnings],
        }


def _dec(value: object, name: str) -> Decimal:
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise MT5ValidationError(f"{name} must be numeric.")
    else:
        try:
            dec = Decimal(str(value))
        except (InvalidOperation, ValueError, TypeError) as exc:
            raise MT5ValidationError(f"{name} must be numeric.") from exc
    if not dec.is_finite():
        raise MT5ValidationError(f"{name} must be finite.")
    return dec


def _add(
    fields: list[FieldValidationResult],
    *,
    field: str,
    status: FieldStatus,
    message: str,
    severity: Severity = "error",
    expected: object = None,
    actual: object = None,
) -> None:
    fields.append(
        FieldValidationResult(
            field=field,
            status=status,
            message=message,
            severity=severity,
            expected=expected,
            actual=actual,
        )
    )


def _normalize_provenance(source: ProvenanceSource | None) -> ProvenanceSource:
    if source is None:
        return "unknown"
    if source not in {"mock", "mt5_live", "unknown"}:
        raise MT5ValidationError("source must be one of: mock, mt5_live, unknown")
    return source


def validate_symbol_snapshot(
    snapshot: SymbolSnapshot,
    *,
    expected_symbol: str | None = None,
    expected_profit_currency: str | None = None,
    expected_margin_currency: str | None = None,
    source: ProvenanceSource | None = "unknown",
    broker_verified: bool = False,
) -> SymbolValidationReport:
    if not isinstance(snapshot, SymbolSnapshot):
        raise MT5ValidationError("snapshot must be SymbolSnapshot.")
    source_norm = _normalize_provenance(source)
    if broker_verified:
        # Conservative: this stage cannot prove live broker verification.
        raise MT5ValidationError("broker_verified cannot be asserted by validation; use conservative unverified provenance.")

    fields: list[FieldValidationResult] = []

    if expected_symbol is not None and snapshot.symbol != expected_symbol:
        _add(fields, field="symbol", status="inconsistent", message=f"symbol mismatch: expected {expected_symbol!r}, got {snapshot.symbol!r}", expected=expected_symbol, actual=snapshot.symbol)
    else:
        _add(fields, field="symbol", status="present", message="symbol present")

    if snapshot.visible is False:
        _add(fields, field="visible", status="inconsistent", message="symbol is not visible/selectable in terminal", expected=True, actual=False)
    elif snapshot.visible is None:
        _add(fields, field="visible", status="missing", message="symbol visibility unavailable", severity="warning")
    else:
        _add(fields, field="visible", status="present", message="symbol visible")

    positive_required = {
        "point": snapshot.point,
        "trade_tick_size": snapshot.trade_tick_size,
        "contract_size": snapshot.contract_size,
        "volume_min": snapshot.volume_min,
        "volume_max": snapshot.volume_max,
        "volume_step": snapshot.volume_step,
    }
    for name, value in positive_required.items():
        try:
            dec = _dec(value, name)
        except MT5ValidationError as exc:
            _add(fields, field=name, status="invalid", message=str(exc), actual=value)
            continue
        if dec <= 0:
            _add(fields, field=name, status="invalid", message=f"{name} must be > 0", actual=value)
        else:
            _add(fields, field=name, status="present", message=f"{name} valid")

    # trade_tick_value is calculation-relevant but may be unavailable.
    if snapshot.trade_tick_value is None:
        _add(fields, field="trade_tick_value", status="unavailable", message="trade_tick_value unavailable; calculations requiring it must fail explicitly", severity="warning")
    else:
        try:
            ttv = _dec(snapshot.trade_tick_value, "trade_tick_value")
            if ttv <= 0:
                _add(fields, field="trade_tick_value", status="invalid", message="trade_tick_value must be > 0 when present", actual=snapshot.trade_tick_value)
            else:
                _add(fields, field="trade_tick_value", status="present", message="trade_tick_value valid")
        except MT5ValidationError as exc:
            _add(fields, field="trade_tick_value", status="invalid", message=str(exc), actual=snapshot.trade_tick_value)

    if not isinstance(snapshot.digits, int) or isinstance(snapshot.digits, bool) or snapshot.digits < 0:
        _add(fields, field="digits", status="invalid", message="digits must be an integer >= 0", actual=snapshot.digits)
    else:
        _add(fields, field="digits", status="present", message="digits valid")

    try:
        vmin = _dec(snapshot.volume_min, "volume_min")
        vmax = _dec(snapshot.volume_max, "volume_max")
        vstep = _dec(snapshot.volume_step, "volume_step")
        if vmin > vmax:
            _add(fields, field="volume_bounds", status="invalid", message="volume_min must be <= volume_max", expected="min<=max", actual=(snapshot.volume_min, snapshot.volume_max))
        else:
            _add(fields, field="volume_bounds", status="present", message="volume bounds valid")
        if vstep > vmax:
            _add(fields, field="volume_step_bound", status="invalid", message="volume_step must be <= volume_max", expected="step<=max", actual=(snapshot.volume_step, snapshot.volume_max))
        else:
            _add(fields, field="volume_step_bound", status="present", message="volume step bound valid")
        if vstep > 0:
            for fname, v in ("volume_min_step_alignment", vmin), ("volume_max_step_alignment", vmax):
                aligned = (v / vstep) % 1 == 0
                if not aligned:
                    _add(fields, field=fname, status="invalid", message=f"{fname.replace('_step_alignment','')} must align with volume_step", expected="aligned", actual=(v, vstep))
                else:
                    _add(fields, field=fname, status="present", message=f"{fname.replace('_', ' ')} valid")
    except MT5ValidationError:
        pass

    try:
        point = _dec(snapshot.point, "point")
        tick_size = _dec(snapshot.trade_tick_size, "trade_tick_size")
        if point > 0 and tick_size > 0 and (tick_size / point) % 1 != 0:
            _add(fields, field="trade_tick_size_point_relation", status="inconsistent", message="trade_tick_size is not an integer multiple of point", severity="warning", expected="multiple of point", actual=(snapshot.trade_tick_size, snapshot.point))
    except MT5ValidationError:
        pass

    for name, expected, actual in (
        ("currency_profit", expected_profit_currency, snapshot.currency_profit),
        ("currency_margin", expected_margin_currency, snapshot.currency_margin),
    ):
        if expected is None:
            if actual is None:
                _add(fields, field=name, status="unavailable", message=f"{name} unavailable", severity="warning")
            else:
                _add(fields, field=name, status="present", message=f"{name} present")
            continue
        if actual is None:
            _add(fields, field=name, status="missing", message=f"{name} missing; expected {expected!r}", expected=expected, actual=None)
        elif actual.strip().upper() != expected.strip().upper():
            _add(fields, field=name, status="inconsistent", message=f"{name} mismatch: expected {expected!r}, got {actual!r}", expected=expected, actual=actual)
        else:
            _add(fields, field=name, status="present", message=f"{name} matches")

    ok = not any(f.severity == "error" and f.status in {"missing", "invalid", "inconsistent"} for f in fields)
    return SymbolValidationReport(
        symbol=snapshot.symbol,
        ok=ok,
        fields=tuple(fields),
        source=source_norm,
        broker_verified=False,
        validated_against_rules=True,
    )


def _compare_optional_decimal(fields: list[FieldValidationResult], *, field: str, expected: Decimal | None, actual: Decimal | None) -> None:
    if expected is None and actual is None:
        _add(fields, field=field, status="unavailable", message=f"{field} unavailable on both sides", severity="warning")
        return
    if expected is None:
        _add(fields, field=field, status="unavailable", message=f"{field} unavailable in configured spec; cannot compare", severity="warning", actual=actual)
        return
    if actual is None:
        _add(fields, field=field, status="unavailable", message=f"{field} unavailable in snapshot; cannot compare", severity="warning", expected=expected)
        return
    if _dec(expected, field) != _dec(actual, field):
        _add(fields, field=field, status="inconsistent", message=f"{field} mismatch", expected=expected, actual=actual)
    else:
        _add(fields, field=field, status="present", message=f"{field} matches")


def compare_snapshot_to_broker_spec(
    snapshot: SymbolSnapshot,
    spec: BrokerSymbolSpec,
    *,
    source: ProvenanceSource | None = "unknown",
) -> SymbolValidationReport:
    report = validate_symbol_snapshot(
        snapshot,
        expected_symbol=spec.symbol,
        expected_profit_currency=spec.profit_currency,
        source=source,
    )
    fields = list(report.fields)

    # BrokerSymbolSpec does not carry all MT5 fields; compare supported meaningful fields.
    _compare_optional_decimal(fields, field="spec.contract_size", expected=spec.contract_size, actual=snapshot.contract_size)
    _compare_optional_decimal(fields, field="spec.volume_min", expected=spec.volume_min, actual=snapshot.volume_min)
    _compare_optional_decimal(fields, field="spec.volume_max", expected=spec.volume_max, actual=snapshot.volume_max)
    _compare_optional_decimal(fields, field="spec.volume_step", expected=spec.volume_step, actual=snapshot.volume_step)

    # Currency fields supported by BrokerSymbolSpec
    if spec.profit_currency is None and snapshot.currency_profit is None:
        _add(fields, field="spec.profit_currency", status="unavailable", message="profit currency unavailable on both sides", severity="warning")
    elif spec.profit_currency is None:
        _add(fields, field="spec.profit_currency", status="unavailable", message="profit currency unavailable in configured spec; cannot compare", severity="warning", actual=snapshot.currency_profit)
    elif snapshot.currency_profit is None:
        _add(fields, field="spec.profit_currency", status="unavailable", message="profit currency unavailable in snapshot; cannot compare", severity="warning", expected=spec.profit_currency)
    elif spec.profit_currency.upper() != snapshot.currency_profit.upper():
        _add(fields, field="spec.profit_currency", status="inconsistent", message="profit currency mismatch", expected=spec.profit_currency, actual=snapshot.currency_profit)
    else:
        _add(fields, field="spec.profit_currency", status="present", message="profit currency matches")

    # Fields not modeled by BrokerSymbolSpec are explicitly unavailable for this comparison.
    for name in ("spec.digits", "spec.point", "spec.trade_tick_size", "spec.trade_tick_value", "spec.currency_margin"):
        _add(fields, field=name, status="unavailable", message=f"{name.removeprefix('spec.')} not modeled by BrokerSymbolSpec; comparison unavailable", severity="warning")

    ok = not any(f.severity == "error" and f.status in {"missing", "invalid", "inconsistent"} for f in fields)
    return SymbolValidationReport(
        symbol=snapshot.symbol,
        ok=ok,
        fields=tuple(fields),
        source=_normalize_provenance(source),
        broker_verified=False,
        validated_against_rules=True,
    )


def snapshot_to_broker_spec(
    snapshot: SymbolSnapshot,
    *,
    base_currency: str,
    quote_currency: str,
    source: ProvenanceSource | None = "unknown",
) -> BrokerSymbolSpec:
    report = validate_symbol_snapshot(snapshot, source=source)
    if not report.ok:
        msgs = "; ".join(f.message for f in report.errors)
        raise MT5ValidationError(f"Cannot convert invalid symbol snapshot to BrokerSymbolSpec: {msgs}")
    if not isinstance(base_currency, str) or not base_currency.strip():
        raise MT5ValidationError("base_currency is required for BrokerSymbolSpec conversion.")
    if not isinstance(quote_currency, str) or not quote_currency.strip():
        raise MT5ValidationError("quote_currency is required for BrokerSymbolSpec conversion.")
    # trade_tick_value may be unavailable; BrokerSymbolSpec does not model it.
    return BrokerSymbolSpec(
        symbol=snapshot.symbol,
        contract_size=snapshot.contract_size,
        volume_min=snapshot.volume_min,
        volume_max=snapshot.volume_max,
        volume_step=snapshot.volume_step,
        base_currency=base_currency.strip().upper(),
        quote_currency=quote_currency.strip().upper(),
        profit_currency=snapshot.currency_profit.strip().upper() if snapshot.currency_profit else None,
    )


def snapshot_to_instrument_spec(
    snapshot: SymbolSnapshot,
    *,
    pip_size: Decimal | str | int | float,
    source: ProvenanceSource | None = "unknown",
) -> InstrumentSpec:
    report = validate_symbol_snapshot(snapshot, source=source)
    if not report.ok:
        msgs = "; ".join(f.message for f in report.errors)
        raise MT5ValidationError(f"Cannot convert invalid symbol snapshot to InstrumentSpec: {msgs}")
    pip = _dec(pip_size, "pip_size")
    if pip <= 0:
        raise MT5ValidationError("pip_size must be > 0.")
    # InstrumentSpec requires tick_size and digits; trade_tick_value is not modeled.
    return InstrumentSpec(
        symbol=snapshot.symbol,
        pip_size=pip,
        tick_size=snapshot.trade_tick_size,
        price_digits=snapshot.digits,
    )
