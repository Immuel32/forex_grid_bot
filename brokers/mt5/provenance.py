from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from config.broker_spec import BrokerSymbolSpec, EURUSDm_EXNESS_STANDARD_SPEC

from .errors import MT5ValidationError
from .models import SymbolSnapshot
from .validation import ProvenanceSource, snapshot_to_broker_spec


BrokerSpecProvenance = Literal["static_config", "validated_snapshot"]
_CONSTRUCTION_TOKEN = object()
_SUPPORTED_SOURCES = {"mock", "unknown"}


@dataclass(frozen=True)
class BrokerSpecHandoff:
    """Immutable runtime handoff for a broker spec with explicit provenance.

    Provenance meanings:
    - static_config: supplied by repository static configuration.
    - validated_snapshot: produced via snapshot validation/conversion path.

    broker_verified is always False in this stage. Validation/conversion does not
    prove live broker verification, and static config must not be presented as
    freshly verified broker data.

    Ordinary direct construction is rejected; use supported factory functions.
    This is an API guard against accidental bypass, not a security boundary.
    """

    spec: BrokerSymbolSpec
    provenance: BrokerSpecProvenance
    broker_verified: bool = False
    source: ProvenanceSource = "unknown"
    _construction_token: object = None

    def __post_init__(self) -> None:
        if self._construction_token is not _CONSTRUCTION_TOKEN:
            raise MT5ValidationError(
                "BrokerSpecHandoff cannot be constructed directly; use "
                "static_broker_spec_handoff() or validated_snapshot_handoff()."
            )
        if not isinstance(self.spec, BrokerSymbolSpec):
            raise MT5ValidationError("spec must be a BrokerSymbolSpec.")
        if self.provenance not in {"static_config", "validated_snapshot"}:
            raise MT5ValidationError("provenance must be static_config or validated_snapshot.")
        if self.broker_verified is not False:
            raise MT5ValidationError("broker_verified must be False in Stage 8 handoff.")
        if self.source not in _SUPPORTED_SOURCES:
            raise MT5ValidationError(
                "source must be one of: mock, unknown. mt5_live is not supported until a real live retrieval path exists."
            )
        if self.provenance == "static_config" and self.source != "unknown":
            # Static config is not a broker snapshot source.
            raise MT5ValidationError("static_config handoff must use source='unknown'.")


def _make_handoff(
    *,
    spec: BrokerSymbolSpec,
    provenance: BrokerSpecProvenance,
    source: ProvenanceSource,
) -> BrokerSpecHandoff:
    return BrokerSpecHandoff(
        spec=spec,
        provenance=provenance,
        broker_verified=False,
        source=source,
        _construction_token=_CONSTRUCTION_TOKEN,
    )


def static_broker_spec_handoff(spec: BrokerSymbolSpec) -> BrokerSpecHandoff:
    if not isinstance(spec, BrokerSymbolSpec):
        raise MT5ValidationError("spec must be a BrokerSymbolSpec.")
    return _make_handoff(spec=spec, provenance="static_config", source="unknown")


def static_eurusd_exness_handoff() -> BrokerSpecHandoff:
    return static_broker_spec_handoff(EURUSDm_EXNESS_STANDARD_SPEC)


def validated_snapshot_handoff(
    snapshot: SymbolSnapshot,
    *,
    base_currency: str,
    quote_currency: str,
    source: ProvenanceSource | None = "unknown",
) -> BrokerSpecHandoff:
    if not isinstance(snapshot, SymbolSnapshot):
        raise MT5ValidationError("snapshot must be SymbolSnapshot.")
    normalized_source: ProvenanceSource = "unknown" if source is None else source
    if normalized_source not in _SUPPORTED_SOURCES:
        raise MT5ValidationError(
            "validated_snapshot source must be one of: mock, unknown. mt5_live is not supported until a real live retrieval path exists."
        )
    # Only the existing validation/conversion path may produce this handoff.
    spec = snapshot_to_broker_spec(
        snapshot,
        base_currency=base_currency,
        quote_currency=quote_currency,
        source=normalized_source,
    )
    return _make_handoff(spec=spec, provenance="validated_snapshot", source=normalized_source)


def resolve_broker_spec_handoff(
    *,
    broker_spec: BrokerSymbolSpec | None = None,
    broker_spec_handoff: BrokerSpecHandoff | None = None,
) -> BrokerSpecHandoff | None:
    """Resolve additive runtime inputs conservatively.

    - handoff only: use it.
    - spec only: return None to preserve legacy behavior; caller may treat as
      explicit unlabelled spec. A future stricter boundary can wrap it.
    - both: allowed only when identical spec object/value is consistent; otherwise reject.
    - neither: None.
    """
    if broker_spec_handoff is not None and not isinstance(broker_spec_handoff, BrokerSpecHandoff):
        raise MT5ValidationError("broker_spec_handoff must be a BrokerSpecHandoff.")
    if broker_spec is not None and not isinstance(broker_spec, BrokerSymbolSpec):
        raise MT5ValidationError("broker_spec must be a BrokerSymbolSpec.")

    if broker_spec_handoff is None and broker_spec is None:
        return None
    if broker_spec_handoff is None:
        return None
    if broker_spec is None:
        return broker_spec_handoff
    if broker_spec_handoff.spec != broker_spec:
        raise MT5ValidationError("Conflicting broker_spec and broker_spec_handoff inputs.")
    return broker_spec_handoff
