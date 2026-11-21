from __future__ import annotations

from enum import Enum


class QuantityMode(str, Enum):
    """Explicit quantity unit/mode for position and monetary calculations."""

    LEGACY_BASE_UNITS = "LEGACY_BASE_UNITS"
    BROKER_LOTS_MT5 = "BROKER_LOTS_MT5"
