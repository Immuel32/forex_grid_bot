from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MT5ConnectionConfig:
    """Explicit configuration for read-only MT5 checks.

    Secrets such as passwords/tokens must never be stored in this object for
    logging. This stage does not perform login; terminal should already be
    authenticated in the target Windows/MT5 environment.
    """

    expected_server: str
    expected_currency: str = "USD"
    symbol: str = "EURUSDm"
    max_tick_age_seconds: float | None = 60.0

    def __post_init__(self) -> None:
        if not isinstance(self.expected_server, str) or not self.expected_server.strip():
            raise ValueError("expected_server must be a non-empty string.")
        if not isinstance(self.expected_currency, str) or not self.expected_currency.strip():
            raise ValueError("expected_currency must be a non-empty string.")
        if not isinstance(self.symbol, str) or not self.symbol.strip():
            raise ValueError("symbol must be a non-empty string.")
        if self.max_tick_age_seconds is not None:
            if isinstance(self.max_tick_age_seconds, bool) or not isinstance(
                self.max_tick_age_seconds, (int, float)
            ):
                raise ValueError("max_tick_age_seconds must be a positive number or None.")
            if self.max_tick_age_seconds <= 0:
                raise ValueError("max_tick_age_seconds must be a positive number or None.")

        object.__setattr__(self, "expected_server", self.expected_server.strip())
        object.__setattr__(self, "expected_currency", self.expected_currency.strip().upper())
        object.__setattr__(self, "symbol", self.symbol.strip())
