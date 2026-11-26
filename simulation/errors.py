"""Structured exceptions for broker simulation execution."""

from __future__ import annotations

from types import MappingProxyType
from typing import Any, Mapping


class BrokerSimulationError(Exception):
    """Unexpected failure during broker simulation lifecycle.

    This exception is diagnostic only. A failed simulation is not transactional:
    run-local state may have been partially mutated before the exception was raised.
    Callers must not treat a failed simulation as a successful result.

    `partial_result`, when present, contains live diagnostic references to run-local
    execution state (not immutable snapshots/deep copies). Consumers must treat
    nested values as read-only diagnostic data and must not mutate them.
    """

    def __init__(
        self,
        message: str,
        *,
        stage: str,
        candles_processed: int,
        orders_recorded: int,
        exits_recorded: int,
        original_error: Exception | None = None,
        partial_result: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self._stage = str(stage)
        self._candles_processed = int(candles_processed)
        self._orders_recorded = int(orders_recorded)
        self._exits_recorded = int(exits_recorded)
        self._original_error = original_error
        self._partial_result = partial_result
        self._diagnostics = MappingProxyType(
            {
                "stage": self._stage,
                "candles_processed": self._candles_processed,
                "orders_recorded": self._orders_recorded,
                "exits_recorded": self._exits_recorded,
                "original_error_type": (
                    type(self._original_error).__name__
                    if self._original_error is not None
                    else None
                ),
            }
        )

    @property
    def stage(self) -> str:
        return self._stage

    @property
    def candles_processed(self) -> int:
        return self._candles_processed

    @property
    def orders_recorded(self) -> int:
        return self._orders_recorded

    @property
    def exits_recorded(self) -> int:
        return self._exits_recorded

    @property
    def original_error(self) -> Exception | None:
        return self._original_error

    @property
    def partial_result(self) -> dict[str, Any] | None:
        """Live partial execution diagnostics for incomplete simulations.

        This property intentionally returns the original object (no deep copy).
        Nested values may be live references to run-local state and can reflect
        partially mutated execution state. Consumers must treat this as read-only
        diagnostic data and must not mutate it.
        """
        return self._partial_result

    @property
    def diagnostics(self) -> Mapping[str, Any]:
        """Read-only snapshot of diagnostic metadata."""
        return self._diagnostics

    def __setattr__(self, name: str, value: Any) -> None:
        # Keep diagnostic metadata immutable after initialization while preserving
        # normal Exception attribute behavior (args, traceback, etc.).
        if hasattr(self, "_diagnostics") and name in {
            "stage",
            "candles_processed",
            "orders_recorded",
            "exits_recorded",
            "original_error",
            "diagnostics",
            "partial_result",
            "_stage",
            "_candles_processed",
            "_orders_recorded",
            "_exits_recorded",
            "_original_error",
            "_diagnostics",
            "_partial_result",
        }:
            raise AttributeError(f"{type(self).__name__}.{name} is read-only")
        super().__setattr__(name, value)


class BrokerSimulationAnalyticsError(BrokerSimulationError):
    """Analytics failed after simulation execution completed.

    The completed simulation result is attached for diagnostics. It represents the
    pre-analytics execution result; analytics were not successfully computed.
    """

    def __init__(
        self,
        message: str,
        *,
        stage: str = "analytics",
        candles_processed: int,
        orders_recorded: int,
        exits_recorded: int,
        original_error: Exception | None = None,
        completed_result: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message,
            stage=stage,
            candles_processed=candles_processed,
            orders_recorded=orders_recorded,
            exits_recorded=exits_recorded,
            original_error=original_error,
        )
        self._completed_result = completed_result

    @property
    def completed_result(self) -> dict[str, Any] | None:
        """Live pre-analytics simulation result for diagnostics only.

        This property intentionally returns the original mutable result object
        (no deep copy) to avoid changing execution behavior or result structure.
        Callers must treat it as read-only diagnostic data and must not mutate it.
        """
        return self._completed_result

    def __setattr__(self, name: str, value: Any) -> None:
        if hasattr(self, "_completed_result") and name in {
            "completed_result",
            "_completed_result",
        }:
            raise AttributeError(f"{type(self).__name__}.{name} is read-only")
        super().__setattr__(name, value)


class BrokerSimulationResultIntegrityError(BrokerSimulationError):
    """Successful simulation result failed structural/accounting-record validation.

    The completed simulation result is attached for diagnostics. It represents the
    pre-analytics result that did not pass integrity validation; analytics were not
    computed and no success-shaped result is returned.
    """

    def __init__(
        self,
        message: str,
        *,
        stage: str = "result_validation",
        candles_processed: int,
        orders_recorded: int,
        exits_recorded: int,
        original_error: Exception | None = None,
        completed_result: Any | None = None,
    ) -> None:
        super().__init__(
            message,
            stage=stage,
            candles_processed=candles_processed,
            orders_recorded=orders_recorded,
            exits_recorded=exits_recorded,
            original_error=original_error,
        )
        self._completed_result = completed_result

    @property
    def completed_result(self) -> Any | None:
        """Live pre-analytics simulation result for diagnostics only.

        This property intentionally returns the original result object
        (no deep copy) to avoid changing execution behavior or result structure.
        Callers must treat it as read-only diagnostic data and must not mutate it.
        """
        return self._completed_result

    def __setattr__(self, name: str, value: Any) -> None:
        if hasattr(self, "_completed_result") and name in {
            "completed_result",
            "_completed_result",
        }:
            raise AttributeError(f"{type(self).__name__}.{name} is read-only")
        super().__setattr__(name, value)
