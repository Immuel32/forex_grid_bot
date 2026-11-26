from __future__ import annotations


class MT5AdapterError(Exception):
    """Base error for read-only MT5 adapter failures."""


class MT5ConnectionError(MT5AdapterError):
    """Terminal initialization/shutdown/connection failures."""


class MT5DataError(MT5AdapterError):
    """MT5 API returned missing, invalid, or unexpected data."""


class MT5ValidationError(MT5AdapterError):
    """Normalized MT5 data failed safety or schema validation."""
