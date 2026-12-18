"""One way of parsing date-times, so that every clock compares and assigns cleanly.

pandas 2 infers a resolution (seconds, milliseconds, ...) from the input, and
time-zone-aware and naive values do not mix. Clinical extracts routinely hold
both whole-second and fractional-second stamps, and FHIR stamps carry a time
zone, so every date-time the package parses goes through :func:`as_datetime`:
coerced, converted to UTC when it has a zone, made naive, and stored in
nanoseconds.
"""

from __future__ import annotations

import pandas as pd


def as_datetime(values, utc: bool = False) -> pd.Series:
    """Parse to naive ``datetime64[ns]``; zone-aware input is converted to UTC first.

    ``utc=True`` treats naive strings as UTC as well, which is how FHIR stamps
    without an offset are read. Unparseable values become ``NaT``.
    """
    s = values if isinstance(values, pd.Series) else pd.Series(values)
    try:
        t = pd.to_datetime(s, errors="coerce", utc=utc)
    except (TypeError, ValueError):
        t = pd.to_datetime(s, errors="coerce", utc=True)
    if getattr(t.dt, "tz", None) is not None:
        t = t.dt.tz_convert("UTC").dt.tz_localize(None)
    if str(t.dtype) != "datetime64[ns]":
        t = t.astype("datetime64[ns]")
    return t
