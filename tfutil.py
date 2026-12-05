"""Small timeframe helpers (bar close time, drop the still-forming bar)."""
from __future__ import annotations

import pandas as pd

from vela_data import MIN  # noqa: F401  (re-exported)


def period_end(ts: pd.Timestamp, tf: str) -> pd.Timestamp:
    """Close time of the bar that opens at `ts`."""
    if tf == "1M":
        return ts + pd.offsets.MonthBegin(1)
    if tf == "1w":
        return ts + pd.Timedelta(days=7)
    if tf == "1d":
        return ts + pd.Timedelta(days=1)
    return ts + pd.Timedelta(minutes=MIN[tf])


def drop_forming(df: pd.DataFrame, tf: str, now: pd.Timestamp) -> pd.DataFrame:
    """Remove the last bar if it has not closed yet."""
    if len(df) and period_end(df.index[-1], tf) > now:
        return df.iloc[:-1]
    return df
