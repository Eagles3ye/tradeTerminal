from datetime import datetime, timedelta
import pandas as pd
import requests


class TwelveDataError(RuntimeError):
    pass


class TwelveDataClient:
    BASE_URL = "https://api.twelvedata.com/time_series"

    def __init__(self, api_key: str, timeout: int = 30):
        if not api_key or not api_key.strip():
            raise TwelveDataError("A Twelve Data API key is required.")
        self.api_key = api_key.strip()
        self.timeout = timeout

    def _request(self, params):
        response = requests.get(
            self.BASE_URL,
            params=params,
            headers={"Authorization": f"apikey {self.api_key}"},
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()
        if data.get("status") == "error" or "values" not in data:
            raise TwelveDataError(data.get("message", "Unexpected Twelve Data response."))
        return data

    def fetch_time_series(self, symbol, interval, start_date, end_date,
                          timezone="UTC", max_points=5000, max_pages=5):
        all_pages = []
        start_dt = datetime.combine(start_date, datetime.min.time())
        end_dt = datetime.combine(end_date, datetime.max.time()).replace(microsecond=0)
        cursor = end_dt

        for _ in range(max_pages):
            params = {
                "symbol": symbol, "interval": interval,
                "start_date": start_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "end_date": cursor.strftime("%Y-%m-%d %H:%M:%S"),
                "outputsize": max_points, "timezone": timezone,
                "order": "DESC", "format": "JSON",
            }
            payload = self._request(params)
            values = payload.get("values", [])
            if not values:
                break
            page = pd.DataFrame(values)
            page["datetime"] = pd.to_datetime(page["datetime"], errors="coerce")
            for col in ["open", "high", "low", "close", "volume"]:
                if col in page:
                    page[col] = pd.to_numeric(page[col], errors="coerce")
            page = page.dropna(subset=["datetime", "open", "high", "low", "close"])
            all_pages.append(page)
            oldest = page["datetime"].min()
            if len(values) < max_points or pd.isna(oldest) or oldest <= pd.Timestamp(start_dt):
                break
            cursor = oldest.to_pydatetime() - timedelta(seconds=1)

        if not all_pages:
            raise TwelveDataError("No candles returned for the requested symbol/date range.")
        out = pd.concat(all_pages, ignore_index=True)
        out = out.drop_duplicates("datetime", keep="last").sort_values("datetime")
        out = out.set_index("datetime")
        out = out.loc[(out.index >= pd.Timestamp(start_dt)) & (out.index <= pd.Timestamp(end_dt))]
        if "volume" not in out:
            out["volume"] = pd.NA
        return out[["open", "high", "low", "close", "volume"]]
