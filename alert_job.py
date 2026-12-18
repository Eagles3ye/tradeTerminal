"""Scheduled alert job: scans the markets and sends the HTF-bias entry signals to Telegram.

    python alert_job.py                 normal run (GitHub Actions calls this every 30 min)
    python alert_job.py --history       print every entry found in the loaded data, send nothing
    python alert_job.py --dry-run       like a normal run but prints the messages instead of sending
    python alert_job.py --test-telegram send one test message

Environment: TWELVE_KEY (forex), TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID.
What is detected / sent is configured in bias_alerts.py (PARAMS, KINDS, ENTRY_TFS, BIAS_SOURCES).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

import pandas as pd
import requests

import bias_alerts as ba
import tfutil as tu
import vela_data as vd

# ============================== SETTINGS =====================================
SYMBOLS = ["twelve:EUR/USD", "twelve:GBP/USD", "twelve:NZD/USD", "PAXGUSDT", "BTCUSDT", "ETHUSDT"]
DISPLAY = {"PAXGUSDT": "XAU/USD (PAXG)", "BTCUSDT": "BTC/USD", "ETHUSDT": "ETH/USD"}   # names in Telegram
CRYPTO = {"BTCUSDT", "ETHUSDT"}      # no pips: SL / TP shown in %
PIP = {"XAU": 0.1, "PAXG": 0.1, "BTC": 0.1, "ETH": 0.1}   # gold: 1 pip = 0.10. Forex 0.0001 (JPY 0.01)
BASE_LIMIT = 600                     # bars loaded per entry timeframe (entry timeframes: bias_alerts.ENTRY_TFS)
# ==============================================================================

CACHE = Path(".cache")
LOG = Path("signals_log.csv")
LOG_COLS = ["kind", "tf", "time_utc", "symbol", "dir", "entry", "sl", "bias", "sent_utc"]
HTF_LIMITS = {"2h": 300, "4h": 300, "1d": 400, "1w": 200}
MIN_REFETCH = pd.Timedelta(minutes=55)


def is_forex(sym: str) -> bool:
    return sym.startswith(("twelve:", "oanda:"))


def fx_open(now: pd.Timestamp) -> bool:
    """Forex is closed from Friday 17:00 to Sunday 17:00 New York time."""
    ny = now.tz_convert("America/New_York")
    wd, hr = ny.weekday(), ny.hour
    return not (wd == 5 or (wd == 4 and hr >= 17) or (wd == 6 and hr < 17))


def pip_size(sym: str) -> float:
    s = sym.upper()
    for key, val in PIP.items():
        if key in s:
            return val
    return 0.01 if "JPY" in s else 0.0001


def fmt_price(x: float, pip: float) -> str:
    dec = max(0, int(-math.floor(math.log10(pip)))) + 1
    return f"{x:,.{dec}f}"


def name_of(sym: str) -> str:
    return DISPLAY.get(sym, sym.split(":", 1)[-1])


# ---------------------------------------------------------------- data + cache ---
def _cache_path(sym: str, tf: str) -> Path:
    return CACHE / (sym.replace(":", "_").replace("/", "") + f"_{tf}_ny.csv")   # _ny = forex candles aligned to 17:00 New York (old unaligned caches are ignored)


def _meta() -> dict:
    p = CACHE / "meta.json"
    return json.loads(p.read_text()) if p.exists() else {}


def get_htf(sym: str, tf: str, now: pd.Timestamp) -> pd.DataFrame:
    """Closed higher-timeframe bars. Re-fetched only when a new bar can have closed (saves API credits)."""
    CACHE.mkdir(exist_ok=True)
    path, key, meta = _cache_path(sym, tf), f"{sym}|{tf}|ny", _meta()
    df = None
    if path.exists():
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        df.index = pd.DatetimeIndex(df.index).tz_convert("UTC").as_unit("ns")
    if df is not None and len(df):
        nxt = tu.period_end(tu.period_end(df.index[-1], tf), tf)      # when the next bar will have closed
        fetched = pd.Timestamp(meta[key]) if key in meta else None
        if now < nxt or (fetched is not None and now - fetched < MIN_REFETCH):
            return df
    df = tu.drop_forming(vd.get_bars(sym, tf, HTF_LIMITS[tf]), tf, now)
    df.to_csv(path)
    meta[key] = now.isoformat()
    (CACHE / "meta.json").write_text(json.dumps(meta))
    return df


def expected_bar(tf: str, now: pd.Timestamp) -> str:
    """Open time of the newest candle that must have closed by now."""
    return (now.floor(tf.replace("m", "min")) - pd.Timedelta(minutes=tu.MIN[tf])).isoformat()


def load_all(sym: str, now: pd.Timestamp, skip_done: bool = True):
    """Entry-timeframe candles are fetched only if a new candle closed since the last successful run."""
    meta, bases = _meta(), {}
    for tf in ba.ENTRY_TFS:
        if skip_done and meta.get(f"done|{sym}|{tf}") == expected_bar(tf, now):
            continue
        bases[tf] = tu.drop_forming(vd.get_bars(sym, tf, BASE_LIMIT), tf, now)
    frames = {tf: get_htf(sym, tf, now) for tf in ("2h", "4h", "1d", "1w")}
    return bases, frames


# ------------------------------------------------------------------ telegram ----
def send_telegram(text: str) -> None:
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        raise RuntimeError("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set")
    r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      json={"chat_id": chat, "text": text}, timeout=20)
    if r.status_code != 200 or not r.json().get("ok"):
        raise RuntimeError(f"Telegram error {r.status_code}: {r.text[:200]}")


def sent_keys() -> set:
    if not LOG.exists():
        return set()
    with LOG.open(newline="") as f:
        return {f'{r["kind"]}|{r["tf"]}|{r["symbol"]}|{r["dir"]}|{r["time_utc"]}' for r in csv.DictReader(f)}


def mark_done(sym: str, now: pd.Timestamp) -> None:
    CACHE.mkdir(exist_ok=True)
    meta = _meta()
    for tf in ba.ENTRY_TFS:
        meta[f"done|{sym}|{tf}"] = expected_bar(tf, now)
    (CACHE / "meta.json").write_text(json.dumps(meta))


def process(sym: str, bases, frames, done: set, now, dry: bool, history: bool) -> int:
    """Find entries for one symbol and send the new ones. Returns number of failed sends."""
    evs = ba.events(bases, frames, recent_only=not history)
    pip = pip_size(sym)
    fmt = lambda x: fmt_price(x, pip)
    if history:
        print(f"\n{sym}: {len(evs)} entries")
        for e in evs:
            print(f'  {e["close_time"]:%Y-%m-%d %H:%M} UTC  {e["alert_kind"]:7} {e["tf"]:4} {e["dir"]:4} '
                  f'entry {e["entry"]:.5g}  SL {e["sl"]:.5g}  bias {"+".join(b for b, _ in e["biases"])}')
        return 0
    failed = 0
    for e in evs:
        key = ba.event_key(sym, e)
        if key in done:
            continue
        msg = ba.build_message(e, name_of(sym), pip, sym in CRYPTO, fmt)
        if dry:
            print("\n" + msg + "\n")
            continue
        try:
            send_telegram(msg)
        except RuntimeError as err:
            print(f"{sym}: {err}")
            failed += 1
            continue
        new = not LOG.exists()
        with LOG.open("a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(LOG_COLS)
            w.writerow([e["alert_kind"], e["tf"], e["close_time"].isoformat(), sym, e["dir"], f'{e["entry"]:.5f}',
                        f'{e["sl"]:.5f}', "+".join(b for b, _ in e["biases"]), now.isoformat()])
        done.add(key)
        print(f'{sym}: sent {e["alert_kind"]} {e["tf"]} {e["dir"]}')
    return failed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--history", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--test-telegram", action="store_true")
    a = ap.parse_args()
    if a.test_telegram:
        send_telegram("✅ HTF Bias alert bot connected")
        print("test message sent")
        return 0

    vd.configure(twelve_key=os.environ.get("TWELVE_KEY"))
    vd.CONFIG["twelve_min_gap"] = 7.8                      # stay under 8 requests/min on the free plan
    now = pd.Timestamp.now(tz="UTC")
    done, failed = sent_keys(), 0
    for sym in SYMBOLS:
        if is_forex(sym) and not fx_open(now) and not a.history:
            print(f"{sym}: forex market closed, skipped")
            continue
        try:
            bases, frames = load_all(sym, now, skip_done=not (a.history or a.dry_run))
        except (vd.DataError, requests.RequestException) as e:
            print(f"{sym}: DATA ERROR {e}")
            failed += 1
            continue
        try:
            n_fail = process(sym, bases, frames, done, now, a.dry_run, a.history)
            failed += n_fail
            if not n_fail and not (a.history or a.dry_run):
                mark_done(sym, now)
        except Exception as e:                              # one bad symbol must not stop the others
            print(f"{sym}: ERROR {e}")
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
