"""Telegram alerts for the "HTF Sweep/Rejection + LTF BOS Bias" indicator (see bias_engine.py).

Entry signals (same as the Pine alertconditions). A session entry is dropped only if the previous session's 50% line
IN THE SAME DIRECTION (Buy line for buys, Sell line for sells) is broken; every new session is evaluated on its own.

  SESSION : 7H session sweep + CISD on 30m and/or 15m (needs a confirmed bias)  -> entry = CISD candle close,
            SL = sweep extreme.  Checked with BOTH bias sources (Weekly/Daily and Daily/H4); if both agree on the
            same entry you get ONE message that lists both.
  H4 / H2 : sweep entry after a confirmed Daily/H4 bias
"""
from __future__ import annotations

from dataclasses import replace

import pandas as pd

import bias_engine as be

# ============================== SETTINGS =====================================
ENTRY_TFS = ["30m"]                      # session entry timeframe: ["30m"], ["15m"] or ["30m", "15m"]
BIAS_SOURCES = ["WD", "DH4"]             # "WD" = Weekly/Daily bias, "DH4" = Daily/H4 bias (both = more signals)
KINDS = {"SESSION", "H4", "H2"}          # remove one to stop those alerts
MAX_CISD = {"30m": 6, "15m": 12}         # max candles after the sweep for the CISD (12 x 15m = same 3 hours)
RECENT = {"30m": 2, "15m": 3, "2h": 2, "4h": 2}   # only alert for events from the last N closed bars of that timeframe
PARAMS = be.Params(scan_bars=30,         # other indicator inputs = Pine defaults
                   check_validity=True)  # False = ignore the 7H 50% lines: every bias + sweep + CISD entry is sent
# ==============================================================================

BIAS_NAME = {"WD": "Weekly / Daily", "DH4": "Daily / H4"}


def _recent(e, N, tf, recent_only):
    return (not recent_only) or e["i"] >= N - RECENT[tf]


def events(bases: dict, frames: dict, recent_only: bool = True) -> list[dict]:
    """bases: {'30m': df, '15m': df} closed bars of the entry timeframes; frames: closed '2h','4h','1d','1w'.
    Returns entry events, oldest first."""
    f = {"4h": frames["4h"], "1d": frames["1d"], "1w": frames["1w"]}
    out: list[dict] = []

    if "SESSION" in KINDS:
        merged: dict = {}
        for tf in ENTRY_TFS:
            df = bases.get(tf)
            if df is None or len(df) < 100:
                continue
            for b in BIAS_SOURCES:
                P = replace(PARAMS, use_wd=(b == "WD"), max_cisd=MAX_CISD[tf])
                R = be.run(df, tf, f, P)
                for e in R.entries:
                    if not e["kind"].startswith("SESSION") or not _recent(e, len(df), tf, recent_only):
                        continue
                    if not e["valid"]:                 # 7H 50% setup invalidated -> no alert
                        continue
                    k = (tf, e["dir"], e["i"], round(e["sl"], 8))
                    m = merged.setdefault(k, dict(e, alert_kind="SESSION", biases=[],
                                                  close_time=df.index[e["i"]] + be.STEP[tf]))
                    m["biases"].append((b, e["bias"]))
        out += list(merged.values())

    for tf, kind in (("2h", "H2"), ("4h", "H4")):
        if kind not in KINDS:
            continue
        df = frames[tf]
        if len(df) < 50:
            continue
        R = be.run(df, tf, f, PARAMS)
        for e in R.entries:
            if e["kind"].startswith("SESSION") or not _recent(e, len(df), tf, recent_only):
                continue
            out.append(dict(e, alert_kind=kind, biases=[("DH4", e["bias"])],
                            close_time=df.index[e["i"]] + be.STEP[tf]))
    return sorted(out, key=lambda x: x["close_time"])


def event_key(sym: str, e: dict) -> str:
    return f'{e["alert_kind"]}|{e["tf"]}|{sym}|{e["dir"]}|{e["close_time"].isoformat()}'


def build_message(ev: dict, name: str, pip: float, crypto: bool, fmt) -> str:
    buy = ev["dir"] == "BUY"
    entry, sl = ev["entry"], ev["sl"]
    risk = abs(entry - sl)
    sl_txt = f"-{risk / entry * 100:.2f}%" if crypto else f"-{risk / pip:.0f} pips"
    tfu = ev["tf"].upper().replace("30M", "M30").replace("15M", "M15").replace("2H", "H2").replace("4H", "H4")
    head = {"SESSION": f"{tfu} session sweep + CISD", "H4": "H4 sweep entry", "H2": "H2 sweep entry"}[ev["alert_kind"]]
    lines = [("🟢 " if buy else "🔴 ") + f"{ev['dir']} — {name}", head, ""]
    side = "BULLISH" if buy else "BEARISH"
    if ev["alert_kind"] == "SESSION":
        lines.append(f"Bias {side} (confirmed) on: {' + '.join(BIAS_NAME[b] for b, _ in ev['biases'])}")
    for b, (src, lvl, inv, _) in ev["biases"]:
        lines.append(f"{BIAS_NAME[b]}: {src} · BOS {fmt(lvl)} · Invalid {fmt(inv)}")
    if ev["alert_kind"] == "SESSION":
        lines.append(f"Profile : {ev['prof']}")
        nm, lvl, d, _ = ev["sess_inv"]
        if not nm or not d:
            lines.append("7H setup : VALID")
        elif ev["match"]:
            lines.append(f"7H setup : VALID ({nm} {'Buy' if d == 1 else 'Sell'} 50% line {fmt(lvl)} intact)")
        else:
            lines.append(f"7H setup : VALID (reversal of {nm} {'bullish' if d == 1 else 'bearish'} session)")
        lines.append(f"{tfu} : CISD entry : {fmt(entry)}")
    else:
        lines.append(f"Swept {'low' if buy else 'high'} : {fmt(ev['sweep_level'])}")
        lines.append(f"{ev['alert_kind']} close (entry ref) : {fmt(entry)}")
    lines.append(f"SL : {fmt(sl)} ({sl_txt}, sweep extreme)")
    return "\n".join(lines)
