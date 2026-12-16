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
KINDS = {"SESSION", "HTF", "CONT"}       # SESSION = reversal (7H session sweep + CISD), HTF = reversal (H4/H2 candle sweep + CISD),
                                         # CONT = continuation (swing break + pullback + structure break), H4 / H2 = old "sweep entry" alerts
                                         # remove a name to stop those alerts
CONT_WINDOW = {"30m": 48, "15m": 96}     # continuation: bars after the swing break in which the pullback sweep must happen
RETEST_BARS = {"30m": 4, "15m": 8}        # limit entry stays valid this many candles after the signal (= 2 hours)
MAX_CISD = {"30m": 6, "15m": 12}         # max candles after the sweep for the CISD (12 x 15m = same 3 hours)
RECENT = {"30m": 2, "15m": 3, "2h": 2, "4h": 2}   # only alert for events from the last N closed bars of that timeframe
PARAMS = be.Params(scan_bars=30,         # other indicator inputs = Pine defaults
                   htf_sources=("H4", "H2"),   # which candle sweeps count for the HTF reversal: ("H4", "H2"), ("H4",) or ("H2",)
                   cont_pivot=2,         # continuation swing size, bars each side: 1 = tiny dips (more signals), 2 = default, 3+ = cleaner
                   cont_mode="break",   # continuation: "break" = swing break -> pullback -> close past the last lower high; "cisd" = pullback sweep + CISD
                   check_validity=True,  # False = ignore the 7H 50% lines: every bias + sweep + CISD entry is sent
                   pd_filter=True,       # premium/discount filter: sells only in premium, buys only in discount (False = off)
                   pd_range="1d",
                   entry_mode="retest",  # "retest" = limit at the signal candle midpoint (alert says LIMIT); "market" = signal close
                   max_sl_adr=0.30)      # skip entries whose SL is wider than 30% of the average daily range (0 = off)
# ==============================================================================

BIAS_NAME = {"WD": "Weekly / Daily", "DH4": "Daily / H4"}


def _recent(e, N, tf, recent_only):
    return (not recent_only) or e["i"] >= N - RECENT[tf]


def events(bases: dict, frames: dict, recent_only: bool = True) -> list[dict]:
    """bases: {'30m': df, '15m': df} closed bars of the entry timeframes; frames: closed '2h','4h','1d','1w'.
    Returns entry events, oldest first."""
    f = {"4h": frames["4h"], "1d": frames["1d"], "1w": frames["1w"], "2h": frames.get("2h")}
    out: list[dict] = []

    if KINDS & {"SESSION", "HTF", "CONT"}:
        merged: dict = {}
        for tf in ENTRY_TFS:
            df = bases.get(tf)
            if df is None or len(df) < 100:
                continue
            for b in BIAS_SOURCES:
                P = replace(PARAMS, use_wd=(b == "WD"), max_cisd=MAX_CISD[tf], cont_window=CONT_WINDOW[tf], retest_bars=RETEST_BARS[tf],
                              show_cont="CONT" in KINDS, show_htf_sweep="HTF" in KINDS)
                R = be.run(df, tf, f, P)
                for e in R.entries:
                    ak = ("SESSION" if e["kind"].startswith("SESSION") else "CONT" if e["kind"].startswith("CONT")
                          else "HTF" if e["kind"].startswith("HTF") else None)
                    if ak is None or ak not in KINDS or not _recent(e, len(df), tf, recent_only):
                        continue
                    if not e["valid"]:                 # 7H 50% setup invalidated -> no alert
                        continue
                    if not e.get("sl_ok", True):       # SL wider than the cap -> no alert
                        continue
                    if not e.get("pd_ok", True):       # premium/discount filter -> no alert
                        continue
                    k = (ak, tf, e["dir"], e["i"], round(e["sl"], 8))
                    m = merged.setdefault(k, dict(e, alert_kind=ak, biases=[],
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
            if e["kind"].startswith(("SESSION", "CONT", "HTF")) or not _recent(e, len(df), tf, recent_only):
                continue
            out.append(dict(e, alert_kind=kind, biases=[("DH4", e["bias"])],
                            close_time=df.index[e["i"]] + be.STEP[tf]))
    return sorted(out, key=lambda x: x["close_time"])


def event_key(sym: str, e: dict) -> str:
    return f'{e["alert_kind"]}|{e["tf"]}|{sym}|{e["dir"]}|{e["close_time"].isoformat()}'


def build_message(ev: dict, name: str, pip: float, crypto: bool, fmt) -> str:
    buy = ev["dir"] == "BUY"
    entry, sl = ev["entry"], ev["sl"]
    ref = ev.get("mkt", entry)                 # signal close (entry itself is the limit price in retest mode)
    risk = abs(entry - sl)
    sl_txt = f"-{risk / entry * 100:.2f}%" if crypto else f"-{risk / pip:.0f} pips"
    tfu = ev["tf"].upper().replace("30M", "M30").replace("15M", "M15").replace("2H", "H2").replace("4H", "H4")
    head = {"SESSION": f"{tfu} REVERSAL · session sweep + CISD", "HTF": f"{tfu} REVERSAL · " + "+".join(ev.get("swept_htf", [])) + " sweep + CISD",
            "CONT": f"{tfu} CONTINUATION · " + ("structure break" if ev.get("cont_mode") == "break" else "pullback sweep + CISD"),
            "H4": "H4 sweep entry", "H2": "H2 sweep entry"}[ev["alert_kind"]]
    lines = [("🟢 " if buy else "🔴 ") + f"{ev['dir']} — {name}", head, ""]
    side = "BULLISH" if buy else "BEARISH"
    if ev["alert_kind"] in ("SESSION", "CONT", "HTF"):
        lines.append(f"Bias {side} (confirmed) on: {' + '.join(BIAS_NAME[b] for b, _ in ev['biases'])}")
    for b, (src, lvl, inv, _) in ev["biases"]:
        lines.append(f"{BIAS_NAME[b]}: {src} · BOS {fmt(lvl)} · Invalid {fmt(inv)}")
    if ev["alert_kind"] == "CONT":
        if ev.get("cont_mode") == "break":
            lines.append(f"Closed {'above' if buy else 'below'} pullback {'high' if buy else 'low'} : {fmt(ev['break_level'])}")
            lines.append(f"{tfu} : Structure-break entry : {fmt(ref)}")
        else:
            lines.append(f"Swept pullback {'low' if buy else 'high'} : {fmt(ev['sweep_level'])}")
            lines.append(f"{tfu} : CISD entry : {fmt(ref)}")
    elif ev["alert_kind"] == "HTF":
        lines.append(f"Swept : {' + '.join(ev['swept_htf'])} candle {'low' if buy else 'high'}")
        lines.append(f"{tfu} : CISD entry : {fmt(ref)}")
    elif ev["alert_kind"] == "SESSION":
        if ev.get("swept_htf"):
            lines.append(f"Also swept : {' + '.join(ev['swept_htf'])} candle {'low' if buy else 'high'}")
        lines.append(f"Profile : {ev['prof']}")
        nm, lvl, d, _ = ev["sess_inv"]
        if not nm or not d:
            lines.append("7H setup : VALID")
        elif ev["match"]:
            lines.append(f"7H setup : VALID ({nm} {'Buy' if d == 1 else 'Sell'} 50% line {fmt(lvl)} intact)")
        else:
            lines.append(f"7H setup : VALID (reversal of {nm} {'bullish' if d == 1 else 'bearish'} session)")
        lines.append(f"{tfu} : CISD entry : {fmt(ref)}")
    else:
        lines.append(f"Swept {'low' if buy else 'high'} : {fmt(ev['sweep_level'])}")
        lines.append(f"{ev['alert_kind']} close (entry ref) : {fmt(ref)}")
    if ev.get("entry_mode") == "retest":
        lines.append(f"👉 LIMIT {ev['dir']} : {fmt(entry)} (retest of the signal candle midpoint)")
        lines.append(f"Cancel if not filled within {ev['retest_bars']} candles")
    lines.append(f"SL : {fmt(sl)} ({sl_txt}, {'pullback extreme' if ev['alert_kind'] == 'CONT' else 'sweep extreme'})")
    return "\n".join(lines)
