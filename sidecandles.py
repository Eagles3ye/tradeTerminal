"""Side candles: the 7H session candles drawn as real candles in a narrow panel on the right of the chart.

Shows the previous day's New York candle + today's Asia, London and New York candles (the one in progress is tagged "live").
Pure display: it does not touch the session boxes, the engine or the alerts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import bias_engine as be

NAMES = {1: "ASIA", 2: "LONDON", 3: "NEW YORK"}
SHORT = {1: "ASIA", 2: "LDN", 3: "NY"}
LABC = {1: "#9598a1", 2: "#2962ff", 3: "#089981"}


def session_candles(chart: pd.DataFrame, ny_clock: bool = False) -> list[dict]:
    """[previous day's New York] + [today's Asia, London, New York] as OHLC dicts (same windows as the session boxes)."""
    if len(chart) < 10:
        return []
    T = chart.index
    step = T[-1] - T[-2]
    tzs = "America/New_York" if ny_clock else "Asia/Kolkata"
    wins = ("1900-0200", "0200-0900", "0900-1600") if ny_clock else ("0430-1130", "1130-1830", "1830-0130")
    loc = T.tz_convert(tzs)
    mins = (loc.hour * 60 + loc.minute).to_numpy()
    lab = np.zeros(len(T), int)
    for code, w in zip((1, 2, 3), wins):
        lab[be._in(mins, *be._sess(w))] = code

    runs = []                                     # contiguous bars of one session
    s = 0
    for i in range(1, len(T) + 1):
        if i == len(T) or lab[i] != lab[s] or (T[i] - T[i - 1]) > step * 1.5:
            if lab[s]:
                runs.append((int(lab[s]), s, i - 1))
            s = i
    if not runs:
        return []
    asia = [r for r in runs if r[0] == 1]
    if not asia:
        return []
    a0 = asia[-1][1]                              # start of the latest Asia session = start of "today"
    prev = [r for r in runs if r[0] == 3 and r[2] < a0]
    sel = ([prev[-1]] if prev else []) + [r for r in runs if r[1] >= a0]

    nxt = T[-1] + step                            # is the last run still running after the last closed bar?
    nm = (nxt.tz_convert(tzs).hour * 60 + nxt.tz_convert(tzs).minute)
    out = []
    for k, (code, a, b) in enumerate(sel):
        w = chart.iloc[a:b + 1]
        live = (b == len(T) - 1) and bool(be._in(np.array([nm]), *be._sess(wins[code - 1]))[0])
        out.append(dict(code=code, name=NAMES[code], short=SHORT[code], start=a, end=b, live=live,
                        prev=(k == 0 and bool(prev)), open=float(w["open"].iloc[0]), high=float(w["high"].max()),
                        low=float(w["low"].min()), close=float(w["close"].iloc[-1])))
    return out


def sweep_lines(cs: list[dict], lon_only: bool = True) -> list[dict]:
    """Sessions that took out the previous session's high / low (same reference rule as the session sweep logic):
    Asia -> previous New York, London -> Asia, New York -> London (or Asia+London when lon_only is off)."""
    out = []
    for k, c in enumerate(cs):
        if c["code"] == 1:
            refs = [j for j in range(k) if cs[j]["code"] == 3][-1:]
        elif c["code"] == 2:
            refs = [j for j in range(k) if cs[j]["code"] == 1][-1:]
        else:
            lon = [j for j in range(k) if cs[j]["code"] == 2][-1:]
            asia = [j for j in range(k) if cs[j]["code"] == 1][-1:]
            refs = lon if (lon_only or not asia) else (lon + asia if lon else asia)
        if not refs:
            continue
        jh = max(refs, key=lambda j: cs[j]["high"])           # session holding the reference high / low
        jl = min(refs, key=lambda j: cs[j]["low"])
        if c["high"] > cs[jh]["high"]:
            out.append(dict(ref=jh, k=k, level=cs[jh]["high"], side="H", back=c["close"] < cs[jh]["high"]))
        if c["low"] < cs[jl]["low"]:
            out.append(dict(ref=jl, k=k, level=cs[jl]["low"], side="L", back=c["close"] > cs[jl]["low"]))
    return out


def add_side_candles(fig, go, chart: pd.DataFrame, step, t_lo, bull: str, bear: str, grid: str,
                     width: float = 0.20, extend: bool = False, ny_clock: bool = False, has_vol: bool = False,
                     sweeps: bool = True, lon_only: bool = True) -> int:
    """Adds a panel on the right that shares the price scale of the main chart. Returns the number of candles drawn."""
    cs = session_candles(chart, ny_clock)
    if not cs:
        return 0
    width = min(max(width, 0.10), 0.35)
    x0 = 1.0 - width
    ydom = list(fig.layout.yaxis.domain or (0, 1))
    fig.update_layout(xaxis=dict(domain=[0, x0 - 0.012]))
    if has_vol:                                   # volume sub-chart keeps the main chart's width
        fig.update_layout(xaxis2=dict(domain=[0, x0 - 0.012]))
    yrange = list(fig.layout.yaxis.range) if fig.layout.yaxis.range is not None else None
    # price labels move to the panel's right edge; the main chart keeps its grid
    fig.update_layout(yaxis=dict(showticklabels=False))
    n = len(cs)
    fig.update_layout(
        xaxis3=dict(domain=[x0, 1.0], anchor="y3", range=[-0.7, n - 0.3], showgrid=False, zeroline=False,
                    showticklabels=False, fixedrange=True, rangeslider=dict(visible=False)),
        yaxis3=dict(domain=ydom, anchor="x3", side="right", matches="y", range=yrange, showgrid=False, zeroline=False,
                    showticklabels=True, tickfont=dict(size=11), showspikes=False))
        BODY = 0.8                      # body width: 0.1 (thin) ... 1.0 (touching); the distance between candles stays 1.0
    for k, c in enumerate(cs):
        col = bull if c["close"] >= c["open"] else bear
        fig.add_shape(type="line", xref="x3", yref="y3", x0=k, x1=k, y0=c["low"], y1=c["high"],
                      line=dict(color=col, width=1.5))
        fig.add_shape(type="rect", xref="x3", yref="y3", x0=k - BODY / 2, x1=k + BODY / 2,
                      y0=c["open"], y1=c["close"], fillcolor=col, line=dict(color=col, width=1))
    for k, c in enumerate(cs):
        tag = ("prev " if c["prev"] else "") + c["short"] + (" ●" if c["live"] else "")
        fig.add_annotation(x=k, y=c["high"], xref="x3", yref="y3", text=tag, showarrow=False, textangle=-90,
                           yshift=6, yanchor="bottom", xanchor="center",
                           font=dict(size=9, color=LABC[c["code"]]))
        if extend and not c["live"] and chart.index[c["end"]] >= t_lo:
            tend = chart.index[c["end"]] + step
            for y in (c["high"], c["low"]):
                fig.add_shape(type="line", xref="x", yref="y", x0=max(tend, t_lo), x1=chart.index[-1] + step * 6,
                              y0=y, y1=y, line=dict(color=LABC[c["code"]], width=1, dash="dot"))
    if sweeps:
        for w in sweep_lines(cs, lon_only):
            col = bear if w["side"] == "H" else bull
            fig.add_shape(type="line", xref="x3", yref="y3", x0=w["ref"], x1=w["k"] + 0.45, y0=w["level"], y1=w["level"],
                          line=dict(color=col, width=1.5, dash="solid" if w["back"] else "dash"))
            fig.add_annotation(x=w["k"] + 0.45, y=w["level"], xref="x3", yref="y3", showarrow=False, xanchor="left",
                               yanchor="bottom" if w["side"] == "H" else "top", text="swept" if w["back"] else "break",
                               font=dict(size=8, color=col))
    # divider between the chart and the panel
    fig.add_shape(type="line", xref="paper", yref="paper", x0=x0 - 0.006, x1=x0 - 0.006, y0=ydom[0], y1=ydom[1],
                  line=dict(color=grid, width=1))
    return n


def add_inline_candles(fig, go, chart: pd.DataFrame, step, t_lo, bull: str, bear: str, view_bars: int,
                       width: float = 0.14, extend: bool = False, ny_clock: bool = False,
                       sweeps: bool = True, lon_only: bool = True, body: int = 6) -> int:
    """Draws the session candles inside the main chart, in the empty space to the right of the last candle
    (same time axis, same price scale, they move and zoom with the chart). Returns the number of candles drawn."""
    cs = session_candles(chart, ny_clock)
    if not cs:
        return 0
    n = len(cs)
    span = min(max(width, 0.06), 0.40) * max(view_bars, 60)          # bars of chart width used by all candles
    body = max(1, int(body))                                          # candle body width, in chart bars
    gap = max(body + 2, int(round(span / n)))                         # distance between two candle centres, in bars
    last = chart.index[-1]
    xs = [last + step * (2 + body / 2 + gap * k) for k in range(n)]
    x_end = xs[-1] + step * (body / 2 + gap * 0.5)
    for k, c in enumerate(cs):                                        # candles drawn as shapes -> exact body width
        col = bull if c["close"] >= c["open"] else bear
        fig.add_shape(type="line", xref="x", yref="y", x0=xs[k], x1=xs[k], y0=c["low"], y1=c["high"],
                      line=dict(color=col, width=1.5))
        fig.add_shape(type="rect", xref="x", yref="y", x0=xs[k] - step * (body / 2), x1=xs[k] + step * (body / 2),
                      y0=c["open"], y1=c["close"], fillcolor=col, line=dict(color=col, width=1))
    for k, c in enumerate(cs):
        tag = ("prev " if c["prev"] else "") + c["short"] + (" ●" if c["live"] else "")
        fig.add_annotation(x=xs[k], y=c["high"], xref="x", yref="y", text=tag, showarrow=False, yshift=6,
                           yanchor="bottom", xanchor="center", font=dict(size=10, color=LABC[c["code"]]))
        if extend and not c["live"] and chart.index[c["end"]] >= t_lo:
            tend = chart.index[c["end"]] + step
            for y in (c["high"], c["low"]):
                fig.add_shape(type="line", xref="x", yref="y", x0=max(tend, t_lo), x1=x_end, y0=y, y1=y,
                              line=dict(color=LABC[c["code"]], width=1, dash="dot"))
    if sweeps:
        for w in sweep_lines(cs, lon_only):
            col = bear if w["side"] == "H" else bull
            x1 = xs[w["k"]] + step * (gap * 0.45)
            fig.add_shape(type="line", xref="x", yref="y", x0=xs[w["ref"]], x1=x1, y0=w["level"], y1=w["level"],
                          line=dict(color=col, width=1.5, dash="solid" if w["back"] else "dash"))
            fig.add_annotation(x=x1, y=w["level"], xref="x", yref="y", showarrow=False, xanchor="left",
                               yanchor="bottom" if w["side"] == "H" else "top", text="swept" if w["back"] else "break",
                               font=dict(size=9, color=col))
    fig.update_layout(xaxis=dict(range=[t_lo, x_end]))
    yr = fig.layout.yaxis.range
    if yr is not None:                                                # make sure every session candle is visible
        lo = min(float(yr[0]), min(c["low"] for c in cs))
        hi = max(float(yr[1]), max(c["high"] for c in cs))
        pad = (hi - lo) * 0.04
        fig.update_layout(yaxis=dict(range=[lo - pad if lo < float(yr[0]) else lo, hi + pad if hi > float(yr[1]) else hi]))
    return n
