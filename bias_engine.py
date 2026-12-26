"""Python port of the Pine v6 indicator "HTF Sweep/Rejection + LTF BOS Bias".

Closed bars only. `run(chart, tf, frames, P)` returns a `Result` with everything the Streamlit page draws
(lines, labels, boxes, dots, A/V levels, table rows, entry events).

Supported chart timeframes: 15m, 30m, 2h, 4h, 1d, 1w, 1M (1M is an extension of the Pine script: monthly chart = Quarterly / Monthly).
Mapping rules copied from Pine (request.security, lookahead_on + [1]): a chart bar only sees the values of the
LAST COMPLETED higher-timeframe bar.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

NAN = float("nan")
STEP = {"15m": pd.Timedelta(minutes=15), "30m": pd.Timedelta(minutes=30), "2h": pd.Timedelta(hours=2), "4h": pd.Timedelta(hours=4),
        "1d": pd.Timedelta(days=1), "1w": pd.Timedelta(days=7), "1M": pd.Timedelta(days=31)}
SUPPORTED = ["15m", "30m", "2h", "4h", "1d", "1w", "1M"]
SESSION_TFS = ("15m", "30m")          # timeframes that run the session sweep + CISD entry


def quarterly(monthly: pd.DataFrame) -> pd.DataFrame:
    """Quarterly candles built from CLOSED monthly candles (an unfinished quarter is dropped)."""
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    g = monthly.resample("QS")
    out = g.agg(agg).dropna(subset=["open"])
    cnt = g["close"].count().reindex(out.index)
    out = out[cnt >= 3]
    out.index = out.index.as_unit("ns")
    return out


def isn(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


@dataclass
class Params:
    left: int = 1
    right: int = 1
    scan_bars: int = 30
    show_labels: bool = True
    show_lines: bool = True
    show_bos: bool = True
    show_inv: bool = True
    show_wick: bool = True
    show_body: bool = True
    show_entry: bool = True
    show_sess: bool = True
    show_box: bool = True
    use_wd: bool = True            # bias for 30m entry: "Weekly / Daily" (True) or "Daily / H4"
    ny_clock: bool = False
    lon_only: bool = True
    max_cisd: int = 6
    req_body: bool = True
    sl_buf: float = 0.0
    show_sess_inv: bool = True     # 7H session 50% invalidation lines (from the 7H Session Profile script)
    htf_sources: tuple = ("H4", "H2")   # which closed HTF candles count as a sweep: "H4", "H2"
    show_htf_sweep: bool = True    # reversal: a closed H4 / H2 candle sweeps the previous one -> 15m/30m CISD entry
    show_cont: bool = True         # continuation entries: break of a swing -> pullback sweep -> CISD (bias already confirmed)
    cont_mode: str = "break"       # "break": swing break -> pullback -> close above the last lower high (no sweep / CISD)
                                   # "cisd": swing break -> pullback sweep -> CISD
    cont_pivot: int = 2            # swing size (bars each side) used for the continuation entry
    cont_window: int = 48          # bars after the break in which the pullback sweep must happen
    check_validity: bool = True    # False = ignore the 7H 50% lines completely (every bias + sweep + CISD entry is valid)
    hide_invalid: bool = True      # remove the Sweep/CISD drawings of setups whose 7H 50% line was invalidated
    pd_filter: bool = False        # premium/discount filter: sells only above 50% of the range, buys only below
    pd_range: str = "1d"           # range = previous closed candle + current one, on "4h", "1d" or "1w"
    pd_fresh_bars: int = 6         # an entry at a low/high made within the last N chart bars counts as "new low/high" -> allowed
    pd_fresh_zone: float = 0.15    # ... or an entry inside the outer 15% of the range at that extreme
    pd_need_sweep: bool = False    # also require that the pullback peak swept the previous closed H4 high/low
    entry_mode: str = "market"     # "retest": limit at the midpoint of the signal candle; "market": enter at the signal close
    retest_bars: int = 4           # bars after the signal in which the limit order may fill (else "not filled")
    max_sl_adr: float = 0.0        # skip entries whose SL distance (entry -> SL) is > this x average daily range (0 = off)
    use_oc: bool = True            # "OC rejection" bias source (open-close level of two same-direction HTF candles)
    oc_age: int = 20               # an OC level stays active this many HTF candles (or until a candle closes through it)
    show_tp: bool = False
    rr: float = 2.0
    tz: str = "Asia/Kolkata"       # display timezone for the table date


@dataclass
class Result:
    T: pd.DatetimeIndex
    lines: list = field(default_factory=list)      # dict(x0,x1,y,color,dash,width)
    labels: list = field(default_factory=list)     # dict(x,y,text,color,bg,up(bool),size)
    boxes: list = field(default_factory=list)      # dict(start,end,high,low,name)
    dots: list = field(default_factory=list)       # dict(i,y,kind)  kind: wick_hi wick_lo body_hi body_lo
    levels: dict = field(default_factory=dict)     # {"A": array, "V": array} (nan outside window)
    table: list = field(default_factory=list)      # (key, value, colour-key)
    entries: list = field(default_factory=list)    # dict(i,time,kind,text)
    info: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------- helpers
def ms(idx) -> np.ndarray:
    return ((pd.DatetimeIndex(idx) - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(milliseconds=1)).to_numpy("int64")


def to_ts(v) -> pd.Timestamp:
    return pd.Timestamp(int(v), unit="ms", tz="UTC")


def pivot_high(a: np.ndarray, L: int, R: int) -> np.ndarray:
    """ta.pivothigh: left side strictly lower, right side lower-or-equal; reported R bars late."""
    N = len(a)
    out = np.full(N, np.nan)
    for i in range(L + R, N):
        c = i - R
        if (a[c] > a[c - L:c]).all() and (a[c] >= a[c + 1:i + 1]).all():
            out[i] = a[c]
    return out


def pivot_low(a: np.ndarray, L: int, R: int) -> np.ndarray:
    N = len(a)
    out = np.full(N, np.nan)
    for i in range(L + R, N):
        c = i - R
        if (a[c] < a[c - L:c]).all() and (a[c] <= a[c + 1:i + 1]).all():
            out[i] = a[c]
    return out


def contain(t: np.ndarray, htf_open: np.ndarray) -> np.ndarray:
    """index of the HTF bar containing each timestamp (-1 before the first bar)."""
    return np.searchsorted(htf_open, t, side="right") - 1


def htf_signals(df: pd.DataFrame, L: int, R: int, use_oc: bool = True, oc_age: int = 20) -> dict:
    """Pine f_htf(), values per HTF bar *before* the [1] shift: sweeps, A/V rejections, A and V levels,
    plus the OC (open-close level) rejections and the price level that produced each signal."""
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    N = len(df)
    ph = pivot_high(np.maximum(o, c), L, R)
    pl = pivot_low(np.minimum(o, c), L, R)
    swH, swL, rejA, rejV, ocS, ocB = (np.zeros(N, bool) for _ in range(6))
    A, V = np.full(N, np.nan), np.full(N, np.nan)
    lvlBear, lvlBull = np.full(N, np.nan), np.full(N, np.nan)
    a = v = NAN
    bullOC: list = []                       # [level, created_index]: two bullish candles in a row -> level below price
    bearOC: list = []
    for k in range(N):
        if k > 0:
            swH[k] = h[k] > h[k - 1] and c[k] < h[k - 1]
            swL[k] = l[k] < l[k - 1] and c[k] > l[k - 1]
        rejA[k] = (not isn(a)) and h[k] >= a and max(o[k], c[k]) < a
        rejV[k] = (not isn(v)) and l[k] <= v and min(o[k], c[k]) > v
        if use_oc:
            bullOC[:] = [x for x in bullOC if k - x[1] <= oc_age and c[k] > x[0]]   # drop old / closed-through levels
            bearOC[:] = [x for x in bearOC if k - x[1] <= oc_age and c[k] < x[0]]
            touchB = [x[0] for x in bullOC if l[k] <= x[0] < c[k]]       # wick into the level, close back above
            touchS = [x[0] for x in bearOC if h[k] >= x[0] > c[k]]       # wick into the level, close back below
            ocB[k] = bool(touchB)
            ocS[k] = bool(touchS)
            bullOC[:] = [x for x in bullOC if x[0] not in touchB]        # a level is used once
            bearOC[:] = [x for x in bearOC if x[0] not in touchS]
        # level that produced the signal (sweeps -> the swept extreme, rejections -> the A / V / OC level)
        if swH[k]:
            lvlBear[k] = h[k - 1]
        elif rejA[k]:
            lvlBear[k] = a
        elif ocS[k]:
            lvlBear[k] = max(touchS)
        if swL[k]:
            lvlBull[k] = l[k - 1]
        elif rejV[k]:
            lvlBull[k] = v
        elif ocB[k]:
            lvlBull[k] = max(touchB)
        if use_oc and k > 0:                # a new level is born when this candle and the previous one have the same colour
            if c[k] > o[k] and c[k - 1] > o[k - 1]:
                bullOC.append([c[k - 1], k])
            if c[k] < o[k] and c[k - 1] < o[k - 1]:
                bearOC.append([c[k - 1], k])
        if not isn(ph[k]):
            a = ph[k]
        if not isn(pl[k]):
            v = pl[k]
        A[k], V[k] = a, v
    return dict(swH=swH, swL=swL, rejA=rejA, rejV=rejV, ocS=ocS, ocB=ocB, lvlBear=lvlBear, lvlBull=lvlBull,
                high=h, low=l, time=ms(df.index).astype(float), A=A, V=V)


def map_prev(t: np.ndarray, htf_open: np.ndarray, arr: np.ndarray, fill=np.nan):
    """value of the last COMPLETED HTF bar for every timestamp in t."""
    k = contain(t, htf_open) - 1
    out = np.empty(len(t), dtype=arr.dtype if arr.dtype != bool else object)
    ok = k >= 0
    out[ok] = arr[k[ok]]
    out[~ok] = fill
    return out


def mapped_sig(t: np.ndarray, frame: pd.DataFrame, L: int, R: int, use_oc: bool = True, oc_age: int = 20) -> dict:
    s = htf_signals(frame, L, R, use_oc, oc_age)
    ho = ms(frame.index)
    m = {k: map_prev(t, ho, v, fill=(False if v.dtype == bool else np.nan)) for k, v in s.items()}
    for k in ("swH", "swL", "rejA", "rejV", "ocS", "ocB"):
        m[k] = np.array([bool(x) for x in m[k]])
    k = contain(t, ho)
    m["newH"] = np.concatenate([[False], k[1:] != k[:-1]])
    return m


# ---------------------------------------------------------------------------- bias engine (f_engine)
def run_engine(df: pd.DataFrame, tf_step: pd.Timedelta, sig: dict, P: Params) -> dict:
    """Stateful BOS/bias machine, one step per bar of `df` (the 'BOS timeframe')."""
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    t = ms(df.index)
    tc = t + int(tf_step / pd.Timedelta(milliseconds=1))
    N = len(df)
    L, R = P.left, P.right
    ePh = pivot_high(np.maximum(o, c), L, R)
    ePl = pivot_low(np.minimum(o, c), L, R)

    aLvl = vLvl = NAN
    aBar = vBar = None
    sLvl = sInv = sFrom = sInvT = sTime = NAN
    bLvl = bInv = bFrom = bInvT = bTime = NAN
    sDead = bDead = False
    d, state, src, srcTime = 0, 0, "None", NAN
    srcLvl = NAN
    useLvl = useInv = confT = lvlT = invT = NAN
    hT = lT = pHiT = pLoT = NAN
    hh = ll = NAN

    out = {k: [] for k in ("dir", "state", "src", "srcTime", "useLvl", "useInv", "confT", "lvlT", "invT", "srcLvl")}
    for n in range(N):
        newH = bool(sig["newH"][n])
        inW = n > N - 1 - P.scan_bars
        bearS = bool(sig["swH"][n] or sig["rejA"][n] or sig["ocS"][n])
        bullS = bool(sig["swL"][n] or sig["rejV"][n] or sig["ocB"][n])
        bearT = " + ".join(x for x, f in (("High sweep", sig["swH"][n]), ("A rejection", sig["rejA"][n]),
                                          ("OC rejection", sig["ocS"][n])) if f)
        bullT = " + ".join(x for x, f in (("Low sweep", sig["swL"][n]), ("V rejection", sig["rejV"][n]),
                                          ("OC rejection", sig["ocB"][n])) if f)
        eTime = sig["time"][n]
        if newH or isn(hh):
            pHiT, pLoT = hT, lT
            hh, ll, hT, lT = h[n], l[n], float(t[n]), float(t[n])
        else:
            if h[n] > hh:
                hh, hT = h[n], float(t[n])
            if l[n] < ll:
                ll, lT = l[n], float(t[n])

        cl = c[n]
        # 1. opposite BOS (flip)
        if not isn(sInv) and cl > sInv:
            sDead = True
        if not isn(bInv) and cl < bInv:
            bDead = True
        if state == 2 and ((d == -1 and cl > useInv) or (d == 1 and cl < useInv)):
            flip = -d
            leg = min(o[n], cl) if flip == 1 else max(o[n], cl)
            legT = float(t[n])
            i = 1
            while i < 499 and n - i >= 0 and t[n - i] >= invT:
                x = min(o[n - i], c[n - i]) if flip == 1 else max(o[n - i], c[n - i])
                if (x <= leg) if flip == 1 else (x >= leg):
                    leg, legT = x, float(t[n - i])
                i += 1
            d, src, srcTime = flip, "Opposite BOS (flip)", float(t[n])
            useLvl, useInv, lvlT, invT, confT = useInv, leg, invT, legT, float(tc[n])
            srcLvl = useLvl                      # the level that was broken

        # 2. new HTF signal (candle giving both directions ignored)
        fresh = False
        if inW and newH and bearS != bullS:
            newDir = -1 if bearS else 1
            if not (state == 2 and d == newDir):
                d, state = newDir, 1
                src = bearT if bearS else bullT
                srcTime = eTime
                srcLvl = float(sig["lvlBear"][n] if bearS else sig["lvlBull"][n])
                useLvl = useInv = NAN
                fresh = True

        # 3. LTF BOS by candle close
        dn = (not isn(vLvl)) and cl < vLvl
        up = (not isn(aLvl)) and cl > aLvl
        if dn:
            legTop, legTopT = max(o[n], cl), float(t[n])
            for i in range(0, max(min(n - vBar, 499) - 1, 0) + 1):
                if n - i < 0:
                    break
                if max(o[n - i], c[n - i]) >= legTop:
                    legTop, legTopT = max(o[n - i], c[n - i]), float(t[n - i])
            sLvl, sInv, sInvT = vLvl, legTop, legTopT
            sFrom = float(t[max(n - min(n - vBar, 499), 0)])
            sTime, sDead, vLvl = float(t[n]), False, NAN
        if up:
            legBot, legBotT = min(o[n], cl), float(t[n])
            for i in range(0, max(min(n - aBar, 499) - 1, 0) + 1):
                if n - i < 0:
                    break
                if min(o[n - i], c[n - i]) <= legBot:
                    legBot, legBotT = min(o[n - i], c[n - i]), float(t[n - i])
            bLvl, bInv, bInvT = aLvl, legBot, legBotT
            bFrom = float(t[max(n - min(n - aBar, 499), 0)])
            bTime, bDead, aLvl = float(t[n]), False, NAN

        # 4. confirm
        if state == 1:
            okBear = d == -1 and not sDead and (dn or (fresh and not isn(sTime) and not isn(pHiT) and sTime >= pHiT))
            okBull = d == 1 and not bDead and (up or (fresh and not isn(bTime) and not isn(pLoT) and bTime >= pLoT))
            if okBear or okBull:
                state = 2
                useLvl = sLvl if okBear else bLvl
                useInv = sInv if okBear else bInv
                confT = float(tc[n]) if (dn if okBear else up) else float(t[n])
                lvlT = sFrom if okBear else bFrom
                invT = sInvT if okBear else bInvT

        # 5. store newly confirmed LTF pivots
        if not isn(ePh[n]):
            aLvl, aBar = ePh[n], n - R
        if not isn(ePl[n]):
            vLvl, vBar = ePl[n], n - R

        for k, v in zip(out, (d, state, src, srcTime, useLvl, useInv, confT, lvlT, invT, srcLvl)):
            out[k].append(v)
    return {k: (np.array(v, dtype=object) if k == "src" else np.array(v, dtype=float)) for k, v in out.items()}


def map_engine(t_chart: np.ndarray, run_df: pd.DataFrame, eng: dict) -> dict:
    """Chart bar sees the engine output of the last COMPLETED run bar (f_h4()/f_wd() use [1])."""
    k = contain(t_chart, ms(run_df.index)) - 1
    ok = k >= 0
    m = {}
    for key, arr in eng.items():
        if key == "src":
            col = np.full(len(t_chart), "None", dtype=object)
        else:
            col = np.full(len(t_chart), 0.0 if key in ("dir", "state") else np.nan)
        col[ok] = arr[k[ok]]
        m[key] = col
    return m


# ---------------------------------------------------------------------------- sessions
def _lvl_name(src: str) -> str:
    """What the 'HTF level' card value is, for the (first) source in the label."""
    if "Opposite BOS" in src:
        return "broken level"
    first = src.split(" + ")[0]
    return {"High sweep": "swept high", "Low sweep": "swept low", "A rejection": "A level", "V rejection": "V level",
            "OC rejection": "OC level"}.get(first, "level")


def _sess(s: str) -> tuple[int, int]:
    a, b = s.split("-")
    return int(a[:2]) * 60 + int(a[2:]), int(b[:2]) * 60 + int(b[2:])


def _in(m: np.ndarray, s: int, e: int) -> np.ndarray:
    return (m >= s) & (m < e) if s < e else (m >= s) | (m < e)


# ---------------------------------------------------------------------------- main
def run(chart: pd.DataFrame, tf: str, frames: dict, P: Params) -> Result:
    """chart: closed bars of timeframe `tf`; frames: closed '4h', '1d', '1w' DataFrames."""
    if tf not in SUPPORTED:
        raise ValueError(f"unsupported timeframe {tf}; use one of {SUPPORTED}")
    T = chart.index
    R = Result(T=T)
    N = len(chart)
    o, h, l, c = (chart[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    t = ms(T)
    step_c = STEP[tf]
    L, Rr = P.left, P.right
    inWin = np.arange(N) > N - 1 - P.scan_bars

    # chart-level HTF signal frame (marks, A/V lines) and BOS-engine configuration
    htf_name = {"15m": "1w" if P.use_wd else "1d", "30m": "1w" if P.use_wd else "1d", "2h": "1d", "4h": "1d", "1d": "1w", "1w": "1M", "1M": "3M"}[tf]
    htf_df = frames[htf_name]
    S = mapped_sig(t, htf_df, L, Rr, P.use_oc, P.oc_age)

    if tf in ("4h", "1d", "1w", "1M"):           # engine runs on the chart bars
        run_df, tf_df, direct = chart, frames[{"4h": "1d", "1d": "1w", "1w": "1M", "1M": "3M"}[tf]], True
        run_step = step_c
    else:                                        # 2h / 30m: engine on a bigger bar, then [1]-mapped
        run_name, tf_name = ("1d", "1w") if (tf in SESSION_TFS and P.use_wd) else ("4h", "1d")
        run_df, tf_df, direct = frames[run_name], frames[tf_name], False
        run_step = STEP[run_name]
    tr = ms(run_df.index)
    ES = mapped_sig(tr, tf_df, L, Rr, P.use_oc, P.oc_age)
    eng = run_engine(run_df, run_step, ES, P)
    E = eng if direct else map_engine(t, run_df, eng)
    dr, stt, src, srcT, uL, uI, cT, lT_, iT = (E[k] for k in ("dir", "state", "src", "srcTime", "useLvl",
                                                              "useInv", "confT", "lvlT", "invT"))
    srcL = E["srcLvl"]

    # HTF candle high/low times (for signal labels)
    newHtf = S["newH"]
    hh = ll = NAN
    hiT = loT = pHiT = pLoT = NAN

    htf_lbl: list = []                           # [dict(dir, ...)]
    bias_lines: list = []
    bias_lbls: list = []
    lastMark = NAN
    drawn = NAN
    inv_line = inv_text = None

    # sessions
    tzs = "America/New_York" if P.ny_clock else "Asia/Kolkata"
    loc = T.tz_convert(tzs)
    mins = (loc.hour * 60 + loc.minute).to_numpy()
    sa, sl_, sn = ("1900-0200", "0200-0900", "0900-1600") if P.ny_clock else ("0430-1130", "1130-1830", "1830-0130")
    inA, inL, inN = (_in(mins, *_sess(s)) for s in (sa, sl_, sn))
    aH = aL = lH = lL = nH = nL = NAN
    box = None
    # 7H session 50% invalidation (port of the 7H Session Profile script)
    sh = sl_x = so = sc = NAN
    s_start, s_name = None, ""
    inv_lvl, inv_dir, inv_alive, inv_name = NAN, 0, False, ""
    inv_lines, inv_lbls = [], []
    cur_inv = None
    today_start = 0
    cp = P.cont_pivot
    cpH, cpL = pivot_high(h, cp, cp), pivot_low(l, cp, cp)
    c_hi = c_lo = NAN
    cst = {sg: dict(broke=False, brk=None, minor=NAN, minor_i=None, armed=False, sw=None, ext=NAN, lvl=NAN)
           for sg in (1, -1)}
    sess_hit = set()
    harm = {1: {}, -1: {}}
    htf_arms: dict = {}
    if tf in SESSION_TFS and P.show_sess and P.show_htf_sweep:
        lim = int(step_c / pd.Timedelta(milliseconds=1)) * 1.01
        for nm, key in (("H4", "4h"), ("H2", "2h")):
            fdf = frames.get(key)
            if nm not in P.htf_sources or fdf is None or len(fdf) < 3:
                continue
            fo, fh, fl, fc = (fdf[k].to_numpy(float) for k in ("open", "high", "low", "close"))
            ftc = ms(fdf.index) + int(STEP[key] / pd.Timedelta(milliseconds=1))
            for k in range(1, len(fdf)):
                crh, crl, bull_bar = fh[k - 1], fl[k - 1], fc[k] > fo[k]
                sH = fh[k] > crh and ((fc[k] < crh) if bull_bar else (fo[k] < crh))   # Pine CRT sweep rule
                sL = fl[k] < crl and ((fo[k] > crl) if bull_bar else (fc[k] > crl))
                if not (sH or sL):
                    continue
                n0 = int(np.searchsorted(t, ftc[k], side="left"))        # first chart bar after the candle closed
                if n0 >= N or t[n0] - ftc[k] >= lim:
                    continue
                if sL:
                    htf_arms.setdefault(n0, []).append((1, nm, float(fl[k])))
                if sH:
                    htf_arms.setdefault(n0, []).append((-1, nm, float(fh[k])))
    cbs = {sg: dict(broke=False, brk=None, peak=NAN, peak_i=None, pb=False, pb_low=NAN, lh=NAN, lh_i=None)
           for sg in (1, -1)}
    sw_lbl_S = sw_lbl_B = None
    sess_entries = []
    boxOk = P.show_box and tf in SESSION_TFS
    bullRun = bearRun = NAN
    armS = armB = False
    cisdS = extS = cisdB = extB = NAN
    swS = swB = None
    profS = profB = ""
    lastProf = "none yet"

    def X(i):                                    # bar index -> timestamp (extrapolates)
        return T[i] if i < N else T[-1] + step_c * (i - N + 1)

    for n in range(N):
        # --- HTF candle extremes
        if newHtf[n] or isn(hh):
            pHiT, pLoT = hiT, loT
            hh, ll, hiT, loT = h[n], l[n], float(t[n]), float(t[n])
        else:
            if h[n] > hh:
                hh, hiT = h[n], float(t[n])
            if l[n] < ll:
                ll, loT = l[n], float(t[n])

        # --- HTF signal marks
        bearSig = bool(S["swH"][n] or S["rejA"][n] or S["ocS"][n])
        bullSig = bool(S["swL"][n] or S["rejV"][n] or S["ocB"][n])
        dTime = S["time"][n]
        if P.show_labels and inWin[n] and not isn(dTime) and dTime != (0 if isn(lastMark) else lastMark) \
                and (bearSig or bullSig):
            lastMark = dTime
            if bearSig:
                txt = " + ".join(x for x, f in (("High sweep", S["swH"][n]), ("A rejection", S["rejA"][n]),
                                                ("OC rejection", S["ocS"][n])) if f)
                htf_lbl.append(dict(dir=-1, x=to_ts(dTime if isn(pHiT) else pHiT), y=float(S["high"][n]), text=txt,
                                    color="#ffffff", bg="#800000", up=False, size=9))
            if bullSig:
                txt = " + ".join(x for x, f in (("Low sweep", S["swL"][n]), ("V rejection", S["rejV"][n]),
                                                ("OC rejection", S["ocB"][n])) if f)
                htf_lbl.append(dict(dir=1, x=to_ts(dTime if isn(pLoT) else pLoT), y=float(S["low"][n]), text=txt,
                                    color="#ffffff", bg="#008080", up=True, size=9))

        # --- BOS / invalidation drawings
        if n > 0 and stt[n - 1] == 2 and inv_line is not None:
            inv_line["x1"] = T[n]
            inv_text["x"] = T[n]
        newConf = (not isn(cT[n])) and cT[n] != (0 if isn(drawn) else drawn)
        if newConf and stt[n] == 2:
            drawn = cT[n]
            bear = dr[n] == -1
            bias_lines.clear()
            bias_lbls.clear()
            htf_lbl[:] = [x for x in htf_lbl if x["dir"] != (1 if bear else -1)]
            if P.show_bos:
                bias_lines.append(dict(x0=to_ts(lT_[n]), x1=T[n], y=float(uL[n]), color="#f23645" if bear else "#089981",
                                       dash="solid", width=2))
            inv_line = inv_text = None
            if P.show_inv:
                inv_line = dict(x0=to_ts(iT[n]), x1=T[n], y=float(uI[n]), color="#787b86", dash="dash", width=2)
                inv_text = dict(x=T[n], y=float(uI[n]), text="invalid lvl", color="#787b86", bg=None, up=None,
                                size=9, left=True)
                bias_lines.append(inv_line)
                bias_lbls.append(inv_text)
            if P.show_labels:
                bias_lbls.append(dict(x=T[n], y=l[n] if bear else h[n], text="Bear BOS" if bear else "Bull BOS",
                                      color="#ffffff", bg="#f23645" if bear else "#089981", up=bear, size=9))

        # --- entry sweeps on H2 / H4
        confOk = (not isn(cT[n])) and stt[n] == 2
        if tf in ("2h", "4h") and n >= 2 and confOk and t[n - 1] >= cT[n]:
            if dr[n] == -1 and h[n - 1] > h[n - 2] and c[n - 1] < h[n - 2] and h[n] < h[n - 1]:
                if P.show_entry:
                    bias_lines.append(dict(x0=T[n - 2], x1=T[n - 1], y=h[n - 2], color="#f23645", dash="dot", width=2))
                    bias_lbls.append(dict(x=T[n - 1], y=h[n - 1], text="Sell sweep", color="#fff", bg="#f23645",
                                          up=False, size=9))
                R.entries.append(dict(i=n, time=T[n], kind="SELL sweep", text="Bearish bias: sweep high formed", dir="SELL",
                                      entry=float(c[n]), sweep_level=float(h[n - 2]), sl=float(h[n - 1]), tf=tf,
                                      bias=(str(src[n]), float(uL[n]), float(uI[n]), srcT[n])))
            if dr[n] == 1 and l[n - 1] < l[n - 2] and c[n - 1] > l[n - 2] and l[n] > l[n - 1]:
                if P.show_entry:
                    bias_lines.append(dict(x0=T[n - 2], x1=T[n - 1], y=l[n - 2], color="#089981", dash="dot", width=2))
                    bias_lbls.append(dict(x=T[n - 1], y=l[n - 1], text="Buy sweep", color="#fff", bg="#089981",
                                          up=True, size=9))
                R.entries.append(dict(i=n, time=T[n], kind="BUY sweep", text="Bullish bias: sweep low formed", dir="BUY",
                                      entry=float(c[n]), sweep_level=float(l[n - 2]), sl=float(l[n - 1]), tf=tf,
                                      bias=(str(src[n]), float(uL[n]), float(uI[n]), srcT[n])))

        # --- sessions
        newA = inA[n] and not (n > 0 and inA[n - 1])
        newL = inL[n] and not (n > 0 and inL[n - 1])
        newN = inN[n] and not (n > 0 and inN[n - 1])
        if inA[n]:
            aH = h[n] if newA else max(aH, h[n])
            aL = l[n] if newA else min(aL, l[n])
        if inL[n]:
            lH = h[n] if newL else max(lH, h[n])
            lL = l[n] if newL else min(lL, l[n])
        if inN[n]:
            nH = h[n] if newN else max(nH, h[n])
            nL = l[n] if newN else min(nL, l[n])

        def mx(a, b):
            return NAN if isn(a) or isn(b) else max(a, b)

        def mn(a, b):
            return NAN if isn(a) or isn(b) else min(a, b)
        refH = nH if inA[n] else aH if inL[n] else ((lH if P.lon_only else mx(aH, lH)) if inN[n] else lH)
        refL = nL if inA[n] else aL if inL[n] else ((lL if P.lon_only else mn(aL, lL)) if inN[n] else lL)

        if boxOk and (newA or newL or newN):
            name = "ASIA" if newA else "LONDON" if newL else "NEW YORK"
            box = dict(start=n, end=n, high=h[n], low=l[n], name=name)
            R.boxes.append(box)
        if boxOk and (inA[n] or inL[n] or inN[n]) and box is not None:
            box["high"], box["low"], box["end"] = max(box["high"], h[n]), min(box["low"], l[n]), n

        # --- 7H session 50% invalidation line
        if tf in SESSION_TFS:
            if newA or newL or newN:
                nm = "ASIA" if newA else "LONDON" if newL else "NEW YORK"
                if s_start is not None:                                  # previous session just ended
                    p_end = n - 1
                    if sc > so:
                        inv_dir, inv_lvl, inv_alive, inv_name = 1, (sl_x + sc) * 0.5, True, s_name
                    elif sc < so:
                        inv_dir, inv_lvl, inv_alive, inv_name = -1, (sh + sc) * 0.5, True, s_name
                    else:
                        inv_dir, inv_alive = 0, False
                    if inv_alive:
                        col = "#089981" if inv_dir == 1 else "#f23645"
                        cur_inv = dict(x0=T[s_start], x1=T[max(p_end, s_start)], y=float(inv_lvl), color=col,
                                       dash="solid", width=2, kind="sess_inv")
                        cur_lbl = dict(x=T[max(p_end, s_start)], y=float(inv_lvl), color=col, bg=None, up=None, size=9,
                                       left=True, kind="sess_inv", text=f"{inv_name}<br>50% {'Buy' if inv_dir == 1 else 'Sell'} Setup")
                        inv_lines.append(cur_inv)
                        inv_lbls.append(cur_lbl)
                sh, sl_x, so, sc, s_start, s_name = h[n], l[n], o[n], c[n], n, nm
            if inA[n] or inL[n] or inN[n]:
                sh, sl_x, sc = max(sh, h[n]), min(sl_x, l[n]), c[n]
            if inv_alive and not isn(inv_lvl):
                if (inv_dir == 1 and c[n] < inv_lvl) or (inv_dir == -1 and c[n] > inv_lvl):
                    inv_alive = False
                    if cur_inv is not None:
                        cur_inv["color"], cur_inv["dash"], cur_inv["broken"] = "#787b86", "dash", True
                        cur_lbl["color"] = "#787b86"
                        cur_lbl["text"] = f"{inv_name} 50%<br>{'Buy' if inv_dir == 1 else 'Sell'} Setup Invalidated"

        # --- session sweep + CISD (30m / 15m)
        if n > 0:
            if c[n] > o[n] and (c[n - 1] <= o[n - 1] or isn(bullRun)):
                bullRun = o[n]
            if c[n] < o[n] and (c[n - 1] >= o[n - 1] or isn(bearRun)):
                bearRun = o[n]
        elif c[n] > o[n]:
            bullRun = o[n]
        elif c[n] < o[n]:
            bearRun = o[n]
        allowS, allowB = stt[n] == 2 and dr[n] == -1, stt[n] == 2 and dr[n] == 1
        solid = (not P.req_body) or (h[n] > l[n] and abs(c[n] - o[n]) / (h[n] - l[n]) >= 0.4)
        sessProf = ("Asia reversal" if inA[n] else "London reversal" if inL[n]
                    else "New York reversal" if inN[n] else "Off-session")
        if newA:
            lastProf = "none yet"
            today_start = n
        if tf in SESSION_TFS and P.show_sess:
            if allowS and not isn(refH) and h[n] > refH and c[n] < refH:
                armS, profS, swS, extS = True, sessProf, n, h[n]
                cisdS = o[n] if c[n] > o[n] else (l[n] if isn(bullRun) else bullRun)
                sw_lbl_S = dict(x=T[n], y=h[n], text="Sweep", color="#f23645", bg="rgba(242,54,69,0.2)", up=False, size=9)
                bias_lbls.append(sw_lbl_S)
            if allowB and not isn(refL) and l[n] < refL and c[n] > refL:
                armB, profB, swB, extB = True, sessProf, n, l[n]
                cisdB = o[n] if c[n] < o[n] else (h[n] if isn(bearRun) else bearRun)
                sw_lbl_B = dict(x=T[n], y=l[n], text="Sweep", color="#089981", bg="rgba(8,153,129,0.2)", up=True, size=9)
                bias_lbls.append(sw_lbl_B)
            if armS:
                extS = max(extS, h[n])
                if n - swS > P.max_cisd or not allowS:
                    armS = False
            if armB:
                extB = min(extB, l[n])
                if n - swB > P.max_cisd or not allowB:
                    armB = False
            if armS and n > swS and c[n] < cisdS and c[n] < o[n] and solid:
                armS = False
                sl = extS + P.sl_buf
                lastProf = profS + " (SELL)"
                txt = f"SELL - {profS}<br>Entry: {c[n]:.5g}<br>SL: {sl:.5g}"
                if P.show_tp:
                    txt += f"<br>TP: {c[n] - P.rr * (sl - c[n]):.5g}"
                o1 = dict(x0=T[swS], x1=T[n], y=cisdS, color="#f23645", dash="solid", width=2)
                o2 = dict(x0=T[swS], x1=X(n + 3), y=sl, color="#f23645", dash="dot", width=1)
                o3 = dict(x=T[n], y=h[n], text=txt, color="#fff", bg="#f23645", up=False, size=10)
                bias_lines += [o1, o2]
                bias_lbls.append(o3)
                sess_hit.add(("SELL", n))
                sess_entries.append(dict(i=n, time=T[n], kind="SESSION SELL", text=f"{tf} CISD sell · {profS} · entry {c[n]:.5g} · SL {sl:.5g}", dir="SELL",
                                      entry=float(c[n]), sl=float(sl), prof=profS, tf=tf,
                                      sess_inv=(inv_name, float(inv_lvl) if not isn(inv_lvl) else NAN, inv_dir, inv_alive),
                                      match=bool(inv_dir == -1 and cur_inv is not None), valid0=bool(inv_alive or inv_dir != -1 or cur_inv is None), inv_ref=cur_inv,
                                      objs=[sw_lbl_S, o1, o2, o3],
                                      bias=(str(src[n]), float(uL[n]), float(uI[n]), srcT[n])))
            if armB and n > swB and c[n] > cisdB and c[n] > o[n] and solid:
                armB = False
                sl = extB - P.sl_buf
                lastProf = profB + " (BUY)"
                txt = f"BUY - {profB}<br>Entry: {c[n]:.5g}<br>SL: {sl:.5g}"
                if P.show_tp:
                    txt += f"<br>TP: {c[n] + P.rr * (c[n] - sl):.5g}"
                o1 = dict(x0=T[swB], x1=T[n], y=cisdB, color="#089981", dash="solid", width=2)
                o2 = dict(x0=T[swB], x1=X(n + 3), y=sl, color="#089981", dash="dot", width=1)
                o3 = dict(x=T[n], y=l[n], text=txt, color="#fff", bg="#089981", up=True, size=10)
                bias_lines += [o1, o2]
                bias_lbls.append(o3)
                sess_hit.add(("BUY", n))
                sess_entries.append(dict(i=n, time=T[n], kind="SESSION BUY", text=f"{tf} CISD buy · {profB} · entry {c[n]:.5g} · SL {sl:.5g}", dir="BUY",
                                      entry=float(c[n]), sl=float(sl), prof=profB, tf=tf,
                                      sess_inv=(inv_name, float(inv_lvl) if not isn(inv_lvl) else NAN, inv_dir, inv_alive),
                                      match=bool(inv_dir == 1 and cur_inv is not None), valid0=bool(inv_alive or inv_dir != 1 or cur_inv is None), inv_ref=cur_inv,
                                      objs=[sw_lbl_B, o1, o2, o3],
                                      bias=(str(src[n]), float(uL[n]), float(uI[n]), srcT[n])))

        # --- reversal: H4 / H2 candle sweep (bias direction) -> 15m / 30m CISD
        if tf in SESSION_TFS and P.show_sess and P.show_htf_sweep:
            for dd, nm, ext in htf_arms.get(n, []):
                if (dd == 1 and allowB) or (dd == -1 and allowS):
                    if dd == 1:
                        lvl = o[n] if c[n] < o[n] else (h[n] if isn(bearRun) else bearRun)
                    else:
                        lvl = o[n] if c[n] > o[n] else (l[n] if isn(bullRun) else bullRun)
                    harm[dd][nm] = dict(n=n, ext=ext, lvl=lvl)
                    bias_lbls.append(dict(x=T[n], y=l[n] if dd == 1 else h[n], text=f"{nm} sweep",
                                          color="#089981" if dd == 1 else "#f23645", bg="rgba(41,98,255,0.25)",
                                          up=(dd == 1), size=9))
            for dd in (1, -1):
                trig = []
                for nm in list(harm[dd]):
                    A = harm[dd][nm]
                    if not (allowB if dd == 1 else allowS) or n - A["n"] > P.max_cisd:
                        del harm[dd][nm]
                    elif n > A["n"] and solid and ((c[n] > A["lvl"] and c[n] > o[n]) if dd == 1 else (c[n] < A["lvl"] and c[n] < o[n])):
                        trig.append((nm, A))
                        del harm[dd][nm]
                if not trig:
                    continue
                side = "BUY" if dd == 1 else "SELL"
                names = [nm for nm, _ in trig]
                exts = [A["ext"] for _, A in trig]
                sl = (min(exts) - P.sl_buf) if dd == 1 else (max(exts) + P.sl_buf)
                col = "#089981" if dd == 1 else "#f23645"
                if (side, n) in sess_hit:                                   # same candle also fired the session reversal: merge
                    ent = [e for e in sess_entries if e["i"] == n and e["dir"] == side][-1]
                    ent["swept_htf"] = names
                    continue
                if (dd == 1 and sl >= c[n]) or (dd == -1 and sl <= c[n]):
                    continue
                bias_lines.append(dict(x0=T[max(n - P.max_cisd, 0)], x1=X(n + 3), y=sl, color=col, dash="dot", width=1))
                bias_lbls.append(dict(x=T[n], y=l[n] if dd == 1 else h[n],
                                      text=f"{side} · {'+'.join(names)} sweep<br>Entry: {c[n]:.5g}<br>SL: {sl:.5g}",
                                      color="#fff", bg=col, up=(dd == 1), size=10))
                R.entries.append(dict(i=n, time=T[n], kind=f"HTF {side}", dir=side, tf=tf, valid=True,
                                      text=f"{tf} CISD {side.lower()} after {'+'.join(names)} sweep · entry {c[n]:.5g} · SL {sl:.5g}",
                                      entry=float(c[n]), sl=float(sl), swept_htf=names, prof=sessProf,
                                      sess_inv=("", NAN, 0, False), match=False,
                                      bias=(str(src[n]), float(uL[n]), float(uI[n]), srcT[n])))

        # --- continuation entries (bias already confirmed): break of a swing -> pullback sweep -> CISD
        if tf in SESSION_TFS and P.show_sess and P.show_cont and P.cont_mode == "cisd":
            if not isn(cpH[n]):
                c_hi = cpH[n]
            if not isn(cpL[n]):
                c_lo = cpL[n]
            for sg in (1, -1):
                CS = cst[sg]
                if not (stt[n] == 2 and dr[n] == sg):
                    CS.update(broke=False, armed=False)
                    continue
                swing = c_hi if sg == 1 else c_lo
                if not CS["broke"]:
                    if not isn(swing) and ((c[n] > swing) if sg == 1 else (c[n] < swing)):
                        CS.update(broke=True, brk=n, minor=NAN, minor_i=None, armed=False)
                        if sg == 1:
                            c_hi = NAN
                        else:
                            c_lo = NAN
                    continue
                pv = cpL[n] if sg == 1 else cpH[n]                  # pullback swing confirmed after the break
                if not isn(pv) and n - cp > CS["brk"] and not CS["armed"]:
                    CS["minor"], CS["minor_i"] = pv, n - cp
                mn_ = CS["minor"]
                if not CS["armed"] and not isn(mn_) and ((l[n] < mn_ and c[n] > mn_) if sg == 1 else (h[n] > mn_ and c[n] < mn_)):
                    if sg == 1:
                        lvl = o[n] if c[n] < o[n] else (h[n] if isn(bearRun) else bearRun)
                    else:
                        lvl = o[n] if c[n] > o[n] else (l[n] if isn(bullRun) else bullRun)
                    CS.update(armed=True, sw=n, ext=(l[n] if sg == 1 else h[n]), lvl=lvl, swept=mn_, swept_i=CS["minor_i"])
                    bias_lbls.append(dict(x=T[n], y=l[n] if sg == 1 else h[n], text="Pullback sweep",
                                          color="#089981" if sg == 1 else "#f23645", bg="rgba(41,98,255,0.25)",
                                          up=(sg == 1), size=9))
                elif CS["armed"]:
                    CS["ext"] = min(CS["ext"], l[n]) if sg == 1 else max(CS["ext"], h[n])
                    if n - CS["sw"] > P.max_cisd:
                        CS.update(armed=False, broke=False)
                        continue
                    if n > CS["sw"] and solid and ((c[n] > CS["lvl"] and c[n] > o[n]) if sg == 1 else (c[n] < CS["lvl"] and c[n] < o[n])):
                        side = "BUY" if sg == 1 else "SELL"
                        sl = CS["ext"] - P.sl_buf if sg == 1 else CS["ext"] + P.sl_buf
                        col = "#089981" if sg == 1 else "#f23645"
                        if (side, n) not in sess_hit:
                            bias_lines.append(dict(x0=T[CS["swept_i"]], x1=T[n], y=CS["swept"], color=col, dash="dot", width=1))
                            bias_lines.append(dict(x0=T[CS["sw"]], x1=X(n + 3), y=sl, color=col, dash="dot", width=1))
                            bias_lbls.append(dict(x=T[n], y=l[n] if sg == 1 else h[n],
                                                  text=f"CONT {side}<br>Entry: {c[n]:.5g}<br>SL: {sl:.5g}",
                                                  color="#fff", bg=col, up=(sg == 1), size=10))
                            R.entries.append(dict(i=n, time=T[n], kind=f"CONT {side}", dir=side, tf=tf, valid=True,
                                                  text=f"{tf} continuation {side.lower()} · entry {c[n]:.5g} · SL {sl:.5g}",
                                                  entry=float(c[n]), sl=float(sl), sweep_level=float(CS["swept"]), prof=sessProf,
                                                  sess_inv=("", NAN, 0, False), match=False,
                                                  bias=(str(src[n]), float(uL[n]), float(uI[n]), srcT[n])))
                        CS.update(broke=False, armed=False)
                if CS["broke"] and not CS["armed"] and n - CS["brk"] > P.cont_window:
                    CS.update(broke=False)

        # --- continuation (structure-break mode): swing break -> pullback -> close above the last lower high
        if tf in SESSION_TFS and P.show_sess and P.show_cont and P.cont_mode == "break":
            if not isn(cpH[n]):
                c_hi = cpH[n]
            if not isn(cpL[n]):
                c_lo = cpL[n]
            for sg in (1, -1):
                B = cbs[sg]
                if not (stt[n] == 2 and dr[n] == sg):
                    B.update(broke=False)
                    continue
                ext = h[n] if sg == 1 else l[n]                        # the trend-side extreme of this bar
                opp = l[n] if sg == 1 else h[n]
                if not B["broke"]:
                    swing = c_hi if sg == 1 else c_lo
                    if not isn(swing) and ((c[n] > swing) if sg == 1 else (c[n] < swing)):
                        B.update(broke=True, brk=n, peak=ext, peak_i=n, pb=False, pb_low=NAN, lh=NAN, lh_i=None)
                        if sg == 1:
                            c_hi = NAN
                        else:
                            c_lo = NAN
                    continue
                if n - B["brk"] > P.cont_window:
                    B.update(broke=False)
                    continue
                pv_opp = cpL[n] if sg == 1 else cpH[n]                 # pullback swing (low for buys)
                pv_ext = cpH[n] if sg == 1 else cpL[n]                 # trend-side swing (high for buys)
                if not B["pb"]:
                    if (ext > B["peak"]) if sg == 1 else (ext < B["peak"]):
                        B["peak"], B["peak_i"] = ext, n                # still making new extremes
                    elif not isn(pv_opp) and n - cp > B["peak_i"]:
                        B["pb"] = True                                 # first pullback swing after the peak
                        seg = l[B["peak_i"] + 1:n + 1] if sg == 1 else h[B["peak_i"] + 1:n + 1]
                        B["pb_low"] = float(seg.min() if sg == 1 else seg.max())
                else:
                    if (c[n] < B["pb_low"]) if sg == 1 else (c[n] > B["pb_low"]):
                        B.update(broke=False)                          # pullback went too deep: setup dead
                        continue
                    B["pb_low"] = min(B["pb_low"], opp) if sg == 1 else max(B["pb_low"], opp)
                    if not isn(pv_ext) and n - cp > B["peak_i"]:
                        v = pv_ext
                        if (v >= B["peak"]) if sg == 1 else (v <= B["peak"]):
                            B.update(peak=v, peak_i=n - cp, pb=False, pb_low=NAN, lh=NAN, lh_i=None)
                        else:
                            B["lh"], B["lh_i"] = v, n - cp             # lower high (buys) / higher low (sells) inside the pullback
                    if B["pb"] and not isn(B["lh"]) and n > B["lh_i"] + cp and \
                            ((c[n] > B["lh"]) if sg == 1 else (c[n] < B["lh"])):
                        side = "BUY" if sg == 1 else "SELL"
                        sl = B["pb_low"] - P.sl_buf if sg == 1 else B["pb_low"] + P.sl_buf
                        col = "#089981" if sg == 1 else "#f23645"
                        if (side, n) not in sess_hit and ((sl < c[n]) if sg == 1 else (sl > c[n])):
                            bias_lines.append(dict(x0=T[B["lh_i"]], x1=T[n], y=B["lh"], color=col, dash="dot", width=1))
                            bias_lines.append(dict(x0=T[B["peak_i"]], x1=X(n + 3), y=sl, color=col, dash="dot", width=1))
                            bias_lbls.append(dict(x=T[n], y=l[n] if sg == 1 else h[n],
                                                  text=f"CONT {side}<br>Entry: {c[n]:.5g}<br>SL: {sl:.5g}",
                                                  color="#fff", bg=col, up=(sg == 1), size=10))
                            R.entries.append(dict(i=n, time=T[n], kind=f"CONT {side}", dir=side, tf=tf, valid=True,
                                                  text=f"{tf} continuation {side.lower()} (structure break) · entry {c[n]:.5g} · SL {sl:.5g}",
                                                  entry=float(c[n]), sl=float(sl), break_level=float(B["lh"]),
                                                  sweep_level=float(B["lh"]), prof=sessProf, cont_mode="break",
                                                  sess_inv=("", NAN, 0, False), match=False,
                                                  bias=(str(src[n]), float(uL[n]), float(uI[n]), srcT[n])))
                        B.update(broke=False)

    # --- final validity of every session entry (dynamic: the 7H 50% line may break after the entry)
    drop = set()
    for e in sess_entries:
        ref = e.pop("inv_ref")
        e["valid"] = bool(e.pop("valid0") and not (e["match"] and (ref or {}).get("broken", False)))
        if not P.check_validity:
            e["valid"] = True
        objs = e.pop("objs")
        if P.hide_invalid and not e["valid"]:
            drop |= {id(o) for o in objs if o is not None}
        R.entries.append(e)
    R.entries.sort(key=lambda x: x["i"])
    # --- premium / discount filter (range = previous closed HTF candle + the current one, up to the entry bar)
    if P.pd_filter and tf in SESSION_TFS and frames.get(P.pd_range) is not None and len(frames[P.pd_range]):
        fdf = frames[P.pd_range]
        fms = ms(fdf.index)
        plen = {"4h": 4 * 3600e3, "1d": 24 * 3600e3, "1w": 7 * 24 * 3600e3}[P.pd_range]
        t_ = np.asarray(t, float)
        plen_ms = plen
        for e in R.entries:
            e["pd_ok"], e["pd"], e["pd_zone"] = True, NAN, ""
            if not e["kind"].startswith(("SESSION", "HTF", "CONT")):
                continue
            n = int(e["i"])
            k = int(np.searchsorted(fms + plen_ms, t_[n], side="right")) - 1
            if k < 0:
                continue
            j = int(np.searchsorted(t_, fms[k]))
            if j >= n or t_[j] - fms[k] > plen_ms / 3:      # not enough chart history -> do not filter
                continue
            hi, lo = float(np.max(h[j:n + 1])), float(np.min(l[j:n + 1]))
            if hi <= lo:
                continue
            mid = (hi + lo) / 2
            pos = (e["entry"] - lo) / (hi - lo)
            e["pd"] = pos
            sell = e["dir"] == "SELL"
            if sell:   # pullback = bounce up from the range low
                x = j + int(np.where(l[j:n + 1] == lo)[0][-1])          # bar of the range low
                fresh = (n - x <= P.pd_fresh_bars) or pos <= P.pd_fresh_zone
                pk = x + int(np.argmax(h[x:n + 1]))
                reached = h[pk] >= mid
            else:      # pullback = dip down from the range high
                x = j + int(np.where(h[j:n + 1] == hi)[0][-1])
                fresh = (n - x <= P.pd_fresh_bars) or pos >= 1 - P.pd_fresh_zone
                pk = x + int(np.argmin(l[x:n + 1]))
                reached = l[pk] <= mid
            e["pd_zone"] = "premium" if (pos >= 0.5) == sell else "discount"
            swept = True
            if P.pd_need_sweep:
                f4 = frames.get("4h")
                swept = False
                if f4 is not None and len(f4):
                    f4m = ms(f4.index)
                    q = int(np.searchsorted(f4m + 4 * 3600e3, t_[pk], side="right")) - 1
                    if q >= 0:
                        swept = bool(h[pk] > f4["high"].iloc[q]) if sell else bool(l[pk] < f4["low"].iloc[q])
            e["pd_ok"] = bool(fresh or (reached and swept))
    else:
        for e in R.entries:
            e.setdefault("pd_ok", True)
            e.setdefault("pd", NAN)
            e.setdefault("pd_zone", "")
    # --- entry price (retest limit vs market) and maximum SL distance
    if tf in SESSION_TFS:
        d1 = frames.get("1d")
        d1m = ms(d1.index) if d1 is not None and len(d1) else None
        t2 = np.asarray(t, float)
        for e in R.entries:
            if not e["kind"].startswith(("SESSION", "HTF", "CONT")):
                continue
            n = int(e["i"])
            e["mkt"] = e["entry"]
            e["entry_mode"], e["retest_bars"] = P.entry_mode, P.retest_bars
            sell = e["dir"] == "SELL"
            if P.entry_mode == "retest":
                lim = (h[n] + l[n]) / 2
                if (sell and lim <= e["mkt"]) or (not sell and lim >= e["mkt"]):
                    lim = e["mkt"]
                e["entry"] = float(lim)
                fi = None
                for k in range(n + 1, min(n + P.retest_bars, N - 1) + 1):
                    if (h[k] >= lim) if sell else (l[k] <= lim):
                        fi = k
                        break
                e["fill_i"] = fi
                e["fill"] = "filled" if fi is not None else ("missed" if n + P.retest_bars <= N - 1 else "pending")
                e["hit_from"] = fi if fi is not None else None
                e["text"] = f"{tf} {e['text'].split(' · ')[0].replace(tf + ' ', '', 1)} · LIMIT {e['entry']:.5g} (signal close {e['mkt']:.5g}) · SL {e['sl']:.5g}"
                x1 = T[min(n + P.retest_bars, N - 1)]
                bias_lines.append(dict(x0=T[n], x1=x1, y=float(lim), color="#f5a623", dash="dot", width=1))
            else:
                e["fill_i"], e["fill"], e["hit_from"] = n, "filled", n + 1
            dist = abs(e["entry"] - e["sl"])
            e["sl_dist"], e["sl_cap"], e["sl_ok"] = float(dist), NAN, True
            if P.max_sl_adr > 0 and d1m is not None:
                m_ = int(np.searchsorted(d1m + 24 * 3600e3, t2[n], side="right"))
                if m_ >= 5:
                    adr = float(np.mean(d1["high"].to_numpy(float)[max(m_ - 14, 0):m_] - d1["low"].to_numpy(float)[max(m_ - 14, 0):m_]))
                    e["sl_cap"] = P.max_sl_adr * adr
                    e["sl_ok"] = bool(dist <= e["sl_cap"])
    else:
        for e in R.entries:
            e.setdefault("sl_ok", True)
            e.setdefault("fill", "filled")
    if drop:
        bias_lines[:] = [x for x in bias_lines if id(x) not in drop]
        bias_lbls[:] = [x for x in bias_lbls if id(x) not in drop]

    R.lines = bias_lines + (inv_lines if P.show_sess_inv else [])
    R.labels = htf_lbl + bias_lbls + (inv_lbls if P.show_sess_inv else [])

    # --- dots (pivot is shown only if the bar that confirms it is inside the scan window)
    for kind, arr, show in (("wick_hi", pivot_high(h, L, Rr), P.show_wick), ("wick_lo", pivot_low(l, L, Rr), P.show_wick),
                            ("body_hi", pivot_high(np.maximum(o, c), L, Rr), P.show_body),
                            ("body_lo", pivot_low(np.minimum(o, c), L, Rr), P.show_body)):
        if not show:
            continue
        for n in np.where(~np.isnan(arr))[0]:
            if inWin[n]:
                R.dots.append(dict(i=int(n) - Rr, y=float(arr[n]), kind=kind))

    # --- HTF A/V levels
    if P.show_lines:
        R.levels = {"A": np.where(inWin, S["A"], np.nan), "V": np.where(inWin, S["V"], np.nan)}

    # --- table
    last = N - 1
    d_, s_ = int(dr[last]), int(stt[last])
    side = "BEARISH" if d_ == -1 else "BULLISH" if d_ == 1 else "NONE"
    status = " (waiting BOS)" if s_ == 1 else " (confirmed)" if s_ == 2 else ""
    pair = {"15m": "W / D1 (15m entry)" if P.use_wd else "D1 / H4 (15m entry)",
            "30m": "W / D1 (30m entry)" if P.use_wd else "D1 / H4 (30m entry)", "2h": "D1 / H4 (H2 entry)",
            "4h": "D1 / H4", "1d": "W / D1", "1w": "M / W", "1M": "Q / M"}[tf]
    fmtp = lambda v: "-" if isn(v) else (f"{v:,.2f}" if abs(v) >= 1000 else f"{v:.3f}" if abs(v) >= 10 else f"{v:.5f}")
    # "Profile today": every session setup since the last Asia open, with live validity
    today_lines = []

    def _hit(e):
        sl_ = e.get("sl")
        a_ = e.get("hit_from", int(e["i"]) + 1)
        if sl_ is None or isn(sl_) or a_ is None or a_ > last or e.get("fill", "filled") != "filled":
            return False
        return bool((h[a_:last + 1] >= sl_).any()) if e["dir"] == "SELL" else bool((l[a_:last + 1] <= sl_).any())

    def _col(e, ok=True):
        if not e.get("pd_ok", True):
            return "dead", " · filtered: pullback in progress"
        if not e.get("sl_ok", True):
            return "dead", " · skipped: SL too wide"
        if e.get("fill") == "missed":
            return "dead", " · limit not filled"
        if _hit(e):
            return "dead", " · SL HIT"
        al = s_ == 2 and ((e["dir"] == "BUY" and d_ == 1) or (e["dir"] == "SELL" and d_ == -1))
        if not ok:
            return "dead", ""
        if not al:
            return "dead", " · against current bias"
        st_ = {"pending": " · LIMIT pending", "filled": " · filled" if e.get("entry_mode") == "retest" else ""}.get(e.get("fill"), "")
        return ("bull" if e["dir"] == "BUY" else "bear"), st_
    if tf in SESSION_TFS and P.show_sess:
        for e in R.entries:
            if e["kind"].startswith("HTF") and e["i"] >= today_start:
                tm = (e["time"] + step_c).tz_convert(P.tz).strftime("%H:%M")
                c_, x_ = _col(e); today_lines.append((f"{'+'.join(e['swept_htf'])} REVERSAL · {e['dir']} {'limit' if e.get('entry_mode') == 'retest' else 'entry'} {fmtp(e['entry'])} ({tm}) · sweep + CISD{x_}", c_))
            if e["kind"].startswith("CONT") and e["i"] >= today_start:
                tm = (e["time"] + step_c).tz_convert(P.tz).strftime("%H:%M")
                why = "structure break" if e.get("cont_mode") == "break" else "pullback sweep + CISD"
                c_, x_ = _col(e); today_lines.append((f"CONTINUATION · {e['dir']} {'limit' if e.get('entry_mode') == 'retest' else 'entry'} {fmtp(e['entry'])} ({tm}) · {why}{x_}", c_))
            if e["kind"].startswith("SESSION") and e["i"] >= today_start:
                tm = (e["time"] + step_c).tz_convert(P.tz).strftime("%H:%M")
                c_, x_ = _col(e, e["valid"])
                today_lines.append((f"{e['prof'].replace(' reversal', '').upper()} · {e['dir']} {'limit' if e.get('entry_mode') == 'retest' else 'entry'} {fmtp(e['entry'])} "
                                    f"({tm}) · {'VALID' if e['valid'] else 'INVALIDATED (' + ('Buy' if e['dir'] == 'BUY' else 'Sell') + ' 50% line broken)'}{x_}", c_))
        for nm, arm, sw, dn in (("SELL", armS, swS, -1), ("BUY", armB, swB, 1)):
            if arm and sw is not None and stt[last] == 2:
                today_lines.append((f"{(profS if dn == -1 else profB).replace(' reversal', '').upper()} · {nm} sweep · waiting for CISD", "orange"))
    # newest first; live (waiting) lines on top, cap to keep the card short
    wait_ = [x for x in today_lines if x[1] == "orange"]
    done_ = [x for x in today_lines if x[1] != "orange"][::-1]
    if len(done_) > 6:
        done_ = done_[:6] + [(f"+{len(done_) - 6} older setups today", "dim")]
    today_lines = wait_ + done_
    se = [e for e in R.entries if e["kind"].startswith(("SESSION", "CONT", "HTF")) and e["i"] >= today_start]
    today_txt = today_lines if today_lines else ("-" if tf not in SESSION_TFS or not P.show_sess else "none yet")
    today_col = ("dim" if not se or not se[-1]["valid"] else "bull" if se[-1]["dir"] == "BUY" else "bear")
    R.table = [
        ("HTF source", str(src[last]), "dim"),
        ("HTF date", "-" if isn(srcT[last]) else to_ts(srcT[last]).tz_convert(P.tz).strftime("%Y-%m-%d"), "dim"),
        ("HTF level", "-" if isn(srcL[last]) else f"{fmtp(float(srcL[last]))} ({_lvl_name(str(src[last]))})", "dim"),
        ("LTF BOS level", fmtp(uL[last]), "dim"),
        ("Invalidation", fmtp(uI[last]), "dim"),
        ("Bias", side + status, "bull" if d_ == 1 else "bear" if d_ == -1 else "dim"),
        ("HTF / LTF", pair, "dim"),
        ("Session entry", "Off" if not P.show_sess else "Use 30m / 15m" if tf not in SESSION_TFS else "SELL only" if (s_ == 2 and d_ == -1)
         else "BUY only" if (s_ == 2 and d_ == 1) else "Waiting for bias", "dim"),
        ("Profile today", today_txt, today_col),
    ]
    R.info = dict(dir=d_, state=s_, n=N)
    return R
