"""Python port of the 30-minute session sweep + CISD portion of HTF_LTF_Bias_v9.

Signals are evaluated only on completed 30m candles. HTF bias is derived from
completed HTF bars using the source script's sweep/rejection, body-pivot, BOS,
invalidation and flip concepts. Validate timestamps against TradingView before
using alerts in a live trading workflow.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import pandas as pd
import numpy as np

@dataclass
class EngineConfig:
    bias_model: str = "Weekly / Daily"
    left_bars: int = 1
    right_bars: int = 1
    scan_bars: int = 30
    max_cisd: int = 6
    require_body: bool = True
    sl_buffer: float = 0.0
    rr: float = 2.0
    ny_clock: bool = False
    london_only: bool = True


def _pivot(values: pd.Series, i: int, left: int, right: int, high: bool):
    c = i - right
    if c < left or i >= len(values):
        return None
    w = values.iloc[c-left:c+right+1].astype(float)
    v = float(values.iloc[c])
    if high and v == w.max() and (w == v).sum() == 1:
        return v, c
    if not high and v == w.min() and (w == v).sum() == 1:
        return v, c
    return None


def compute_bias_state(bos_bars: pd.DataFrame, source_bars: pd.DataFrame, left=1, right=1, scan_bars=30, bos_minutes=1440, source_minutes=10080) -> pd.DataFrame:
    """Run the Pine bias engine on its BOS timeframe with a separate sweep HTF.

    Weekly/Daily: BOS bars are Daily, source bars Weekly.
    Daily/H4: BOS bars are H4, source bars Daily.
    The source sweep/rejection is consumed only when a new source candle begins,
    and the resulting state is exposed after the BOS candle closes.
    """
    d=bos_bars.copy().sort_index(); src=source_bars.copy().sort_index()
    cols=["dir","state","source","source_time","bos_level","invalidation"]
    if d.empty or src.empty: return pd.DataFrame(columns=cols)
    if d.index.tz is None: d.index=d.index.tz_localize("UTC")
    if src.index.tz is None: src.index=src.index.tz_localize("UTC")
    # Source HTF sweep/rejection events. A/V pivots are source-timeframe body pivots.
    so,sh,sl,sc=[src[x].astype(float).to_numpy() for x in ("open","high","low","close")]
    sbh=np.maximum(so,sc); sbl=np.minimum(so,sc)
    a=v=None; events=[]
    for j in range(len(src)):
        sw_h=j>0 and sh[j]>sh[j-1] and sc[j]<sh[j-1]
        sw_l=j>0 and sl[j]<sl[j-1] and sc[j]>sl[j-1]
        rej_a=a is not None and sh[j]>=a and sbh[j]<a
        rej_v=v is not None and sl[j]<=v and sbl[j]>v
        events.append((bool(sw_h or rej_a),bool(sw_l or rej_v),
                       ("High sweep + A rejection" if sw_h and rej_a else "High sweep" if sw_h else "A rejection") if sw_h or rej_a else
                       ("Low sweep + V rejection" if sw_l and rej_v else "Low sweep" if sw_l else "V rejection"),src.index[j]))
        ph=_pivot(pd.Series(sbh),j,left,right,True); pl=_pivot(pd.Series(sbl),j,left,right,False)
        if ph is not None: a=ph[0]
        if pl is not None: v=pl[0]
    o,h,l,c=[d[x].astype(float).to_numpy() for x in ("open","high","low","close")]
    body_hi=np.maximum(o,c); body_lo=np.minimum(o,c)
    ph=[_pivot(pd.Series(body_hi),i,left,right,True) for i in range(len(d))]
    pl=[_pivot(pd.Series(body_lo),i,left,right,False) for i in range(len(d))]
    a_lvl=v_lvl=None; a_idx=v_idx=None
    dirn=0; state=0; source="None"; source_time=None; use_lvl=use_inv=None
    s_inv=b_inv=None; s_dead=b_dead=False; s_lvl=b_lvl=None
    s_time=b_time=None
    last_source_bar=None; prev_hi_time=prev_lo_time=None
    period_hi=period_lo=None; period_hi_time=period_lo_time=None
    rows=[]
    src_ns=src.index.asi8
    for i,t in enumerate(d.index):
        # Track the prior source-period high/low timestamps, matching Pine's pHiT/pLoT.
        cur=int(np.searchsorted(src_ns,t.value,side="right")-1)
        source_changed=cur>=0 and cur!=last_source_bar
        if source_changed:
            if last_source_bar is not None:
                prev_hi_time=period_hi_time; prev_lo_time=period_lo_time
            last_source_bar=cur
            period_hi=float(h[i]); period_lo=float(l[i]); period_hi_time=t; period_lo_time=t
        elif period_hi is None:
            period_hi=float(h[i]); period_lo=float(l[i]); period_hi_time=t; period_lo_time=t
        else:
            if h[i]>period_hi: period_hi=float(h[i]); period_hi_time=t
            if l[i]<period_lo: period_lo=float(l[i]); period_lo_time=t
        if source_changed:
            closed=cur-1
            fresh=False
            if closed>=0:
                bear,bull,txt,st=events[closed]
                if bear != bull and i >= max(0,len(d)-scan_bars) and not (state==2 and dirn==(-1 if bear else 1)):
                    dirn=-1 if bear else 1; state=1; source=txt; source_time=st; use_lvl=use_inv=None; fresh=True
        else: fresh=False
        if s_inv is not None and c[i]>s_inv: s_dead=True
        if b_inv is not None and c[i]<b_inv: b_dead=True
        if state==2 and use_inv is not None and ((dirn==-1 and c[i]>use_inv) or (dirn==1 and c[i]<use_inv)):
            flip=-dirn; leg=body_lo[i] if flip==1 else body_hi[i]
            for j in range(i-1,max(-1,i-500),-1):
                x=body_lo[j] if flip==1 else body_hi[j]
                if (flip==1 and x<=leg) or (flip==-1 and x>=leg): leg=x
            dirn=flip; source="Opposite BOS (flip)"; source_time=t; use_lvl=use_inv; use_inv=leg
        dn=v_lvl is not None and c[i]<v_lvl
        up=a_lvl is not None and c[i]>a_lvl
        if dn:
            start=max(0,(v_idx if v_idx is not None else i))
            s_lvl=v_lvl; s_inv=float(np.max(body_hi[start:i+1])); s_dead=False; s_time=t; v_lvl=None
        if up:
            start=max(0,(a_idx if a_idx is not None else i))
            b_lvl=a_lvl; b_inv=float(np.min(body_lo[start:i+1])); b_dead=False; b_time=t; a_lvl=None
        if state==1:
            ok_bear=dirn==-1 and not s_dead and (dn or (fresh and s_time is not None and prev_hi_time is not None and s_time>=prev_hi_time))
            ok_bull=dirn==1 and not b_dead and (up or (fresh and b_time is not None and prev_lo_time is not None and b_time>=prev_lo_time))
            if ok_bear or ok_bull:
                state=2; use_lvl=s_lvl if ok_bear else b_lvl; use_inv=s_inv if ok_bear else b_inv
        if ph[i] is not None: a_lvl=ph[i][0]; a_idx=ph[i][1]
        if pl[i] is not None: v_lvl=pl[i][0]; v_idx=pl[i][1]
        rows.append((dirn,state,source,source_time,use_lvl,use_inv))
    out=pd.DataFrame(rows,index=d.index,columns=cols)
    out.index=out.index+pd.Timedelta(minutes=bos_minutes)
    return out


def _session_name(ts, ny_clock):
    tz="America/New_York" if ny_clock else "Asia/Kolkata"
    t=ts.tz_convert(tz) if ts.tzinfo else ts.tz_localize("UTC").tz_convert(tz)
    minute=t.hour*60+t.minute
    if ny_clock:
        if minute>=19*60 or minute<2*60: return "Asia"
        if 2*60<=minute<9*60: return "London"
        if 9*60<=minute<16*60: return "New York"
    else:
        if 270<=minute<690: return "Asia"
        if 690<=minute<1110: return "London"
        if minute>=1110 or minute<90: return "New York"
    return "Off-session"


def _completed_only(df: pd.DataFrame, interval_minutes=30):
    d=df.copy().sort_index()
    if d.index.tz is None: d.index=d.index.tz_localize("UTC")
    now=pd.Timestamp.now(tz="UTC")
    # Twelve Data timestamps mark candle opens. Exclude the still-forming bar.
    return d.loc[d.index + pd.Timedelta(minutes=interval_minutes) <= now]


def _safe_int(value, default=0):
    """Convert nullable pandas/numpy values without raising on NaN/None."""
    try:
        if pd.isna(value):
            return default
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def run_cisd(m30: pd.DataFrame, bias_bars: pd.DataFrame, config: EngineConfig):
    d=_completed_only(m30,30)
    if d.empty: return pd.DataFrame(), {"status":"No completed 30m candles", "bias":"NONE"}
    bias=bias_bars.copy().sort_index()
    if d.index.tz is None: d.index=d.index.tz_localize("UTC")
    if not bias.empty and bias.index.tz is None: bias.index=bias.index.tz_localize("UTC")
    # Map the most recently completed bias-engine bar to each 30m bar.
    b=bias.reindex(d.index,method="ffill") if not bias.empty else pd.DataFrame(index=d.index)
    out=d.copy()
    for col in ["dir","state","source","source_time","bos_level","invalidation"]:
        out[col] = b[col] if col in b else (0 if col in ("dir", "state") else None)
    # reindex/ffill can leave NaN before the first completed HTF bias bar.
    # Treat that interval as neutral bias, not as a fatal conversion error.
    out["dir"] = pd.to_numeric(out["dir"], errors="coerce").fillna(0).astype(int)
    out["state"] = pd.to_numeric(out["state"], errors="coerce").fillna(0).astype(int)
    out["source"] = out["source"].fillna("None")
    # Session high/low ranges. Keep completed range values, reset at each session open.
    sess=[]; aH=aL=lH=lL=nH=nL=np.nan
    for ts,row in out.iterrows():
        sn=_session_name(ts,config.ny_clock); sess.append(sn)
        new=(len(sess)==1 or sn!=sess[-2])
        hi=float(row.high); lo=float(row.low)
        if sn=="Asia":
            if new: aH,aL=hi,lo
            else: aH=max(aH,hi) if not np.isnan(aH) else hi; aL=min(aL,lo) if not np.isnan(aL) else lo
        elif sn=="London":
            if new: lH,lL=hi,lo
            else: lH=max(lH,hi) if not np.isnan(lH) else hi; lL=min(lL,lo) if not np.isnan(lL) else lo
        elif sn=="New York":
            if new: nH,nL=hi,lo
            else: nH=max(nH,hi) if not np.isnan(nH) else hi; nL=min(nL,lo) if not np.isnan(nL) else lo
    out["session"]=sess
    # Recompute references in chronological order using Pine's session selection.
    refsH=[]; refsL=[]; aH=aL=lH=lL=nH=nL=np.nan; prev=""
    for (ts,row),sn in zip(out.iterrows(),sess):
        hi=float(row.high); lo=float(row.low); new=sn!=prev
        if sn=="Asia":
            if new: aH,aL=hi,lo
            else: aH=max(aH,hi); aL=min(aL,lo)
        elif sn=="London":
            if new: lH,lL=hi,lo
            else: lH=max(lH,hi); lL=min(lL,lo)
        elif sn=="New York":
            if new: nH,nL=hi,lo
            else: nH=max(nH,hi); nL=min(nL,lo)
        if sn=="Asia": rh,rl=nH,nL
        elif sn=="London": rh,rl=aH,aL
        elif sn=="New York":
            rh=(lH if config.london_only else max(aH,lH)) if not np.isnan(lH) else np.nan
            rl=(lL if config.london_only else min(aL,lL)) if not np.isnan(lL) else np.nan
        else: rh,rl=lH,lL
        refsH.append(rh); refsL.append(rl); prev=sn
    out["ref_high"]=refsH; out["ref_low"]=refsL
    # CISD run-open tracking and armed sweep state.
    bull_run_open=bear_run_open=np.nan; armS=armB=False
    cisdS=cisdB=extS=extB=np.nan; swS=swB=None; profS=profB=""
    signals=[]; statuses=[]
    for i,(ts,row) in enumerate(out.iterrows()):
        o,h,l,c=map(float,(row.open,row.high,row.low,row.close))
        po,pc=(map(float,(out.iloc[i-1]["open"],out.iloc[i-1]["close"])) if i else (np.nan,np.nan))
        if c>o and (i==0 or pc<=po or np.isnan(bull_run_open)): bull_run_open=o
        if c<o and (i==0 or pc>=po or np.isnan(bear_run_open)): bear_run_open=o
        row_dir = _safe_int(row.get("dir", 0))
        row_state = _safe_int(row.get("state", 0))
        allow_sell = row_dir == -1 and row_state == 2
        allow_buy = row_dir == 1 and row_state == 2
        rh,rl=row.ref_high,row.ref_low; sn=row.session
        solid=(not config.require_body) or (h>l and abs(c-o)/(h-l)>=0.4)
        sig=None
        if allow_sell and pd.notna(rh) and h>rh and c<rh:
            armS=True; profS=f"{sn} reversal"; swS=i; extS=h; cisdS=o if c>o else (bull_run_open if pd.notna(bull_run_open) else l)
        if allow_buy and pd.notna(rl) and l<rl and c>rl:
            armB=True; profB=f"{sn} reversal"; swB=i; extB=l; cisdB=o if c<o else (bear_run_open if pd.notna(bear_run_open) else h)
        if armS:
            extS=max(extS,h)
            if i-swS>config.max_cisd or not allow_sell: armS=False
        if armB:
            extB=min(extB,l)
            if i-swB>config.max_cisd or not allow_buy: armB=False
        if armS and i>swS and c<cisdS and c<o and solid:
            sl=extS+config.sl_buffer; risk=sl-c
            sig={"side":"SELL","session":profS,"entry":c,"stop_loss":sl,"take_profit":c-config.rr*risk,"rr":config.rr,"timestamp":ts,"bias_model":config.bias_model,"bias":"BEARISH","source":row.source,"signal_bar":i,"sweep_bar":swS,"cisd_level":cisdS}
            armS=False
        if armB and i>swB and c>cisdB and c>o and solid:
            sl=extB-config.sl_buffer; risk=c-sl
            sig={"side":"BUY","session":profB,"entry":c,"stop_loss":sl,"take_profit":c+config.rr*risk,"rr":config.rr,"timestamp":ts,"bias_model":config.bias_model,"bias":"BULLISH","source":row.source,"signal_bar":i,"sweep_bar":swB,"cisd_level":cisdB}
            armB=False
        signals.append(sig); statuses.append("BUY signal" if sig and sig["side"]=="BUY" else "SELL signal" if sig else "Armed — waiting for CISD" if armS or armB else "Waiting for session sweep" if allow_sell or allow_buy else "Waiting for confirmed HTF bias")
    out["signal"]=signals; out["status"]=statuses
    latest=out.iloc[-1]
    latest_dir = _safe_int(latest.get("dir", 0))
    bias_txt="BEARISH" if latest_dir == -1 else "BULLISH" if latest_dir == 1 else "NONE"
    return out,{"status":latest.status,"bias":bias_txt,"source":latest.source,"session":latest.session,"model":config.bias_model,"last_closed":out.index[-1]}

