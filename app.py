"""HTF Sweep/Rejection + LTF BOS Bias - Streamlit app (port of the Pine v6 indicator)."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from streamlit.components.v1 import html as st_html

import bias_engine as be
import sidecandles
import ui
import vela_data as vd
from tfutil import drop_forming, period_end
from ui import BG, COL, GRID

st.set_page_config(page_title="HTF Bias", page_icon="🧭", layout="wide", initial_sidebar_state="collapsed")
st.markdown(ui.CSS, unsafe_allow_html=True)

TFS = ["15m", "30m", "2h", "4h", "1d", "1w", "1M"]
TZS = ["Asia/Kolkata", "Asia/Dubai", "America/New_York", "UTC", "Europe/London", "Asia/Tokyo"]
MARKETS = ["twelve:XAU/USD","twelve:EUR/USD", "twelve:GBP/USD", "twelve:NZD/USD", "PAXGUSDT", "BTCUSDT", "ETHUSDT", "Custom…"]
BOXC = {"ASIA": "#787b86", "LONDON": "#2962ff", "NEW YORK": "#089981"}
DOTC = {"wick_hi": "#ff9800", "wick_lo": "#2962ff", "body_hi": "#9c27b0", "body_lo": "#089981"}


def _ago(a: pd.Timestamp, b: pd.Timestamp) -> str:
    s = max(int((a - b).total_seconds()), 0)
    d, h, m = s // 86400, s % 86400 // 3600, s % 3600 // 60
    return f"{d}d {h}h ago" if d else f"{h}h {m}m ago" if h else f"{m}m ago"


def rgba(hex_: str, a: float) -> str:
    h = hex_.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


@st.cache_data(ttl=120, show_spinner=False)
def load(sym: str, tf: str, n: int) -> pd.DataFrame:
    return vd.get_bars(sym, tf, n)


@st.cache_data(ttl=900, show_spinner=False)
def load_htf(sym: str, tf: str, n: int) -> pd.DataFrame:
    return vd.get_bars(sym, tf, n)


try:
    vd.configure(oanda_token=st.secrets.get("OANDA_TOKEN"), oanda_env=st.secrets.get("OANDA_ENV"),
                 twelve_key=st.secrets.get("TWELVE_KEY"))
except Exception:
    pass

st.markdown('<div class="brand">HTF BIAS<span>Sweep / Rejection · LTF BOS · Session CISD</span></div>', unsafe_allow_html=True)
c_sym, c_tf, c_bias, c_btn = st.columns([1.5, 3.2, 1.3, 0.7], vertical_alignment="bottom")
with c_sym:
    preset = st.selectbox("Market", MARKETS, label_visibility="collapsed")
    symbol = st.text_input("Custom symbol", "coinbase:BTC-USD", label_visibility="collapsed") if preset == "Custom…" else preset
with c_tf:
    interval = st.segmented_control("Timeframe", TFS, default="30m", label_visibility="collapsed") or "30m"
with c_bias:
    bias_src = st.selectbox("Bias for entry filter", ["Daily / H4", "Weekly / Daily"], label_visibility="collapsed", help="Bias used to filter entries")
with c_btn:
    if st.button("↻ Refresh", width="stretch"):
        st.cache_data.clear()

with st.sidebar:
    st.header("Chart")
    n_bars = st.slider("Bars to load (chart TF)", 500, 5000, 2000, 250)
    view_bars = st.slider("Bars shown", 60, 1000, 300, 20)
    st.header("Pivots / scan")
    left = st.number_input("Pivot left bars", 1, 20, 1)
    right = st.number_input("Pivot right bars", 1, 20, 1)
    scan = st.number_input("Scan last N chart bars", 1, 500, 30,
                           help="Same as Pine: HTF signals / dots / A-V lines only inside the last N bars.")
    st.header("Show")
    show_labels = st.checkbox("Labels", False)
    show_lines = st.checkbox("HTF A/V lines", False)
    show_bos = st.checkbox("BOS line", True)
    show_inv = st.checkbox("Invalidation line", True)
    show_wick = st.checkbox("High/low dots", False)
    show_body = st.checkbox("Body A/V dots", False)
    show_entry = st.checkbox("Entry sweeps (H4 / H2)", True)
    st.header("7H session entry (30m / 15m chart)")
    show_sess = st.checkbox("Session sweep + CISD entries", True)
    use_oc = st.checkbox("OC rejection as a bias source (open-close level)", True)
    show_box = st.checkbox("Session boxes", False)
    side_on = st.checkbox("Side candles: 7H sessions (30m / 15m chart)", False,
                          help="Previous day's New York candle + today's Asia, London and New York 7H candles, drawn on the right.")
    side_place = st.selectbox("Side candles placement", ["Inside chart", "Right panel"], disabled=not side_on)
    side_w = st.slider("Side candles spacing (% of chart width)", 8, 35, 8, disabled=not side_on) / 100
    side_body = st.slider("Side candle body width (chart bars)", 1, 20, 6, disabled=not side_on)
    side_ext = st.checkbox("Extend session highs / lows across the chart", False, disabled=not side_on)
    side_sweep = st.checkbox("Sweep lines on side candles (session took out the previous session's high / low)", True, disabled=not side_on)
    show_htf_sweep = st.checkbox("H4 / H2 sweep reversal entries (15m / 30m CISD)", True)
    htf_sources = tuple(st.multiselect("Candles that count as a sweep", ["H4", "H2"], default=["H4", "H2"]))
    show_cont = st.checkbox("Continuation entries (break → pullback sweep → CISD)", True)
    cont_mode = "break" if st.selectbox("Continuation trigger", ["Structure break (no CISD)", "Pullback sweep + CISD"]).startswith("Structure") else "cisd"
    cont_pivot = st.slider("Continuation swing size (bars each side)", 1, 5, 2,
                           help="1 = tiny 3-candle swings (more signals, more fakes). 2 = default. Bigger = only clean pullbacks.")
    cont_window = st.number_input("Continuation: bars allowed after the break", 5, 300, 96 if interval == "15m" else 48, key=f"cw_{interval}")
    pd_filter = st.checkbox("Premium / discount filter (sells only in premium, buys only in discount)", False)
    pd_range = st.selectbox("Premium/discount range", ["Daily", "H4", "Weekly"], disabled=not pd_filter,
                            help="Range = previous closed candle + the current one. 50% line = equilibrium. A sell is blocked while a pullback up from the range low has not yet reached the 50% line (buys mirror it).")
    pd_need_sweep = st.checkbox("Pullback must also sweep the previous H4 high/low", False, disabled=not pd_filter)
    pd_fresh_bars = st.slider("New low/high = made within last N bars", 1, 20, 6, disabled=not pd_filter)
    pd_fresh_zone = st.slider("... or entry within the outer % of the range", 0, 40, 15, 5, disabled=not pd_filter) / 100
    entry_mode = st.selectbox("Entry price", ["Market (signal close)", "Retest (limit at signal candle midpoint)"])
    retest_bars = st.number_input("Limit stays valid (bars)", 1, 30, 8 if interval == "15m" else 4, key=f"rb_{interval}")
    max_sl_adr = st.slider("Max SL distance (% of avg daily range, 0 = off)", 0, 100, 0, 5) / 100
    ny_clock = st.checkbox("Follow New York clock", False)
    lon_only = st.checkbox("New York checks London only", True)
    max_cisd = st.slider("Max candles after sweep for CISD", 1, 30, 12 if interval == "15m" else 6, key=f"mc_{interval}",
                         help="6 x 30m = 12 x 15m = 3 hours.")
    req_body = st.checkbox("CISD candle body at least 40%", True)
    sl_buf = st.number_input("SL buffer (price)", 0.0, 1000.0, 0.0, format="%.5f")
    show_sess_inv = st.checkbox("7H session 50% invalidation lines", False)
    check_validity = st.checkbox("Use the 7H 50% line to validate setups (off = every sweep + CISD is valid)", True)
    hide_invalid = st.checkbox("Hide setups whose 7H 50% line is invalidated", True)
    show_tp = st.checkbox("Show target", False)
    rr = st.number_input("Target (x SL distance)", 0.5, 20.0, 2.0, 0.5)
    tz = st.selectbox("Display timezone", TZS, index=0)

P = be.Params(left=int(left), right=int(right), scan_bars=int(scan), show_labels=show_labels, show_lines=show_lines,
              show_bos=show_bos, show_inv=show_inv, show_wick=show_wick, show_body=show_body, show_entry=show_entry,
              show_sess=show_sess, show_box=show_box, use_wd=bias_src == "Weekly / Daily", ny_clock=ny_clock,
              lon_only=lon_only, max_cisd=int(max_cisd), req_body=req_body, sl_buf=float(sl_buf), show_tp=show_tp, show_sess_inv=show_sess_inv, hide_invalid=hide_invalid, check_validity=check_validity, entry_mode="retest" if entry_mode.startswith("Retest") else "market", retest_bars=int(retest_bars), max_sl_adr=float(max_sl_adr), use_oc=use_oc, pd_filter=pd_filter, pd_need_sweep=pd_need_sweep, pd_fresh_bars=int(pd_fresh_bars), pd_fresh_zone=float(pd_fresh_zone), pd_range={"Daily": "1d", "H4": "4h", "Weekly": "1w"}[pd_range], show_cont=show_cont, show_htf_sweep=show_htf_sweep, htf_sources=htf_sources, cont_mode=cont_mode, cont_pivot=int(cont_pivot), cont_window=int(cont_window),
              rr=float(rr), tz=tz)

try:
    with st.spinner("Loading candles…"):
        n_chart = min(n_bars, 400) if interval == "1w" else min(n_bars, 150) if interval == "1M" else n_bars
        raw = load(symbol, interval, n_chart)
        frames_raw = {"4h": ("4h", 1500), "1d": ("1d", 1500), "1w": ("1w", 600)}
        if interval in ("15m", "30m"):
            frames_raw["2h"] = ("2h", 800)
        if interval in ("1w", "1M"):
            frames_raw["1M"] = ("1M", 150)
        frames = {k: (raw if tf == interval else load_htf(symbol, tf, lim)) for k, (tf, lim) in frames_raw.items()}
except vd.DataError as e:
    st.error(str(e))
    st.stop()

now = pd.Timestamp.now(tz="UTC")
chart = drop_forming(raw, interval, now)                       # engine works on closed bars only (Pine isconfirmed)
frames = {k: drop_forming(v, k, now) for k, v in frames.items()}
if interval == "4h":
    frames["4h"] = chart
if interval in ("1d", "1w", "1M"):
    frames[interval] = chart
if "1M" in frames:
    frames["3M"] = be.quarterly(frames["1M"])
if len(chart) < (30 if interval in ("1w", "1M") else 100) or min(len(v) for v in frames.values()) < (4 if "3M" in frames else 10):
    st.warning("Not enough candles returned.")
    st.stop()

R = be.run(chart, interval, frames, P)
T, N = R.T, len(R.T)
lo_i = max(0, N - view_bars)
step = be.STEP[interval]


def tx(i):
    return T[i] if i < N else T[-1] + step * (i - N + 1)


vb = chart.iloc[lo_i:]
has_vol = float(vb["volume"].sum()) > 0
fig = make_subplots(rows=2 if has_vol else 1, cols=1, shared_xaxes=True, vertical_spacing=0.015,
                    row_heights=[0.8, 0.2] if has_vol else [1.0])
fig.add_trace(go.Candlestick(
    x=T[lo_i:], open=vb["open"], high=vb["high"], low=vb["low"], close=vb["close"],
    increasing_line_color=COL["bull"], increasing_fillcolor=COL["bull"],
    decreasing_line_color=COL["bear"], decreasing_fillcolor=COL["bear"], showlegend=False), row=1, col=1)
if has_vol:
    fig.add_trace(go.Bar(x=T[lo_i:], y=vb["volume"], showlegend=False, hoverinfo="skip",
                         marker_color=[rgba(COL["bull"] if c >= o else COL["bear"], 0.55)
                                       for o, c in zip(vb["open"], vb["close"])]), row=2, col=1)
t_lo = T[lo_i]
shapes, notes = [], []
for b in R.boxes:
    if b["end"] < lo_i:
        continue
    c = BOXC[b["name"]]
    x0 = T[max(b["start"], lo_i)]
    shapes.append(dict(type="rect", x0=x0, x1=tx(b["end"] + 1), y0=b["low"], y1=b["high"], xref="x", yref="y",
                       fillcolor=rgba(c, 0.10), line=dict(color=rgba(c, 0.5), width=1), layer="below"))
    notes.append(dict(x=tx((max(b["start"], lo_i) + b["end"]) // 2), y=b["high"], text=b["name"], showarrow=False,
                      yshift=10, font=dict(color=c, size=10)))
for ln in R.lines:
    if ln["x1"] < t_lo:
        continue
    shapes.append(dict(type="line", x0=max(ln["x0"], t_lo), x1=ln["x1"], y0=ln["y"], y1=ln["y"], xref="x", yref="y",
                       line=dict(color=ln["color"], width=ln["width"], dash=ln["dash"])))
for lb in R.labels:
    if lb["x"] < t_lo:
        continue
    up = lb.get("up")
    notes.append(dict(x=lb["x"], y=lb["y"], text=lb["text"], showarrow=False,
                      yshift=0 if up is None else (-16 if up else 16) * (1 + lb["text"].count("<br>") * 0.9),
                      xanchor="left" if lb.get("left") else "center",
                      font=dict(color=lb["color"], size=lb["size"]), bgcolor=lb["bg"], borderpad=2))
for kind in DOTC:
    pts = [d for d in R.dots if d["kind"] == kind and d["i"] >= lo_i]
    if pts:
        hollow = kind.startswith("body")
        fig.add_trace(go.Scatter(x=[T[d["i"]] for d in pts], y=[d["y"] for d in pts], mode="markers", showlegend=False,
                                 hoverinfo="skip",
                                 marker=dict(size=7 if hollow else 8, color=DOTC[kind], symbol="circle-open" if hollow else "circle",
                                             line=dict(width=1.5, color=DOTC[kind]))), row=1, col=1)
for key, col in (("A", COL["bear"]), ("V", COL["bull"])):
    if key in R.levels:
        fig.add_trace(go.Scatter(x=T[lo_i:], y=R.levels[key][lo_i:], mode="lines", showlegend=False, hoverinfo="skip",
                                 line=dict(color=rgba(col, 0.6), width=1.5)), row=1, col=1)

last, last_o = float(chart["close"].iloc[-1]), float(chart["open"].iloc[-1])
lc = COL["bull"] if last >= last_o else COL["bear"]
shapes.append(dict(type="line", xref="paper", x0=0, x1=1, yref="y", y0=last, y1=last, line=dict(color=lc, width=1, dash="dot")))
notes.append(dict(xref="paper", x=1, y=last, yref="y", text=f"<b>{ui.pf(last)}</b>", showarrow=False, xanchor="left",
                  font=dict(color="#ffffff", size=11), bgcolor=lc, borderpad=3))
hi_, lo_ = float(vb["high"].max()), float(vb["low"].min())
pad = (hi_ - lo_) * 0.08
fig.update_layout(template="plotly_dark", height=780 if has_vol else 700, margin=dict(l=4, r=78, t=6, b=6),
                  shapes=shapes, annotations=notes, showlegend=False, dragmode="pan", hovermode="x",
                  paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color="#b2b5be", size=11), xaxis_rangeslider_visible=False)
fig.update_xaxes(range=[t_lo, tx(N + 6)], showgrid=True, gridcolor=GRID, zeroline=False, showspikes=True,
                 spikemode="across", spikecolor="#758696", spikethickness=1, spikedash="dot",
                 rangebreaks=ui.gap_breaks(T, step, lo_i))
fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False, side="right", showspikes=True, spikemode="across",
                 spikecolor="#758696", spikethickness=1, spikedash="dot")
fig.update_yaxes(range=[lo_ - pad, hi_ + pad], row=1, col=1)
if side_on and interval in be.SESSION_TFS:
    try:
        if side_place == "Inside chart":
            ok_ = sidecandles.add_inline_candles(fig, go, chart, step, t_lo, COL["bull"], COL["bear"], view_bars,
                                                 width=side_w, extend=side_ext, ny_clock=ny_clock,
                                                 sweeps=side_sweep, lon_only=lon_only, body=side_body)
        else:
            ok_ = sidecandles.add_side_candles(fig, go, chart, step, t_lo, COL["bull"], COL["bear"], GRID,
                                               width=max(side_w, 0.12), extend=side_ext, ny_clock=ny_clock,
                                               has_vol=has_vol, sweeps=side_sweep, lon_only=lon_only)
        if not ok_:
            st.caption("Side candles: not enough session data yet.")
    except Exception as ex:                       # display-only feature: never break the page
        st.caption(f"Side candles unavailable: {type(ex).__name__}")
elif side_on:
    st.caption("Side candles show on the 30m / 15m chart only.")

# ---------------------------------------------------------------- dashboard above the chart
def _val(v):
    if isinstance(v, list):
        return "<br>".join(f'<span style="color:{COL[c]}">{ui.esc(t)}</span>' for t, c in v)
    return ui.esc(v).replace(chr(10), "<br>")


cards = "".join(
    f'<div class="card"><div class="lbl">{ui.esc(k)}</div><div class="val" style="color:{COL[c]}">{_val(v)}</div></div>'
    for k, v, c in R.table)
st.markdown(f'<div class="grid">{cards}</div>', unsafe_allow_html=True)
valid_entries = [x for x in R.entries if x.get("valid", True) and x.get("pd_ok", True) and x.get("sl_ok", True) and x.get("fill") != "missed"]
if valid_entries:
    e = valid_entries[-1]
    ago = _ago(now, T[e["i"]] + step)
    col = COL["bull"] if "BUY" in e["kind"] else COL["bear"]
    st.markdown(f'<div class="grid3"><div class="card live"><div class="lbl">Latest entry signal</div>'
                f'<div class="val" style="color:{col}">{ui.esc(e["kind"])} · {(T[e["i"]] + step).tz_convert(tz):%d %b %H:%M}</div>'
                f'<div class="sub">{ui.esc(e["text"])} · {ago}</div></div></div>', unsafe_allow_html=True)
close_ms = int(period_end(raw.index[-1], interval).timestamp() * 1000)
st_html(ui.legend_countdown_html(symbol, interval, raw, close_ms), height=40)
st.plotly_chart(fig, width="stretch", config=dict(scrollZoom=True, displaylogo=False, displayModeBar="hover",
                                                  modeBarButtonsToRemove=["lasso2d", "select2d", "autoScale2d"]))
st.caption(f"{symbol} · {interval} · closed bars only · last closed bar {T[-1].tz_convert(tz):%d %b %Y %H:%M} ({tz}). "
           "Marks only appear inside the 'Scan last N bars' window (sidebar), exactly like the Pine script.")
