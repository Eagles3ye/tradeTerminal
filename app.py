import os
from datetime import date, datetime, timedelta, timezone
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_provider import TwelveDataClient
from telegram_alerts import TelegramAlerter, build_signal_message

st.set_page_config(page_title="Eagle Trading Terminal", page_icon="📈", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {font-family:Inter,sans-serif}
.stApp {background:#080d18;color:#e7edf7}
[data-testid="stSidebar"] {background:#0d1524;border-right:1px solid #1d2b40}
[data-testid="stHeader"] {background:rgba(8,13,24,.92)}
.block-container {padding-top:1.1rem;max-width:1680px}
.hero {background:linear-gradient(115deg,#12243a,#101a2c 60%,#132b32);
border:1px solid #263c55;border-radius:18px;padding:20px 24px;margin-bottom:16px}
.eyebrow {color:#82a2bf;font-size:10px;letter-spacing:2.2px;font-weight:800}
.hero-title {font-size:27px;font-weight:800;color:#f2f6fc;margin:4px 0}
.hero-sub {color:#9eb1c8;font-size:12px}
.panel {background:#101a2b;border:1px solid #22334b;border-radius:14px;padding:14px 16px}
.panel-label {color:#8da3bf;font-size:10px;letter-spacing:1.1px;font-weight:800}
.panel-value {color:#f1f5fc;font-size:21px;font-weight:800;margin-top:7px}
.small-note {color:#8297b2;font-size:11px}
div[data-testid="stMetric"] {background:#101a2b;border:1px solid #22334b;padding:12px 14px;border-radius:13px}
div[data-testid="stMetricLabel"] {color:#8da3bf}
div[data-testid="stMetricValue"] {color:#f2f6fc}
.stButton>button {border-radius:9px;font-weight:700;min-height:2.55rem}
.stTabs [data-baseweb="tab"] {color:#9db0c8;font-weight:600}
.stTabs [aria-selected="true"] {color:#f5f7fb!important}
hr {border-color:#223149}
</style>
""", unsafe_allow_html=True)

def secret_or_env(name, default=""):
    try:
        return st.secrets.get(name, os.getenv(name, default))
    except Exception:
        return os.getenv(name, default)

# Sidebar controls
with st.sidebar:
    st.markdown("## ◈ EAGLE TERMINAL")
    st.caption("MULTI-TIMEFRAME STRATEGY WORKSPACE")
    st.divider()
    page = st.radio("WORKSPACE", ["Overview", "Chart & data", "Telegram alerts", "Strategy settings"], label_visibility="collapsed")
    st.divider()
    st.markdown("#### MARKET DATA")
    api_key = st.text_input("Twelve Data API key", value=secret_or_env("TWELVE_DATA_API_KEY"), type="password")
    symbol = st.text_input("Symbol", "EUR/USD")
    intervals = {
        "30 minutes":"30min", "2 hours":"2h", "4 hours":"4h",
        "1 day":"1day", "1 week":"1week", "1 month":"1month",
        "15 minutes":"15min", "1 hour":"1h"
    }
    tf_label = st.selectbox("Chart timeframe", list(intervals), index=0)
    interval = intervals[tf_label]
    period = st.selectbox("Historical data", ["1 month","3 months","6 months","1 year"], index=2)
    days = {"1 month":30,"3 months":90,"6 months":183,"1 year":365}[period]
    end_date = date.today()
    start_date = end_date - timedelta(days=days)
    data_tz = st.selectbox("Data timezone", ["UTC","Asia/Dubai","America/New_York","Asia/Kolkata"])
    fetch = st.button("↻ Fetch market data", type="primary", use_container_width=True)
    st.divider()
    st.caption("DATA: TWELVE DATA · EXECUTION: DISABLED")

if "ohlc" not in st.session_state:
    st.session_state.ohlc = None
    st.session_state.request_info = None
if "telegram_test" not in st.session_state:
    st.session_state.telegram_test = None

if fetch:
    if not api_key.strip():
        st.error("Add your Twelve Data API key in the sidebar.")
    else:
        try:
            with st.spinner("Loading candles from Twelve Data…"):
                client = TwelveDataClient(api_key)
                candles = client.fetch_time_series(symbol.strip(), interval, start_date, end_date, data_tz, max_points=5000)
                st.session_state.ohlc = candles
                st.session_state.request_info = {
                    "symbol":symbol.strip().upper(),"interval":interval,
                    "timeframe":tf_label,"timezone":data_tz,"period":period
                }
            st.toast(f"Loaded {len(candles):,} candles", icon="✅")
        except Exception as e:
            st.error(f"Market data error: {e}")

df = st.session_state.ohlc
req = st.session_state.request_info

st.markdown("""
<div class="hero">
 <div class="eyebrow">EAGLE EYE SYSTEMS · STRATEGY RESEARCH</div>
 <div class="hero-title">HTF Sweep / Rejection <span style="color:#55d6ae">×</span> LTF BOS Bias</div>
 <div class="hero-sub">Multi-timeframe market structure · Session liquidity sweeps · 30m CISD · Telegram notifications</div>
</div>
""", unsafe_allow_html=True)

if df is not None and len(df):
    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df)>1 else last
    pct = (float(last.close)/float(prev.close)-1)*100 if float(prev.close) else 0
    cols = st.columns(4)
    cols[0].metric("LAST CLOSE", f"{float(last.close):,.5f}", f"{pct:+.2f}%")
    cols[1].metric("CANDLES", f"{len(df):,}")
    cols[2].metric("TIMEFRAME", req["timeframe"])
    cols[3].metric("DATA SOURCE", "TWELVE DATA")
else:
    cols=st.columns(4)
    cols[0].metric("LAST CLOSE","—")
    cols[1].metric("CANDLES","—")
    cols[2].metric("TIMEFRAME",tf_label)
    cols[3].metric("DATA SOURCE","TWELVE DATA")

if page == "Overview":
    st.markdown("### Strategy overview")
    a,b,c = st.columns([1.2,1,1])
    with a:
        st.markdown('<div class="panel"><div class="panel-label">BIAS MODEL</div><div class="panel-value">W / D1 or D1 / H4</div><div class="small-note">Selectable entry filter for 30-minute CISD</div></div>', unsafe_allow_html=True)
    with b:
        st.markdown('<div class="panel"><div class="panel-label">SIGNAL ENGINE</div><div class="panel-value">Parity build pending</div><div class="small-note">No placeholder signals are generated</div></div>', unsafe_allow_html=True)
    with c:
        st.markdown('<div class="panel"><div class="panel-label">TELEGRAM</div><div class="panel-value">Configurable</div><div class="small-note">Test delivery from Alerts page</div></div>', unsafe_allow_html=True)
    st.markdown("### Workspace")
    x,y = st.columns([1.6,1])
    with x:
        st.markdown("**Market chart**")
        if df is not None and len(df):
            fig=go.Figure(go.Candlestick(x=df.index,open=df.open,high=df.high,low=df.low,close=df.close,
                increasing_line_color="#22c997",decreasing_line_color="#f05c70",
                increasing_fillcolor="#22c997",decreasing_fillcolor="#f05c70"))
            fig.update_layout(template="plotly_dark",height=470,paper_bgcolor="#080d18",plot_bgcolor="#080d18",
                margin=dict(l=5,r=5,t=10,b=5),xaxis_rangeslider_visible=False,
                font=dict(family="Inter",color="#c4d1e3"),hovermode="x unified")
            fig.update_xaxes(gridcolor="#1c2a40")
            fig.update_yaxes(gridcolor="#1c2a40",side="right")
            st.plotly_chart(fig,use_container_width=True)
        else:
            st.info("Fetch Twelve Data candles from the sidebar to populate the chart.")
    with y:
        st.markdown("**Strategy modules from your Pine Script**")
        modules=[
            "HTF sweep / A-V rejection",
            "Body pivot and LTF BOS",
            "Bull / bear bias state machine",
            "BOS invalidation and flip",
            "H2 / H4 sweep entries",
            "Asia / London / New York ranges",
            "30-minute session sweep + CISD",
        ]
        for m in modules: st.markdown(f"◈ {m}")
        st.warning("The Python strategy engine still needs porting and bar-by-bar parity validation. Signals and performance figures remain disabled until then.")

elif page == "Chart & data":
    st.markdown("### Chart & OHLC data")
    if df is None or df.empty:
        st.info("Fetch data using the sidebar.")
    else:
        fig=go.Figure(go.Candlestick(x=df.index,open=df.open,high=df.high,low=df.low,close=df.close,
            increasing_line_color="#22c997",decreasing_line_color="#f05c70",
            increasing_fillcolor="#22c997",decreasing_fillcolor="#f05c70",name=symbol))
        fig.update_layout(template="plotly_dark",height=650,paper_bgcolor="#080d18",plot_bgcolor="#080d18",
            margin=dict(l=8,r=8,t=15,b=8),xaxis_rangeslider_visible=False,hovermode="x unified")
        fig.update_xaxes(gridcolor="#1c2a40")
        fig.update_yaxes(gridcolor="#1c2a40",side="right")
        st.plotly_chart(fig,use_container_width=True)
        st.download_button("Download complete OHLC CSV",df.to_csv().encode(),file_name=f"{req['symbol'].replace('/','_')}_{req['interval']}.csv",mime="text/csv")
        st.dataframe(df.tail(500),use_container_width=True,height=360)

elif page == "Telegram alerts":
    st.markdown("### Telegram notification setup")
    st.write("Connect a Telegram bot and test delivery. Signal notifications will be triggered by the validated Python strategy engine once the Pine logic has been ported.")
    with st.form("telegram_settings"):
        bot_token=st.text_input("Telegram bot token",value=secret_or_env("TELEGRAM_BOT_TOKEN"),type="password",help="Create a bot with BotFather. Keep this token private.")
        chat_id=st.text_input("Telegram chat ID",value=secret_or_env("TELEGRAM_CHAT_ID"),help="Send /start to your bot first, then obtain your chat ID.")
        st.markdown("**Signal types to notify**")
        alert_buy=st.checkbox("BUY signals",True)
        alert_sell=st.checkbox("SELL signals",True)
        alert_wd=st.checkbox("Weekly / Daily bias (W/D1)",True)
        alert_dh4=st.checkbox("Daily / H4 bias (D1/H4)",True)
        alert_h2h4=st.checkbox("H2 / H4 sweep entries",True)
        alert_cisd=st.checkbox("30m session sweep + CISD",True)
        submitted=st.form_submit_button("Save alert preferences",type="primary")
    if submitted:
        st.session_state.telegram_preferences={
            "buy":alert_buy,"sell":alert_sell,"weekly_daily":alert_wd,
            "daily_h4":alert_dh4,"h2_h4":alert_h2h4,"cisd":alert_cisd
        }
        st.session_state.telegram_runtime={"token":bot_token,"chat_id":chat_id}
        st.success("Preferences saved for this app session.")
    runtime=st.session_state.get("telegram_runtime",{"token":secret_or_env("TELEGRAM_BOT_TOKEN"),"chat_id":secret_or_env("TELEGRAM_CHAT_ID")})
    if st.button("✉ Send Telegram test message",type="secondary"):
        if not runtime.get("token") or not runtime.get("chat_id"):
            st.error("Enter and save your bot token and chat ID first.")
        else:
            try:
                msg=("🔔 <b>EAGLE TRADING TERMINAL — TEST</b>\n\n"
                     "Telegram connection successful.\n"
                     "Symbol: EUR/USD\n"
                     "Alert routing: enabled after strategy validation.\n"
                     "No trade signal is implied by this test.")
                TelegramAlerter(runtime["token"],runtime["chat_id"]).send_message(msg)
                st.success("Test message sent. Check your Telegram chat.")
            except Exception as e:
                st.error(f"Telegram delivery failed: {e}")
    st.markdown("---")
    st.markdown("#### Signal message format")
    demo=build_signal_message({
        "side":"BUY","symbol":"EUR/USD","timeframe":"30m",
        "bias_model":"Weekly / Daily","bias":"BULLISH",
        "entry_type":"Session sweep + CISD","session":"London reversal",
        "entry":1.08500,"stop_loss":1.08350,"take_profit":1.08800,
        "rr":2.0,"timestamp":"2026-12-05 10:30 UTC","source":"Low sweep + V rejection"
    })
    st.code(demo,language="text")
    st.caption("Illustrative message only. No actual signal is generated by this preview.")
    st.info("The strategy engine will call the Telegram notifier only after a confirmed bar-close signal. A unique signal ID will prevent duplicate notifications after reruns or restarts.")

elif page == "Strategy settings":
    st.markdown("### Strategy configuration")
    st.info("These settings mirror the inputs in HTF_LTF_Bias_v9. The full Python state machine is the next implementation stage.")
    c1,c2=st.columns(2)
    with c1:
        st.selectbox("30m bias model",["Weekly / Daily","Daily / H4"])
        st.number_input("Pivot left bars",1,20,1)
        st.number_input("Pivot right bars",1,20,1)
        st.number_input("Scan last N chart bars",1,500,30)
        st.number_input("Maximum candles after sweep for CISD",1,20,6)
    with c2:
        st.checkbox("Require CISD body at least 40%",True)
        st.number_input("SL buffer (price)",min_value=0.0,value=0.0,format="%.5f")
        st.selectbox("Target multiple",["1R","1.5R","2R","3R"],index=2)
        st.checkbox("Use New York clock",False)
        st.checkbox("New York checks London only",True)
    st.markdown("#### Porting / validation checklist")
    for task in [
        "Confirmed HTF candle handling and no-lookahead parity",
        "Pivots with the exact left/right confirmation delay",
        "BOS levels, locked legs, invalidation and opposite-BOS flip",
        "M30 W/D1 and D1/H4 routing; H2 D1/H4 routing",
        "Session clock, session levels and CISD state",
        "Signal-by-signal timestamp and price comparison with TradingView",
        "Only after parity: backtest metrics and Telegram live signal dispatch",
    ]:
        st.checkbox(task,value=False,disabled=True)

st.divider()
st.caption("Eagle Trading Terminal · Research only · No brokerage orders are placed.")
