import os, time
from datetime import date, timedelta
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit_autorefresh import st_autorefresh

from data_provider import TwelveDataClient
from strategy_engine import EngineConfig, compute_bias_state, run_cisd
from telegram_alerts import TelegramAlerter, build_signal_message
from signal_store import save_signal, mark_sent, history

st.set_page_config(page_title="Eagle Trading Terminal", page_icon="📈", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {font-family:Inter,sans-serif}.stApp{background:#080d18;color:#e7edf7}
[data-testid="stSidebar"]{background:#0d1524;border-right:1px solid #1d2b40}[data-testid="stHeader"]{background:rgba(8,13,24,.92)}
.block-container{padding-top:1.1rem;max-width:1680px}.hero{background:linear-gradient(115deg,#12243a,#101a2c 60%,#132b32);border:1px solid #263c55;border-radius:18px;padding:20px 24px;margin-bottom:16px}
.eyebrow{color:#82a2bf;font-size:10px;letter-spacing:2.2px;font-weight:800}.hero-title{font-size:27px;font-weight:800;color:#f2f6fc;margin:4px 0}.hero-sub{color:#9eb1c8;font-size:12px}
.stButton>button{border-radius:9px;font-weight:700;min-height:2.45rem}div[data-testid="stMetric"]{background:#101a2b;border:1px solid #22334b;padding:12px 14px;border-radius:13px}
hr{border-color:#223149}
</style>""",unsafe_allow_html=True)

def secret(name, default=""):
    try: return st.secrets.get(name,os.getenv(name,default))
    except Exception: return os.getenv(name,default)

@st.cache_data(ttl=45,show_spinner=False)
def fetch_bundle(api_key,symbol,start_date,end_date,data_tz,bias_model):
    client=TwelveDataClient(api_key)
    def get(tf):
        x=client.fetch_time_series(symbol,tf,start_date,end_date,data_tz,max_points=5000)
        # Twelve Data returns naive timestamps in the requested timezone.
        idx=pd.DatetimeIndex(x.index)
        try:
            idx=idx.tz_localize(data_tz,ambiguous="infer",nonexistent="shift_forward")
        except Exception:
            idx=idx.tz_localize(data_tz,ambiguous="NaT",nonexistent="shift_forward")
        x.index=idx.tz_convert("UTC")
        x=x.loc[~x.index.isna()]
        return x.sort_index()
    m30=get("30min")
    if bias_model=="Weekly / Daily":
        bos=get("1day"); source=get("1week")
        bias=compute_bias_state(bos,source,1,1,30,bos_minutes=1440,source_minutes=10080)
    else:
        bos=get("4h"); source=get("1day")
        bias=compute_bias_state(bos,source,1,1,30,bos_minutes=240,source_minutes=1440)
    return m30,bias,bos,source

with st.sidebar:
    st.markdown("## ◈ EAGLE TERMINAL")
    st.caption("PINE-SCRIPT-INSPIRED 30M CISD ENGINE")
    page=st.radio("WORKSPACE",["Overview","Chart & signals","Telegram alerts","Strategy settings"])
    st.divider(); st.markdown("#### MARKET DATA")
    api_key=st.text_input("Twelve Data API key",value=secret("TWELVE_DATA_API_KEY"),type="password")
    symbol=st.text_input("Symbol","EUR/USD").strip().upper()
    period=st.selectbox("Historical data",["1 month","3 months","6 months","1 year"],index=1)
    days={"1 month":30,"3 months":90,"6 months":183,"1 year":365}[period]
    data_tz=st.selectbox("Twelve Data timezone",["UTC","Asia/Dubai","America/New_York","Asia/Kolkata"])
    bias_model=st.radio("30m bias model",["Weekly / Daily","Daily / H4"],index=0,horizontal=True,help="Switch the HTF bias source used by the 30-minute CISD filter.")
    st.divider(); st.markdown("#### LIVE UPDATES")
    live=st.toggle("Auto-refresh market data",value=False)
    refresh_seconds=st.selectbox("Refresh interval",[30,60,120,300],index=1,format_func=lambda x:f"{x} seconds",disabled=not live)
    fetch_now=st.button("↻ Fetch / refresh now",type="primary",use_container_width=True)
    st.divider(); st.markdown("#### CISD SETTINGS")
    max_cisd=st.slider("Max candles after sweep",1,20,6)
    require_body=st.toggle("Require 40% candle body",value=True)
    sl_buffer=st.number_input("SL buffer (price)",min_value=0.0,value=0.0,format="%.5f")
    rr=st.select_slider("Target multiple",options=[1.0,1.5,2.0,3.0],value=2.0,format_func=lambda x:f"{x:g}R")
    ny_clock=st.toggle("Use New York session clock",value=False)
    london_only=st.toggle("New York uses London range only",value=True)
    st.divider(); st.caption("Data: Twelve Data · Signals: closed 30m bars only")

if live and api_key:
    st_autorefresh(interval=refresh_seconds*1000,key="market_refresh")
if fetch_now:
    st.cache_data.clear()

start_date=date.today()-timedelta(days=days); end_date=date.today()
cache_key=(symbol,bias_model,period,data_tz,api_key[-4:])
if "bundle_key" not in st.session_state: st.session_state.bundle_key=None
if "bundle" not in st.session_state: st.session_state.bundle=None
should_fetch=bool(api_key) and (fetch_now or live or st.session_state.bundle is None or st.session_state.bundle_key!=cache_key)
if should_fetch:
    try:
        with st.spinner("Fetching 30m candles and the selected higher-timeframe bias data…"):
            st.session_state.bundle=fetch_bundle(api_key,symbol,start_date,end_date,data_tz,bias_model)
            st.session_state.bundle_key=cache_key
            st.session_state.loaded_at=pd.Timestamp.now(tz="UTC")
            if "session_started_at" not in st.session_state:
                st.session_state.session_started_at=st.session_state.loaded_at
    except Exception as e: st.error(f"Market data error: {e}")

bundle=st.session_state.bundle
result=None; details={}; cfg=EngineConfig(bias_model=bias_model,max_cisd=max_cisd,require_body=require_body,sl_buffer=sl_buffer,rr=rr,ny_clock=ny_clock,london_only=london_only)
if bundle:
    m30,bias_bars,engine_bars,projection_bars=bundle
    result,details=run_cisd(m30,bias_bars,cfg)
    # Save each newly discovered confirmed signal once; send only when Telegram is configured.
    for sig in result.signal.dropna():
        is_new,fp=save_signal(sig,symbol)
        # Do not blast the user with alerts from months of backfilled history on first load.
        # Alert only when the signal candle closed after this app session began.
        session_start=st.session_state.get("session_started_at",pd.Timestamp.now(tz="UTC"))
        is_live_event=pd.Timestamp(sig["timestamp"]).tz_convert("UTC")+pd.Timedelta(minutes=30)>=session_start
        if is_new and is_live_event:
            token=st.session_state.get("telegram_token",secret("TELEGRAM_BOT_TOKEN")); chat=st.session_state.get("telegram_chat_id",secret("TELEGRAM_CHAT_ID"))
            if token and chat:
                try:
                    msg=build_signal_message({"side":sig["side"],"symbol":symbol,"timeframe":"30m","bias_model":bias_model,"bias":sig["bias"],"entry_type":"Session sweep + CISD","session":sig["session"],"entry":sig["entry"],"stop_loss":sig["stop_loss"],"take_profit":sig["take_profit"],"rr":sig["rr"],"timestamp":pd.Timestamp(sig["timestamp"]).strftime("%Y-%m-%d %H:%M UTC"),"source":sig["source"]})
                    TelegramAlerter(token,chat).send_message(msg); mark_sent(fp)
                except Exception as e: st.warning(f"Signal saved, but Telegram delivery failed: {e}")

st.markdown('<div class="hero"><div class="eyebrow">EAGLE EYE SYSTEMS · STRATEGY RESEARCH</div><div class="hero-title">HTF Sweep / Rejection <span style="color:#55d6ae">×</span> 30m Session CISD</div><div class="hero-sub">Selectable Weekly/Daily or Daily/H4 bias · Asia, London and New York sessions · Confirmed candle alerts</div></div>',unsafe_allow_html=True)
if bundle and result is not None and not result.empty:
    last=result.iloc[-1]; side="BUY" if pd.notna(last.signal) and last.signal["side"]=="BUY" else "SELL" if pd.notna(last.signal) else "—"
    cols=st.columns(5); cols[0].metric("30M BIAS",details["bias"]); cols[1].metric("CURRENT SESSION",str(last.session)); cols[2].metric("LATEST STATE",str(last.status)); cols[3].metric("LATEST SIGNAL",side); cols[4].metric("CLOSED 30M BARS",f"{len(result):,}")
else:
    st.info("Enter your Twelve Data API key, then fetch data. The strategy requires 30-minute candles plus the HTFs used by the selected bias model.")

if page=="Overview":
    st.subheader("Live strategy status")
    if bundle and result is not None and not result.empty:
        a,b=st.columns([1.2,1])
        with a:
            st.markdown(f"**Bias model:** {bias_model}  \n**HTF source:** {details.get('source','—')}  \n**Current session:** {details.get('session','—')}  \n**Last completed 30m candle:** {details.get('last_closed','—')}")
            st.info(details.get("status","Waiting"))
        with b:
            st.markdown("**Signal diagnostics**")
            st.write("The status distinguishes waiting for HTF bias, waiting for a session sweep, and an armed sweep waiting for CISD.")
            st.metric("Signals in loaded history",int(result.signal.notna().sum()))
        st.subheader("Recent signals")
        sigs=result[result.signal.notna()].tail(10)
        if sigs.empty: st.info("No confirmed BUY/SELL CISD signal in the loaded history yet. This is not an error: the engine is waiting for the full bias → session sweep → CISD sequence.")
        else: st.dataframe(pd.DataFrame([x for x in sigs.signal]),use_container_width=True)
    else: st.info("Fetch data to calculate the strategy.")

elif page=="Chart & signals":
    st.subheader("30-minute chart and signals")
    if bundle and result is not None and not result.empty:
        view=result.tail(500)
        fig=go.Figure(go.Candlestick(x=view.index,open=view.open,high=view.high,low=view.low,close=view.close,name=symbol,increasing_line_color="#22c997",decreasing_line_color="#f05c70"))
        buys=view[view.signal.apply(lambda x:isinstance(x,dict) and x.get("side")=="BUY")]
        sells=view[view.signal.apply(lambda x:isinstance(x,dict) and x.get("side")=="SELL")]
        if not buys.empty: fig.add_trace(go.Scatter(x=buys.index,y=buys.low,mode="markers",name="BUY CISD",marker=dict(symbol="triangle-up",size=13,color="#22c997")))
        if not sells.empty: fig.add_trace(go.Scatter(x=sells.index,y=sells.high,mode="markers",name="SELL CISD",marker=dict(symbol="triangle-down",size=13,color="#f05c70")))
        fig.update_layout(template="plotly_dark",height=650,paper_bgcolor="#080d18",plot_bgcolor="#080d18",margin=dict(l=8,r=8,t=20,b=8),xaxis_rangeslider_visible=False,hovermode="x unified")
        fig.update_xaxes(gridcolor="#1c2a40"); fig.update_yaxes(gridcolor="#1c2a40",side="right")
        st.plotly_chart(fig,use_container_width=True)
        signals=result[result.signal.notna()]
        if not signals.empty:
            rows=[]
            for sig in signals.signal:
                rows.append({"Time":sig["timestamp"],"Side":sig["side"],"Session":sig["session"],"Entry":sig["entry"],"SL":sig["stop_loss"],"TP":sig["take_profit"],"RR":sig["rr"],"Bias":sig["bias"],"Source":sig["source"]})
            st.subheader("Signal history"); st.dataframe(pd.DataFrame(rows).sort_values("Time",ascending=False),use_container_width=True)
        st.download_button("Download 30m candles + diagnostics CSV",result.drop(columns=["signal"]).to_csv().encode(),file_name=f"{symbol.replace('/','_')}_30m_strategy.csv",mime="text/csv")
    else: st.info("Fetch data first.")

elif page=="Telegram alerts":
    st.subheader("Telegram signal delivery")
    st.write("You can enter credentials for this session or store them in Streamlit Cloud → App settings → Secrets. Newly detected confirmed CISD signals are stored in SQLite before notification to reduce duplicate sends.")
    with st.form("telegram_credentials"):
        bot_token=st.text_input("Telegram bot token",value=st.session_state.get("telegram_token",secret("TELEGRAM_BOT_TOKEN")),type="password")
        chat_id=st.text_input("Telegram chat ID",value=st.session_state.get("telegram_chat_id",secret("TELEGRAM_CHAT_ID")))
        saved=st.form_submit_button("Save Telegram settings")
    if saved:
        st.session_state.telegram_token=bot_token.strip(); st.session_state.telegram_chat_id=chat_id.strip(); st.success("Telegram credentials saved for this session.")
    if st.button("Send Telegram test message"):
        token=st.session_state.get("telegram_token",secret("TELEGRAM_BOT_TOKEN")); chat=st.session_state.get("telegram_chat_id",secret("TELEGRAM_CHAT_ID"))
        if not token or not chat: st.error("Enter Telegram bot token and chat ID, or add them in Streamlit Secrets.")
        else:
            try: TelegramAlerter(token,chat).send_message("🔔 <b>EAGLE TERMINAL — TEST</b>\nTelegram connection successful. No trade signal is implied."); st.success("Test message sent.")
            except Exception as e: st.error(f"Telegram error: {e}")
    st.subheader("Stored signal history")
    hist=history(100)
    if hist.empty: st.caption("No signals stored yet.")
    else: st.dataframe(hist,use_container_width=True)

elif page=="Strategy settings":
    st.subheader("Strategy settings")
    st.write("The bias selector in the sidebar switches between the two source-indicator models.")
    st.markdown(f"**Active bias model:** `{bias_model}`")
    st.markdown("**Pine defaults currently mirrored:** pivot left/right 1/1 · scan 30 · max CISD 6 · body filter 40% · SL buffer 0 · target 2R · IST sessions · New York checks London only")
    st.markdown("**Session map**")
    st.write("IST: Asia 04:30–11:30 · London 11:30–18:30 · New York 18:30–01:30. NY clock mode: Asia 19:00–02:00 · London 02:00–09:00 · New York 09:00–16:00.")
    st.warning("This is an initial Python port of the 30m CISD workflow, not yet certified bar-for-bar against TradingView. Confirm timestamps and levels against the Pine indicator before relying on alerts.")

st.divider()
loaded=st.session_state.get("loaded_at")
st.caption(f"Eagle Trading Terminal · Research only · No brokerage orders · Last data load: {loaded if loaded is not None else 'not loaded'}")
