"""SQLite signal history and durable Telegram de-duplication."""
import sqlite3, hashlib, json
from pathlib import Path
import pandas as pd

DB_PATH=Path(__file__).with_name("signals.sqlite3")

def _conn():
    c=sqlite3.connect(DB_PATH,timeout=15)
    c.execute("CREATE TABLE IF NOT EXISTS signals (fingerprint TEXT PRIMARY KEY, timestamp TEXT, symbol TEXT, side TEXT, session TEXT, entry REAL, stop_loss REAL, take_profit REAL, payload TEXT, telegram_sent INTEGER DEFAULT 0)")
    return c

def fingerprint(signal, symbol):
    raw=f"{symbol}|{signal.get('bias_model','')}|{signal['side']}|{pd.Timestamp(signal['timestamp']).isoformat()}|{signal['entry']}|{signal['stop_loss']}"
    return hashlib.sha256(raw.encode()).hexdigest()

def save_signal(signal, symbol):
    fp=fingerprint(signal,symbol)
    with _conn() as c:
        cur=c.execute("INSERT OR IGNORE INTO signals(fingerprint,timestamp,symbol,side,session,entry,stop_loss,take_profit,payload) VALUES(?,?,?,?,?,?,?,?,?)",(fp,str(signal['timestamp']),symbol,signal['side'],signal['session'],signal['entry'],signal['stop_loss'],signal['take_profit'],json.dumps({k:str(v) if hasattr(v,'isoformat') else v for k,v in signal.items()})))
        return cur.rowcount==1,fp

def mark_sent(fp):
    with _conn() as c: c.execute("UPDATE signals SET telegram_sent=1 WHERE fingerprint=?",(fp,))

def history(limit=200):
    with _conn() as c: return pd.read_sql_query("SELECT timestamp,symbol,side,session,entry,stop_loss,take_profit,telegram_sent FROM signals ORDER BY timestamp DESC LIMIT ?",c,params=(limit,))
