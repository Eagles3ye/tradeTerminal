from __future__ import annotations
import hashlib
import html
import requests


class TelegramAlertError(RuntimeError):
    pass


class TelegramAlerter:
    """Small Telegram Bot API sender. Keep bot tokens in Streamlit secrets/env vars."""

    API = "https://api.telegram.org"

    def __init__(self, bot_token: str, chat_id: str, timeout: int = 15):
        if not bot_token or not chat_id:
            raise TelegramAlertError("Telegram bot token and chat ID are required.")
        self.bot_token = bot_token.strip()
        self.chat_id = str(chat_id).strip()
        self.timeout = timeout

    def send_message(self, text: str) -> dict:
        url = f"{self.API}/bot{self.bot_token}/sendMessage"
        response = requests.post(
            url,
            json={
                "chat_id": self.chat_id,
                "text": text,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        if not payload.get("ok"):
            raise TelegramAlertError(payload.get("description", "Telegram API rejected the message."))
        return payload["result"]


def _fmt(value, digits=5):
    if value is None or value == "":
        return "—"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def build_signal_message(signal: dict) -> str:
    """
    Create a Telegram HTML message for a confirmed strategy event.

    Expected fields:
      side BUY/SELL, symbol, timeframe, bias_model, bias, entry_type,
      session, entry, stop_loss, take_profit, rr, timestamp, source.
    Escape all user/data values before inserting into Telegram HTML.
    """
    side = str(signal.get("side", "")).upper()
    if side not in {"BUY", "SELL"}:
        raise ValueError("Signal side must be BUY or SELL.")
    buy = side == "BUY"
    icon = "🟢" if buy else "🔴"
    title = "BUY SIGNAL" if buy else "SELL SIGNAL"
    model = str(signal.get("bias_model", "Weekly / Daily"))
    model_tag = "W / D1" if model.lower().replace(" ", "") in {"weekly/daily", "w/d1"} else "D1 / H4"
    lines = [
        f"{icon} <b>EAGLE TRADING ALERT — {title}</b>",
        "",
        f"<b>{html.escape(str(signal.get('symbol','—')))} · {html.escape(str(signal.get('timeframe','—')))}</b>",
        "",
        f"<b>Bias model:</b> {html.escape(model)} ({model_tag})",
        f"<b>HTF bias:</b> {html.escape(str(signal.get('bias','—')))}",
        f"<b>Signal:</b> {html.escape(str(signal.get('entry_type','—')))}",
        f"<b>Session:</b> {html.escape(str(signal.get('session','—')))}",
        f"<b>HTF source:</b> {html.escape(str(signal.get('source','—')))}",
        "",
        f"<b>Entry:</b> <code>{_fmt(signal.get('entry'))}</code>",
        f"<b>Stop loss:</b> <code>{_fmt(signal.get('stop_loss'))}</code>",
        f"<b>Take profit:</b> <code>{_fmt(signal.get('take_profit'))}</code>",
        f"<b>Risk / Reward:</b> 1:{html.escape(str(signal.get('rr','—')))}",
        "",
        f"<i>Confirmed candle · {html.escape(str(signal.get('timestamp','—')))}</i>",
    ]
    return "\n".join(lines)


def signal_fingerprint(signal: dict) -> str:
    """Stable key for deduping one signal event; persist this key in SQLite/DB."""
    identity = "|".join(str(signal.get(k, "")) for k in (
        "symbol", "timeframe", "bias_model", "side", "timestamp", "entry"
    ))
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()
