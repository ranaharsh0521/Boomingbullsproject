"""Free-tier Gemini AI structured briefing generator and Telegram/Discord alerter."""

import asyncio
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from google import genai
from google.genai import types
import httpx

try:
    from .quant_engine import MarketSnapshot, SqueezeSignal
except ImportError:
    from quant_engine import MarketSnapshot, SqueezeSignal

ANALYST_SYSTEM_PROMPT = """You are a senior quantitative crypto derivatives analyst for LiquidationAI.
Analyze ONLY the structured telemetry provided in the user payload.

STRICT RULES:
1. Never invent, estimate, or extrapolate missing metrics. If a field is null, 0, or missing, state "N/A".
2. Direction must strictly match `signal_bias` (`SHORT_SQUEEZE`, `LONG_SQUEEZE`, or `NEUTRAL`). Never contradict the quant/ML direction.
3. Cite exact numbers from the payload (1h OI %, Funding APR %, 15m Liquidations USD, RSI-14, ML probability) to justify every claim.
4. Keep total output under 90 words. Output valid JSON only matching this exact schema:
{
  "headline": "Max 10 words summarizing setup and primary catalyst",
  "drivers": ["Bullet 1 with exact metric", "Bullet 2 with exact metric"],
  "invalidation": "Specific price/metric condition that invalidates this squeeze setup",
  "risk_note": "One concise risk/volatility warning (not financial advice)"
}"""

_alert_client: Optional[httpx.AsyncClient] = None


def _get_alert_client() -> httpx.AsyncClient:
    global _alert_client
    if _alert_client is None:
        _alert_client = httpx.AsyncClient(timeout=8.0)
    return _alert_client


async def close_alert_client() -> None:
    global _alert_client
    if _alert_client is not None:
        await _alert_client.aclose()
        _alert_client = None


def _metric_or_none(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if num != 0.0 else None


def build_telemetry_payload(
    snap: MarketSnapshot,
    signal: SqueezeSignal,
    indicators: Optional[Dict[str, Any]] = None,
    ml_prediction: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Builds the strict JSON telemetry payload passed to the LLM analyst."""
    ind = indicators or {}
    ml = ml_prediction or {}

    if signal.squeeze_type == "SHORT_SQUEEZE":
        ml_prob = ml.get("short_squeeze_prob")
    elif signal.squeeze_type == "LONG_SQUEEZE":
        ml_prob = ml.get("long_squeeze_prob")
    else:
        ml_prob = ml.get("neutral_prob")

    return {
        "symbol": snap.symbol,
        "price": _metric_or_none(snap.price),
        "signal_bias": signal.squeeze_type,
        "score": signal.score,
        "oi_change_1h_pct": _metric_or_none(signal.oi_change_pct),
        "funding_apr_pct": _metric_or_none(signal.funding_annualized),
        "long_liq_15m_usd": _metric_or_none(snap.long_liq_15m),
        "short_liq_15m_usd": _metric_or_none(snap.short_liq_15m),
        "volume_24h_usd": _metric_or_none(snap.volume_24h),
        "rsi_14": _metric_or_none(ind.get("rsi_14")),
        "atr_pct": _metric_or_none(ind.get("atr_pct")),
        "long_short_ratio": _metric_or_none(ind.get("long_short_ratio")),
        "ml_probability_pct": _metric_or_none(ml_prob),
        "market_regime": ml.get("market_regime") or None,
    }


def _fmt_num(val: Optional[float], suffix: str = "", prefix: str = "") -> str:
    if val is None:
        return "N/A"
    return f"{prefix}{val:,.2f}{suffix}" if abs(val) < 1000 else f"{prefix}{val:,.0f}{suffix}"


def _deterministic_structured_briefing(
    payload: Dict[str, Any], signal: SqueezeSignal
) -> Dict[str, Any]:
    """Deterministic schema-compliant fallback when Gemini API key is absent or fails."""
    bias = payload["signal_bias"]
    sym = payload["symbol"]
    oi_str = _fmt_num(payload["oi_change_1h_pct"], "%")
    fund_str = _fmt_num(payload["funding_apr_pct"], "%")
    short_liq_str = _fmt_num(payload["short_liq_15m_usd"], "", "$")
    long_liq_str = _fmt_num(payload["long_liq_15m_usd"], "", "$")
    rsi_str = _fmt_num(payload["rsi_14"])
    ml_str = _fmt_num(payload["ml_probability_pct"], "%")
    px_str = _fmt_num(payload["price"], "", "$")

    if bias == "SHORT_SQUEEZE":
        headline = f"{sym} short squeeze setup (Score {signal.score}/100)"
        invalidation = f"Price drop below {px_str} with OI 1h Δ {oi_str} unwinding."
    elif bias == "LONG_SQUEEZE":
        headline = f"{sym} long squeeze setup (Score {signal.score}/100)"
        invalidation = f"Price hold above {px_str} with Funding APR {fund_str} normalizing."
    else:
        headline = f"{sym} neutral regime (Score {signal.score}/100)"
        invalidation = f"Breakout from {px_str} with OI 1h Δ > 2.5%."

    drivers = [
        f"1h OI Δ: {oi_str}, Funding APR: {fund_str}, ML prob: {ml_str}.",
        f"15m Liqs: Shorts {short_liq_str} / Longs {long_liq_str}, RSI-14: {rsi_str}.",
    ]
    risk_note = "Derivatives squeezes reverse sharply; monitor volatility (not financial advice)."
    return {
        "headline": headline,
        "drivers": drivers,
        "invalidation": invalidation,
        "risk_note": risk_note,
    }


def _validate_briefing_json(raw_text: str, signal_bias: str) -> Optional[Dict[str, Any]]:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
        text = "\n".join(lines).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None

    headline = parsed.get("headline")
    drivers = parsed.get("drivers")
    invalidation = parsed.get("invalidation")
    risk_note = parsed.get("risk_note")

    if (
        not isinstance(headline, str)
        or not headline.strip()
        or not isinstance(drivers, list)
        or not drivers
        or not all(isinstance(d, str) and d.strip() for d in drivers)
        or not isinstance(invalidation, str)
        or not invalidation.strip()
        or not isinstance(risk_note, str)
        or not risk_note.strip()
    ):
        return None

    combined_text = " ".join([headline, *drivers, invalidation, risk_note])
    if len(combined_text.split()) > 90:
        return None

    # Enforce strict directional alignment (never contradict signal_bias)
    upper_text = combined_text.upper()
    if signal_bias == "SHORT_SQUEEZE" and "LONG_SQUEEZE" in upper_text:
        return None
    if signal_bias == "LONG_SQUEEZE" and "SHORT_SQUEEZE" in upper_text:
        return None

    return {
        "headline": headline.strip(),
        "drivers": [d.strip() for d in drivers],
        "invalidation": invalidation.strip(),
        "risk_note": risk_note.strip(),
    }


def format_briefing_text(structured: Dict[str, Any], signal: SqueezeSignal) -> str:
    drivers_lines = "\n".join(f"• {d}" for d in structured["drivers"])
    return (
        f"[Quant Alert] {signal.symbol} {signal.squeeze_type} — {structured['headline']}\n"
        f"{drivers_lines}\n"
        f"Invalidation: {structured['invalidation']}\n"
        f"Risk: {structured['risk_note']}"
    )


async def generate_structured_ai_briefing(
    snap: MarketSnapshot,
    signal: SqueezeSignal,
    indicators: Optional[Dict[str, Any]] = None,
    ml_prediction: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generates a strictly grounded JSON briefing using Gemini Flash with deterministic fallback."""
    payload = build_telemetry_payload(snap, signal, indicators=indicators, ml_prediction=ml_prediction)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return _deterministic_structured_briefing(payload, signal)

    try:
        client = genai.Client(api_key=api_key)
        config = types.GenerateContentConfig(
            system_instruction=ANALYST_SYSTEM_PROMPT,
            response_mime_type="application/json",
            temperature=0.2,
        )
        response = await asyncio.to_thread(
            client.models.generate_content,
            model="gemini-2.5-flash",
            contents=json.dumps(payload),
            config=config,
        )
        raw_text = getattr(response, "text", None) if response else None
        if raw_text:
            validated = _validate_briefing_json(raw_text, signal.squeeze_type)
            if validated is not None:
                return validated
            print("[AI Analyst Warning] Gemini JSON failed schema/word-limit validation; using fallback.")
    except Exception as exc:
        print(f"[AI Analyst Error] Falling back to deterministic summary: {exc}")

    return _deterministic_structured_briefing(payload, signal)


async def generate_ai_briefing(
    snap: MarketSnapshot,
    signal: SqueezeSignal,
    indicators: Optional[Dict[str, Any]] = None,
    ml_prediction: Optional[Dict[str, Any]] = None,
) -> str:
    """Generates a concise tactical briefing string from the validated JSON analyst schema."""
    structured = await generate_structured_ai_briefing(
        snap, signal, indicators=indicators, ml_prediction=ml_prediction
    )
    return format_briefing_text(structured, signal)


def get_telegram_alert_threshold(default: float = 90.0) -> float:
    """Returns backtest-selected Telegram score threshold (env override -> reports/backtest_summary.json -> default)."""
    env_raw = os.getenv("TELEGRAM_ALERT_THRESHOLD") or os.getenv("ALERT_SCORE_THRESHOLD")
    if env_raw:
        try:
            return float(env_raw)
        except ValueError:
            pass
    summary_path = Path(__file__).resolve().parent.parent / "reports" / "backtest_summary.json"
    if summary_path.exists():
        try:
            data = json.loads(summary_path.read_text(encoding="utf-8"))
            rec = data.get("recommended_threshold")
            if rec is not None:
                return float(rec)
        except Exception:
            pass
    return float(default)


async def send_telegram_alert(
    message: str,
    http_client: Optional[httpx.AsyncClient] = None,
    score: Optional[float] = None,
) -> bool:
    threshold = get_telegram_alert_threshold()
    if score is not None and float(score) < threshold:
        return False
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    http = http_client or _get_alert_client()
    res = await http.post(
        url,
        json={"chat_id": chat_id, "text": message, "parse_mode": "Markdown"},
    )
    if res.status_code >= 300:
        print(f"[Telegram Alert Error] {res.status_code}: {res.text}")
        return False
    return True


async def send_discord_alert(
    message: str, http_client: Optional[httpx.AsyncClient] = None
) -> None:
    webhook_url = os.getenv("DISCORD_WEBHOOK_URL", "").strip()
    if not webhook_url:
        return
    http = http_client or _get_alert_client()
    res = await http.post(webhook_url, json={"content": message})
    if res.status_code >= 300:
        print(f"[Discord Alert Error] {res.status_code}: {res.text}")


async def dispatch_alerts(message: str, score: Optional[float] = None) -> None:
    await asyncio.gather(
        send_telegram_alert(message, score=score),
        send_discord_alert(message),
        return_exceptions=True,
    )
