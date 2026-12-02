"""FastAPI server, multi-exchange orchestrator, and WebSocket broadcaster."""

import asyncio
from contextlib import asynccontextmanager
import os
from pathlib import Path
import re
import sys
import time
from typing import Dict, List, Set

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import httpx
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(Path(__file__).resolve().parent / ".env")

try:
    from .ai_analyst import close_alert_client, dispatch_alerts, generate_ai_briefing, get_telegram_alert_threshold
    from .config import validate_startup_env
    from .exchanges import (
        SYMBOLS,
        binance_rate_limiter,
        discover_binance_usdt_perpetuals,
        fetch_aggregated_metrics,
        fetch_binance_market_context,
        fetch_bybit_market_context,
        fetch_historical_derivatives_series,
        fetch_market_context,
        get_exchange_config,
        scan_all_binance_symbols,
        scan_all_bybit_symbols,
        stream_binance_liquidations,
        stream_bybit_liquidations,
        stream_okx_liquidations,
    )
    from .indicators import compute_indicators
    from .ml_engine import SqueezeMLEngine
    from .quant_engine import (
        MarketSnapshot,
        SqueezeDetectorEngine,
        compute_liquidation_clusters,
    )
    from .state_store import UpstashStateStore
    from .supabase_logger import SupabaseLogger
except ImportError:
    from ai_analyst import close_alert_client, dispatch_alerts, generate_ai_briefing, get_telegram_alert_threshold
    from config import validate_startup_env
    from exchanges import (
        SYMBOLS,
        binance_rate_limiter,
        discover_binance_usdt_perpetuals,
        fetch_aggregated_metrics,
        fetch_binance_market_context,
        fetch_bybit_market_context,
        fetch_historical_derivatives_series,
        fetch_market_context,
        get_exchange_config,
        scan_all_binance_symbols,
        scan_all_bybit_symbols,
        stream_binance_liquidations,
        stream_bybit_liquidations,
        stream_okx_liquidations,
    )
    from indicators import compute_indicators
    from ml_engine import SqueezeMLEngine
    from quant_engine import (
        MarketSnapshot,
        SqueezeDetectorEngine,
        compute_liquidation_clusters,
    )
    from state_store import UpstashStateStore
    from supabase_logger import SupabaseLogger

from ml_training.evaluate import compute_live_validation_metrics

store = UpstashStateStore()
supa = SupabaseLogger()
engine = SqueezeDetectorEngine()
ml_engine = SqueezeMLEngine()
latest_state: Dict[str, Dict] = {}
latest_candles: Dict[str, List[Dict]] = {}
candle_interval_cache: Dict[str, Dict] = {}
historical_series_cache: Dict[str, Dict] = {}
connected_clients: Set[WebSocket] = set()
last_snapshot_logged_at: Dict[str, float] = {}
SNAPSHOT_LOG_INTERVAL_SEC = int(os.getenv("SNAPSHOT_LOG_INTERVAL_SEC", "60") or 60)
alert_config: Dict[str, float] = {
    "score_threshold": get_telegram_alert_threshold(default=90.0)
}


class WatchlistAddRequest(BaseModel):
    symbol: str = Field(..., min_length=2, max_length=16)


class AlertSettingsRequest(BaseModel):
    score_threshold: float = Field(..., ge=50.0, le=99.0)


def _normalize_base_symbol(raw: str) -> str:
    cleaned = raw.strip().upper().removesuffix("USDT")
    if not re.fullmatch(r"[A-Z0-9]{2,10}", cleaned):
        raise HTTPException(status_code=400, detail="Invalid symbol format")
    return cleaned


async def process_symbol(client: httpx.AsyncClient, sym: str) -> None:
    agg, ctx, history, liqs = await asyncio.gather(
        fetch_aggregated_metrics(client, sym),
        fetch_market_context(client, sym),
        store.get_history(sym),
        store.get_15m_liquidations(sym),
    )

    oi_1h_pct = None
    price_1h_pct = 0.0
    if len(history) >= 2:
        if history[0].get("oi", 0) > 0:
            oi_1h_pct = ((agg["total_oi_usd"] - history[0]["oi"]) / history[0]["oi"]) * 100.0
        if history[0].get("p", 0) > 0:
            price_1h_pct = ((agg["price"] - history[0]["p"]) / history[0]["p"]) * 100.0

    snap = MarketSnapshot(
        symbol=agg["symbol"],
        price=agg["price"],
        open_interest=agg["total_oi_usd"],
        funding_rate=agg["weighted_funding"],
        long_liq_15m=liqs["LONG"],
        short_liq_15m=liqs["SHORT"],
        volume_24h=ctx["volume_24h"],
    )
    signal = engine.evaluate(snap, oi_change_pct_override=oi_1h_pct)
    ind = compute_indicators(
        candles=ctx["candles"],
        oi_change_pct=signal.oi_change_pct,
        price_change_pct=price_1h_pct,
        long_short_ratio=ctx["long_short_ratio"],
    )
    ind_dict = ind.to_dict()
    ml_pred = ml_engine.predict(snap, signal, ind)

    await store.append_metric_point(
        sym,
        agg["total_oi_usd"],
        agg["price"],
        extra={
            "vol": ctx["volume_24h"],
            "oi_pct": signal.oi_change_pct,
            "funding_apr": signal.funding_annualized,
            "lsr": ind.long_short_ratio,
            "rsi": ind.rsi_14,
            "atr": ind.atr_pct,
            "vspike": ind.volume_spike_ratio,
            "div": ind.oi_price_divergence,
            "long_liq": liqs["LONG"],
            "short_liq": liqs["SHORT"],
            "short_prob": ml_pred.short_squeeze_prob,
            "long_prob": ml_pred.long_squeeze_prob,
        },
    )

    now = time.time()
    if supa.enabled and (now - last_snapshot_logged_at.get(sym, 0.0)) >= SNAPSHOT_LOG_INTERVAL_SEC:
        try:
            await supa.log_market_snapshot(snap, signal, ind_dict)
            last_snapshot_logged_at[sym] = now
        except Exception as exc:
            print(f"[Supabase Snapshot Error] {sym}: {exc}")

    ai_note = latest_state.get(sym, {}).get(
        "ai_briefing", "Aggregating Binance + Bybit + OKX streams..."
    )
    if signal.score >= alert_config["score_threshold"] and await store.can_send_ai_alert(sym):
        ai_note = await generate_ai_briefing(
            snap, signal, indicators=ind_dict, ml_prediction=ml_pred.to_dict()
        )
        await supa.log_squeeze_event(snap, signal, ai_note)
        await dispatch_alerts(
            f"🚨 *CROSS-EXCHANGE {snap.symbol} {signal.squeeze_type}* "
            f"({signal.score}/100)\n"
            f"Total OI: `${agg['total_oi_usd']/1e6:.1f}M` "
            f"(1h Δ: `{signal.oi_change_pct}%`)\n\n{ai_note}",
            score=signal.score,
        )

    latest_candles[sym] = [
        {
            "time": c.ts,
            "open": c.open,
            "high": c.high,
            "low": c.low,
            "close": c.close,
            "volume": c.volume,
        }
        for c in ctx.get("candles", [])
    ]

    latest_state[sym] = {
        "snapshot": snap.__dict__,
        "exchanges": {
            "provider": agg.get("provider", "multi"),
            "binance_oi_m": round(agg["binance_oi_usd"] / 1e6, 2),
            "bybit_oi_m": round(agg["bybit_oi_usd"] / 1e6, 2),
            "okx_oi_m": round(agg.get("okx_oi_usd", 0.0) / 1e6, 2),
        },
        "signal": signal.__dict__,
        "indicators": ind_dict,
        "market_24h": {
            "change_pct": ctx.get("price_change_24h_pct", 0.0),
            "high": ctx.get("high_24h", 0.0),
            "low": ctx.get("low_24h", 0.0),
        },
        "ml_prediction": ml_pred.to_dict(),
        "clusters": compute_liquidation_clusters(
            agg["price"], agg["total_oi_usd"], agg["weighted_funding"]
        ),
        "ai_briefing": ai_note,
        "updated_at": int(time.time()),
    }


async def scan_all_binance_cycle(client: httpx.AsyncClient) -> None:
    """Scans all Binance USDT perpetuals (with Bybit fallback if Binance is unreachable/451)."""
    prev_scores = {
        sym: float(val.get("signal", {}).get("score", 0.0))
        for sym, val in latest_state.items()
    }
    provider = get_exchange_config()["provider"]
    scanned: List[Dict] = []
    used_bybit_fallback = False
    if provider != "bybit":
        try:
            scanned = await scan_all_binance_symbols(client, previous_scores=prev_scores)
        except Exception as exc:
            print(f"[All-Symbol Binance Fallback -> Bybit] {exc}")
            scanned = []
    if not scanned and provider in ("multi", "bybit"):
        scanned = await scan_all_bybit_symbols(client)
        used_bybit_fallback = bool(scanned)
    if not scanned:
        return

    now = time.time()
    watchlist_set = set(SYMBOLS)
    # Sort by volume desc to pick top 20 + watchlist + high-score symbols for candle enrichment
    ranked = sorted(scanned, key=lambda r: r["volume_24h"], reverse=True)
    candle_targets = {r["base"] for r in ranked[:20]} | watchlist_set | {
        r["base"] for r in scanned if prev_scores.get(r["base"], 0.0) >= 60.0
    }

    sem = asyncio.Semaphore(10)

    async def _enrich_candles(row: Dict) -> List:
        base = row["base"]
        if base not in candle_targets:
            return []
        async with sem:
            if used_bybit_fallback or row.get("source_exchange") == "bybit":
                ctx = await fetch_bybit_market_context(client, row["raw_symbol"], {})
            else:
                ctx = await fetch_binance_market_context(client, row["raw_symbol"], {})
            return ctx.get("candles", []) if ctx else []

    candle_lists = await asyncio.gather(*[_enrich_candles(r) for r in scanned], return_exceptions=True)

    prepared: List[tuple] = []
    for row, c_res in zip(scanned, candle_lists):
        base = row["base"]
        candles = [] if isinstance(c_res, Exception) else c_res
        if candles:
            latest_candles[base] = [
                {
                    "time": c.ts,
                    "open": c.open,
                    "high": c.high,
                    "low": c.low,
                    "close": c.close,
                    "volume": c.volume,
                }
                for c in candles
            ]

        history = store.append_metric_point_local(base, row["total_oi_usd"], row["price"])
        liqs = store.get_15m_liquidations_local(base)

        oi_1h_pct = None
        price_1h_pct = 0.0
        if len(history) >= 2:
            if history[0].get("oi", 0) > 0:
                oi_1h_pct = ((row["total_oi_usd"] - history[0]["oi"]) / history[0]["oi"]) * 100.0
            if history[0].get("p", 0) > 0:
                price_1h_pct = ((row["price"] - history[0]["p"]) / history[0]["p"]) * 100.0

        snap = MarketSnapshot(
            symbol=row["symbol"],
            price=row["price"],
            open_interest=row["total_oi_usd"],
            funding_rate=row["weighted_funding"],
            long_liq_15m=liqs["LONG"],
            short_liq_15m=liqs["SHORT"],
            volume_24h=row["volume_24h"],
        )
        signal = engine.evaluate(snap, oi_change_pct_override=oi_1h_pct)
        ind = compute_indicators(
            candles=candles,
            oi_change_pct=signal.oi_change_pct,
            price_change_pct=price_1h_pct,
            long_short_ratio=row["long_short_ratio"],
        )
        prepared.append((row, base, liqs, snap, signal, ind))

    ml_preds = await asyncio.to_thread(
        ml_engine.predict_batch, [(snap, signal, ind) for _, _, _, snap, signal, ind in prepared]
    )

    new_state: Dict[str, Dict] = {}
    for (row, base, liqs, snap, signal, ind), ml_pred in zip(prepared, ml_preds):
        ind_dict = ind.to_dict()

        if base in candle_targets:
            await store.append_metric_point(
                base,
                row["total_oi_usd"],
                row["price"],
                extra={
                    "vol": row["volume_24h"],
                    "oi_pct": signal.oi_change_pct,
                    "funding_apr": signal.funding_annualized,
                    "lsr": ind.long_short_ratio,
                    "rsi": ind.rsi_14,
                    "atr": ind.atr_pct,
                    "vspike": ind.volume_spike_ratio,
                    "div": ind.oi_price_divergence,
                    "long_liq": liqs["LONG"],
                    "short_liq": liqs["SHORT"],
                    "short_prob": ml_pred.short_squeeze_prob,
                    "long_prob": ml_pred.long_squeeze_prob,
                },
            )
            if (
                supa.enabled
                and (now - last_snapshot_logged_at.get(base, 0.0)) >= SNAPSHOT_LOG_INTERVAL_SEC
            ):
                try:
                    await supa.log_market_snapshot(snap, signal, ind_dict)
                    last_snapshot_logged_at[base] = now
                except Exception as exc:
                    print(f"[Supabase Snapshot Error] {base}: {exc}")

        ai_note = latest_state.get(base, {}).get(
            "ai_briefing", "All-symbol Binance Futures scanner active..."
        )
        if signal.score >= alert_config["score_threshold"] and await store.can_send_ai_alert(base):
            ai_note = await generate_ai_briefing(
                snap, signal, indicators=ind_dict, ml_prediction=ml_pred.to_dict()
            )
            await supa.log_squeeze_event(snap, signal, ai_note)
            await dispatch_alerts(
                f"🚨 *{snap.symbol} {signal.squeeze_type}* ({signal.score}/100)\n"
                f"Total OI: `${row['total_oi_usd']/1e6:.1f}M` (1h Δ: `{signal.oi_change_pct}%`)\n\n{ai_note}",
                score=signal.score,
            )

        new_state[base] = {
            "snapshot": snap.__dict__,
            "exchanges": {
                "provider": row.get("source_exchange", get_exchange_config()["provider"]),
                "binance_oi_m": round(row.get("binance_oi_usd", 0.0) / 1e6, 2),
                "bybit_oi_m": round(row.get("bybit_oi_usd", 0.0) / 1e6, 2),
                "okx_oi_m": 0.0,
            },
            "signal": signal.__dict__,
            "indicators": ind_dict,
            "market_24h": {
                "change_pct": row["price_change_24h_pct"],
                "high": row["high_24h"],
                "low": row["low_24h"],
            },
            "ml_prediction": ml_pred.to_dict(),
            "clusters": compute_liquidation_clusters(
                row["price"], row["total_oi_usd"], row["weighted_funding"]
            ),
            "ai_briefing": ai_note,
            "updated_at": int(now),
        }

    latest_state.clear()
    latest_state.update(new_state)


def _sorted_signals_payload() -> List[Dict]:
    return sorted(
        latest_state.values(),
        key=lambda x: (
            float(x.get("signal", {}).get("score", 0.0)),
            float(x.get("snapshot", {}).get("volume_24h", 0.0)),
        ),
        reverse=True,
    )


async def aggregation_loop() -> None:
    timeout = httpx.Timeout(connect=4.0, read=7.0, write=5.0, pool=5.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        while True:
            provider = get_exchange_config()["provider"]
            if provider in ("multi", "binance", "bybit"):
                try:
                    await scan_all_binance_cycle(client)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    print(f"[All-Symbol Scan Error] {exc}")
            else:
                results = await asyncio.gather(
                    *[process_symbol(client, sym) for sym in SYMBOLS],
                    return_exceptions=True,
                )
                for sym, res in zip(SYMBOLS, results):
                    if isinstance(res, asyncio.CancelledError):
                        raise res
                    if isinstance(res, Exception):
                        print(f"[Aggregation Error] {sym}: {res}")

            if latest_state:
                price_map = {
                    v["snapshot"]["symbol"]: v["snapshot"]["price"]
                    for v in latest_state.values()
                }
                try:
                    await supa.backfill_1h_outcomes(price_map)
                except Exception as exc:
                    print(f"[Supabase Backfill Error] {exc}")

            if connected_clients and latest_state:
                dead = set()
                payload = _sorted_signals_payload()
                for ws in list(connected_clients):
                    try:
                        await ws.send_json(payload)
                    except Exception:
                        dead.add(ws)
                connected_clients.difference_update(dead)

            await asyncio.sleep(30 if provider in ("multi", "binance") else 15)


@asynccontextmanager
async def lifespan(_: FastAPI):
    tasks = []
    if os.getenv("DISABLE_BACKGROUND_STREAMS", "").lower() not in ("1", "true", "yes"):
        validate_startup_env()
        saved_symbols = await store.get_watchlist(SYMBOLS)
        SYMBOLS[:] = saved_symbols
        alert_config["score_threshold"] = await store.get_alert_threshold(
            alert_config["score_threshold"]
        )
        provider = get_exchange_config()["provider"]
        stream_map = {
            "binance": stream_binance_liquidations,
            "bybit": stream_bybit_liquidations,
            "okx": stream_okx_liquidations,
        }
        selected_streams = (
            [stream_map[provider]] if provider in stream_map else list(stream_map.values())
        )
        tasks = [asyncio.create_task(fn(store)) for fn in selected_streams]
        tasks.append(asyncio.create_task(aggregation_loop()))
    try:
        yield
    finally:
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await store.close()
        await supa.close()
        await close_alert_client()


app = FastAPI(title="Multi-Exchange AI Squeeze Radar", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    cfg = get_exchange_config()
    return {
        "status": "ok",
        "tracked_symbols": len(latest_state),
        "exchange_provider": cfg["provider"],
        "api_keys_configured": {
            "binance": bool(cfg["binance_api_key"]),
            "bybit": bool(cfg["bybit_api_key"]),
            "okx": bool(cfg["okx_api_key"]),
            "delta": bool(cfg["delta_api_key"]),
            "shark": bool(cfg["shark_api_key"]),
            "coinglass": bool(cfg["coinglass_api_key"]),
            "custom": bool(cfg["custom_rest_url"] and cfg["custom_api_key"]),
        },
        "redis_enabled": store.uses_redis,
        "supabase_enabled": supa.enabled,
        "ml_model_loaded": ml_engine.is_loaded,
        "binance_rate_limiter": {
            "used_weight_1m": binance_rate_limiter.used_weight_1m,
            "max_weight": binance_rate_limiter.max_weight,
            "backoff_count": binance_rate_limiter.backoff_count,
        },
    }


@app.get("/api/signals")
async def get_signals(
    limit: int = Query(default=0, ge=0, le=1000),
    offset: int = Query(default=0, ge=0),
):
    items = _sorted_signals_payload()
    if limit > 0:
        return items[offset : offset + limit]
    return items[offset:]


@app.get("/api/history")
async def get_history():
    return await supa.fetch_recent_events(limit=20)


@app.get("/api/metrics/validation")
async def get_validation_metrics():
    events = await supa.fetch_recent_events(limit=100)
    eval_path = Path(__file__).resolve().parent.parent / "reports" / "eval.md"
    eval_markdown = eval_path.read_text(encoding="utf-8") if eval_path.exists() else None
    offline = ml_engine.get_offline_metrics()
    return {
        "live_validation": compute_live_validation_metrics(events),
        "offline_model_metrics": offline,
        "ml_model_loaded": ml_engine.is_loaded,
        "eval_report": {
            "headline_metric": (offline or {}).get("headline_metric", "macro_squeeze_pr_auc"),
            "ml_kept": (offline or {}).get("ml_kept"),
            "keep_reason": (offline or {}).get("keep_reason"),
            "baselines": (offline or {}).get("baselines"),
            "reliability_table": (offline or {}).get("reliability_table"),
            "walk_forward_folds": (offline or {}).get("walk_forward_folds"),
            "confusion_matrix": (offline or {}).get("confusion_matrix"),
            "per_class": (offline or {}).get("per_class"),
            "report_markdown": eval_markdown,
        },
    }


@app.get("/api/watchlist")
async def get_watchlist():
    return {
        "symbols": list(SYMBOLS),
        "alert_threshold": alert_config["score_threshold"],
    }


@app.post("/api/watchlist")
async def add_watchlist_symbol(body: WatchlistAddRequest):
    base = _normalize_base_symbol(body.symbol)
    added = False
    if base not in SYMBOLS:
        SYMBOLS.append(base)
        added = True
        await store.save_watchlist(SYMBOLS)
    if added and os.getenv("DISABLE_BACKGROUND_STREAMS", "").lower() not in ("1", "true", "yes"):
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                await process_symbol(client, base)
        except Exception as exc:
            print(f"[Watchlist Immediate Fetch] {base}: {exc}")
    return {
        "added": added,
        "symbol": base,
        "symbols": list(SYMBOLS),
    }


@app.delete("/api/watchlist/{symbol}")
async def remove_watchlist_symbol(symbol: str):
    base = _normalize_base_symbol(symbol)
    if base not in SYMBOLS:
        raise HTTPException(status_code=404, detail=f"{base} is not in watchlist")
    if len(SYMBOLS) <= 1:
        raise HTTPException(status_code=400, detail="At least one symbol must remain tracked")
    SYMBOLS.remove(base)
    await store.save_watchlist(SYMBOLS)
    latest_state.pop(base, None)
    latest_candles.pop(base, None)
    return {"removed": base, "symbols": list(SYMBOLS)}


@app.post("/api/settings/alerts")
async def update_alert_settings(body: AlertSettingsRequest):
    alert_config["score_threshold"] = round(float(body.score_threshold), 1)
    await store.save_alert_threshold(alert_config["score_threshold"])
    return {"alert_threshold": alert_config["score_threshold"]}


@app.get("/api/timeseries/{symbol}")
async def get_timeseries(
    symbol: str,
    limit: int = Query(default=120, ge=1, le=500),
    interval: str = Query(default="15m", pattern="^(1m|5m|15m|1h|4h)$"),
):
    base = symbol.strip().upper().removesuffix("USDT")
    pair = f"{base}USDT"
    candles = latest_candles.get(base, []) if interval == "15m" else []
    state_entry = latest_state.get(base, {})
    indicators = state_entry.get("indicators")
    provider = state_entry.get("exchanges", {}).get("provider", get_exchange_config()["provider"])

    source = "redis" if store.uses_redis else "memory"
    points: List[Dict] = []
    if supa.enabled:
        rows = await supa.fetch_market_history(pair, limit=limit)
        if rows:
            source = "supabase"
            points = rows

    if not points:
        points = (await store.get_history(base))[-limit:]

    oi_series: List[Dict] = []
    funding_series: List[Dict] = []
    streams_disabled = os.getenv("DISABLE_BACKGROUND_STREAMS", "").lower() in ("1", "true", "yes")
    if not streams_disabled:
        now = time.time()
        cache_key = f"{base}:{interval}"
        if interval != "15m":
            cached_int = candle_interval_cache.get(cache_key)
            if cached_int and (now - cached_int.get("fetched_at", 0.0)) < 25.0:
                candles = cached_int.get("candles", [])
        cached = historical_series_cache.get(base)
        need_hist = not cached or (now - cached.get("fetched_at", 0.0)) > 300.0
        need_candles = not candles
        if need_hist or need_candles:
            try:
                async with httpx.AsyncClient(timeout=5.0) as client:
                    if need_hist:
                        hist_data = await fetch_historical_derivatives_series(client, base, limit=60)
                        cached = {"fetched_at": now, **hist_data}
                        historical_series_cache[base] = cached
                    if need_candles:
                        ctx = await fetch_market_context(client, base, interval=interval)
                        candles = [
                            {
                                "time": c.ts,
                                "open": c.open,
                                "high": c.high,
                                "low": c.low,
                                "close": c.close,
                                "volume": c.volume,
                            }
                            for c in ctx.get("candles", [])
                        ]
                        if candles:
                            if interval == "15m":
                                latest_candles[base] = candles
                            else:
                                candle_interval_cache[cache_key] = {
                                    "fetched_at": now,
                                    "candles": candles,
                                }
            except Exception as exc:
                print(f"[Timeseries Backfill Error] {base} ({interval}): {exc}")
                cached = cached or {}
        oi_series = (cached or {}).get("oi_series", [])
        funding_series = (cached or {}).get("funding_series", [])
        lsr_series = (cached or {}).get("lsr_series", [])
        taker_series = (cached or {}).get("taker_series", [])
    else:
        lsr_series = []
        taker_series = []

    return {
        "symbol": pair,
        "interval": interval,
        "provider": provider,
        "source": source,
        "points": points,
        "candles": candles,
        "oi_series": oi_series,
        "funding_series": funding_series,
        "lsr_series": lsr_series,
        "taker_series": taker_series,
        "indicators": indicators,
    }


@app.websocket("/ws/live")
async def ws_live(ws: WebSocket):
    await ws.accept()
    connected_clients.add(ws)
    try:
        if latest_state:
            await ws.send_json(_sorted_signals_payload())
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        connected_clients.discard(ws)
