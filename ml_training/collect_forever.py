"""24/7 resumable Binance USDT perpetuals 15m collector and 30-day top-100 backfill."""

import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import httpx
import pandas as pd
import websockets

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.exchanges import (
    BinanceRateLimiter,
    _extract_usdt_base,
    binance_rate_limiter,
    build_auth_headers,
    discover_binance_usdt_perpetuals,
    get_binance_base_url,
    get_exchange_config,
    scan_all_binance_symbols,
)
from backend.indicators import Candle, compute_indicators
from ml_training.fetch_history import _bucket_15m, align_exchange_history_rows

DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "market_history.db"
DEFAULT_ALL_CSV_PATH = Path(__file__).resolve().parent / "dataset" / "all_symbols_30d.csv"


def init_db(db_path: Path = DEFAULT_DB_PATH) -> Path:
    """Initializes SQLite tables for 15m market history and crash-recovery checkpoints."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(db_path), timeout=30.0) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS market_history_15m (
                symbol TEXT NOT NULL,
                raw_symbol TEXT NOT NULL,
                ts_bucket INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                price REAL NOT NULL,
                open_interest_usd REAL NOT NULL,
                oi_change_pct REAL NOT NULL DEFAULT 0.0,
                funding_rate REAL NOT NULL DEFAULT 0.0,
                funding_annualized REAL NOT NULL DEFAULT 0.0,
                long_short_ratio REAL NOT NULL DEFAULT 1.0,
                taker_buy_sell_ratio REAL NOT NULL DEFAULT 1.0,
                volume_24h REAL NOT NULL DEFAULT 0.0,
                long_liq_15m REAL NOT NULL DEFAULT 0.0,
                short_liq_15m REAL NOT NULL DEFAULT 0.0,
                rsi_14 REAL NOT NULL DEFAULT 50.0,
                atr_pct REAL NOT NULL DEFAULT 0.8,
                volume_spike_ratio REAL NOT NULL DEFAULT 1.0,
                oi_price_divergence REAL NOT NULL DEFAULT 0.0,
                price_change_15m_pct REAL NOT NULL DEFAULT 0.0,
                PRIMARY KEY (symbol, ts_bucket)
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_mh_ts ON market_history_15m (ts_bucket, symbol);"
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS collector_checkpoints (
                task_name TEXT PRIMARY KEY,
                last_ts INTEGER NOT NULL DEFAULT 0,
                details TEXT NOT NULL DEFAULT '{}',
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.commit()
    return db_path


def get_checkpoint(db_path: Path, task_name: str) -> Optional[Dict[str, Any]]:
    init_db(db_path)
    with sqlite3.connect(str(db_path), timeout=30.0) as conn:
        row = conn.execute(
            "SELECT last_ts, details, updated_at FROM collector_checkpoints WHERE task_name = ?",
            (task_name,),
        ).fetchone()
    if not row:
        return None
    try:
        details = json.loads(row[1]) if row[1] else {}
    except json.JSONDecodeError:
        details = {}
    return {"last_ts": int(row[0]), "details": details, "updated_at": str(row[2])}


def set_checkpoint(
    db_path: Path, task_name: str, last_ts: int, details: Optional[Dict[str, Any]] = None
) -> None:
    init_db(db_path)
    now_iso = datetime.now(timezone.utc).isoformat()
    payload = json.dumps(details or {})
    with sqlite3.connect(str(db_path), timeout=30.0) as conn:
        conn.execute(
            """
            INSERT INTO collector_checkpoints (task_name, last_ts, details, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(task_name) DO UPDATE SET
                last_ts = excluded.last_ts,
                details = excluded.details,
                updated_at = excluded.updated_at
            """,
            (task_name, int(last_ts), payload, now_iso),
        )
        conn.commit()


def upsert_history_rows(db_path: Path, rows: List[Dict[str, Any]]) -> int:
    """Idempotently upserts 15m rows by (symbol, ts_bucket) for crash-safe resumption."""
    if not rows:
        return 0
    init_db(db_path)
    params: List[Tuple[Any, ...]] = []
    for r in rows:
        ts_val = r.get("ts_bucket")
        if ts_val is None and r.get("created_at"):
            ts_val = _bucket_15m(
                int(pd.Timestamp(r["created_at"]).timestamp())
            )
        ts_bucket = int(ts_val or _bucket_15m(int(time.time())))
        created_at = str(
            r.get("created_at")
            or datetime.fromtimestamp(ts_bucket, tz=timezone.utc).isoformat()
        )
        params.append(
            (
                str(r["symbol"]),
                str(r.get("raw_symbol") or r["symbol"]),
                ts_bucket,
                created_at,
                float(r.get("price", 0.0)),
                float(r.get("open_interest_usd", 0.0)),
                float(r.get("oi_change_pct", 0.0)),
                float(r.get("funding_rate", 0.0)),
                float(r.get("funding_annualized", 0.0)),
                float(r.get("long_short_ratio", 1.0)),
                float(r.get("taker_buy_sell_ratio", 1.0)),
                float(r.get("volume_24h", 0.0)),
                float(r.get("long_liq_15m", 0.0)),
                float(r.get("short_liq_15m", 0.0)),
                float(r.get("rsi_14", 50.0)),
                float(r.get("atr_pct", 0.8)),
                float(r.get("volume_spike_ratio", 1.0)),
                float(r.get("oi_price_divergence", 0.0)),
                float(r.get("price_change_15m_pct", 0.0)),
            )
        )

    with sqlite3.connect(str(db_path), timeout=30.0) as conn:
        conn.executemany(
            """
            INSERT INTO market_history_15m (
                symbol, raw_symbol, ts_bucket, created_at, price, open_interest_usd,
                oi_change_pct, funding_rate, funding_annualized, long_short_ratio,
                taker_buy_sell_ratio, volume_24h, long_liq_15m, short_liq_15m,
                rsi_14, atr_pct, volume_spike_ratio, oi_price_divergence, price_change_15m_pct
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(symbol, ts_bucket) DO UPDATE SET
                price = excluded.price,
                open_interest_usd = excluded.open_interest_usd,
                oi_change_pct = excluded.oi_change_pct,
                funding_rate = excluded.funding_rate,
                funding_annualized = excluded.funding_annualized,
                long_short_ratio = excluded.long_short_ratio,
                taker_buy_sell_ratio = excluded.taker_buy_sell_ratio,
                volume_24h = CASE WHEN excluded.volume_24h > 0 THEN excluded.volume_24h ELSE market_history_15m.volume_24h END,
                long_liq_15m = MAX(market_history_15m.long_liq_15m, excluded.long_liq_15m),
                short_liq_15m = MAX(market_history_15m.short_liq_15m, excluded.short_liq_15m),
                rsi_14 = excluded.rsi_14,
                atr_pct = excluded.atr_pct,
                volume_spike_ratio = excluded.volume_spike_ratio,
                oi_price_divergence = excluded.oi_price_divergence,
                price_change_15m_pct = excluded.price_change_15m_pct
            """,
            params,
        )
        conn.commit()
    return len(params)


def export_db_to_csv(db_path: Path = DEFAULT_DB_PATH, out_csv: Path = DEFAULT_ALL_CSV_PATH) -> Path:
    """Exports market_history_15m chronologically to CSV for inspection or portable training."""
    init_db(db_path)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(db_path), timeout=30.0) as conn:
        df = pd.read_sql_query(
            "SELECT * FROM market_history_15m ORDER BY created_at ASC, symbol ASC",
            conn,
        )
    df.to_csv(out_csv, index=False)
    return out_csv


def _recent_symbol_history(conn: sqlite3.Connection, symbol: str, limit: int = 32) -> List[Tuple]:
    return conn.execute(
        """
        SELECT ts_bucket, price, open_interest_usd, volume_24h
        FROM market_history_15m
        WHERE symbol = ?
        ORDER BY ts_bucket DESC
        LIMIT ?
        """,
        (symbol, limit),
    ).fetchall()


async def _fetch_taker_ratio(
    client: httpx.AsyncClient,
    raw_sym: str,
    base_url: str,
    headers: Dict[str, str],
    limiter: BinanceRateLimiter,
    sem: asyncio.Semaphore,
) -> Tuple[str, float]:
    async with sem:
        await limiter.acquire()
        try:
            res = await client.get(
                f"{base_url}/futures/data/takerlongshortRatio?symbol={raw_sym}&period=15m&limit=1",
                headers=headers,
            )
            limiter.update_from_headers(res.headers)
            if res.status_code == 200:
                data = res.json()
                if isinstance(data, list) and data:
                    val = float(data[0].get("buySellRatio") or 1.0)
                    if val > 0:
                        return raw_sym, val
        except Exception:
            pass
    return raw_sym, 1.0


async def _scan_all_bybit_symbols(client: httpx.AsyncClient) -> List[Dict[str, Any]]:
    """Fallback bulk scanner using Bybit V5 linear tickers when Binance Futures is blocked/unreachable."""
    bybit_base = os.getenv("BYBIT_BASE_URL", "https://api.bybit.com").strip().rstrip("/") or "https://api.bybit.com"
    res = await client.get(f"{bybit_base}/v5/market/tickers?category=linear")
    if res.status_code != 200:
        return []
    rows = res.json().get("result", {}).get("list", [])
    out: List[Dict[str, Any]] = []
    for r in rows:
        raw_sym = str(r.get("symbol") or "")
        if not raw_sym.endswith("USDT"):
            continue
        price = float(r.get("lastPrice") or 0.0)
        if price <= 0:
            continue
        base = _extract_usdt_base(raw_sym) or raw_sym.removesuffix("USDT")
        out.append(
            {
                "raw_symbol": raw_sym,
                "base": base,
                "symbol": f"{base}USDT",
                "price": price,
                "total_oi_usd": float(r.get("openInterestValue") or 0.0),
                "binance_oi_usd": 0.0,
                "weighted_funding": float(r.get("fundingRate") or 0.0),
                "volume_24h": float(r.get("turnover24h") or 0.0),
                "price_change_24h_pct": round(float(r.get("price24hPcnt") or 0.0) * 100.0, 2),
                "long_short_ratio": 1.0,
            }
        )
    return out


async def collect_once(
    db_path: Path = DEFAULT_DB_PATH,
    client: Optional[httpx.AsyncClient] = None,
    liq_buckets: Optional[Dict[Tuple[str, int], Dict[str, float]]] = None,
    rate_limiter: Optional[BinanceRateLimiter] = None,
    ts_now: Optional[int] = None,
) -> int:
    """Runs one full all-symbol 15m collection cycle and persists rows + checkpoint."""
    init_db(db_path)
    limiter = rate_limiter or binance_rate_limiter
    cfg = get_exchange_config()
    headers = build_auth_headers("binance", cfg)
    base_url = get_binance_base_url()
    bucket_ts = _bucket_15m(int(ts_now if ts_now is not None else time.time()))
    created_iso = datetime.fromtimestamp(bucket_ts, tz=timezone.utc).isoformat()
    liq_map = liq_buckets or {}

    owns_client = client is None
    if owns_client:
        client = httpx.AsyncClient(timeout=15.0)

    try:
        used_fallback = False
        snapshots: List[Dict[str, Any]] = []
        if cfg.get("provider") != "bybit":
            try:
                snapshots = await scan_all_binance_symbols(
                    client, rate_limiter=limiter, max_concurrency=20
                )
            except Exception:
                snapshots = []
        if not snapshots:
            snapshots = await _scan_all_bybit_symbols(client)
            used_fallback = True
        if not snapshots:
            return 0

        top_100 = sorted(snapshots, key=lambda r: r["volume_24h"], reverse=True)[:100]
        taker_map: Dict[str, float] = {}
        if not used_fallback:
            sem = asyncio.Semaphore(12)
            taker_results = await asyncio.gather(
                *[
                    _fetch_taker_ratio(client, r["raw_symbol"], base_url, headers, limiter, sem)
                    for r in top_100
                ]
            )
            taker_map = dict(taker_results)

        rows_to_store: List[Dict[str, Any]] = []
        with sqlite3.connect(str(db_path), timeout=30.0) as conn:
            for item in snapshots:
                sym = item["symbol"]
                raw_sym = item["raw_symbol"]
                price = float(item["price"])
                oi_usd = float(item["total_oi_usd"])
                funding = float(item["weighted_funding"])
                funding_ann = round(funding * 1095.0 * 100.0, 2)
                hist = list(reversed(_recent_symbol_history(conn, sym, limit=30)))

                # Causal 1h (4 bars) OI change & simple indicator derivations from prior SQLite rows
                past_same_or_prev = [h for h in hist if int(h[0]) < bucket_ts]
                oi_change_pct = 0.0
                price_change_1h_pct = 0.0
                candles: List[Candle] = []
                for h_ts, h_px, _, h_vol in past_same_or_prev[-29:]:
                    candles.append(
                        Candle(
                            ts=int(h_ts),
                            open=float(h_px),
                            high=float(h_px),
                            low=float(h_px),
                            close=float(h_px),
                            volume=max(float(h_vol) / 96.0, 1.0),
                        )
                    )
                candles.append(
                    Candle(
                        ts=bucket_ts,
                        open=price,
                        high=price,
                        low=price,
                        close=price,
                        volume=max(float(item["volume_24h"]) / 96.0, 1.0),
                    )
                )
                if len(past_same_or_prev) >= 4:
                    oi_ref = float(past_same_or_prev[-4][2])
                    px_ref = float(past_same_or_prev[-4][1])
                    if oi_ref > 0:
                        oi_change_pct = round(((oi_usd - oi_ref) / oi_ref) * 100.0, 2)
                    if px_ref > 0:
                        price_change_1h_pct = ((price - px_ref) / px_ref) * 100.0
                elif past_same_or_prev:
                    oi_ref = float(past_same_or_prev[0][2])
                    px_ref = float(past_same_or_prev[0][1])
                    if oi_ref > 0:
                        oi_change_pct = round(((oi_usd - oi_ref) / oi_ref) * 100.0, 2)
                    if px_ref > 0:
                        price_change_1h_pct = ((price - px_ref) / px_ref) * 100.0

                ind = compute_indicators(
                    candles=candles,
                    oi_change_pct=oi_change_pct,
                    price_change_pct=price_change_1h_pct,
                    long_short_ratio=float(item.get("long_short_ratio", 1.0)),
                )
                liq_entry = liq_map.get((sym, bucket_ts), {})
                rows_to_store.append(
                    {
                        "symbol": sym,
                        "raw_symbol": raw_sym,
                        "ts_bucket": bucket_ts,
                        "created_at": created_iso,
                        "price": price,
                        "open_interest_usd": oi_usd,
                        "oi_change_pct": oi_change_pct,
                        "funding_rate": funding,
                        "funding_annualized": funding_ann,
                        "long_short_ratio": float(item.get("long_short_ratio", 1.0)),
                        "taker_buy_sell_ratio": round(float(taker_map.get(raw_sym, 1.0)), 4),
                        "volume_24h": float(item.get("volume_24h", 0.0)),
                        "long_liq_15m": float(liq_entry.get("long_liq_15m", 0.0)),
                        "short_liq_15m": float(liq_entry.get("short_liq_15m", 0.0)),
                        "rsi_14": ind.rsi_14,
                        "atr_pct": ind.atr_pct,
                        "volume_spike_ratio": ind.volume_spike_ratio,
                        "oi_price_divergence": ind.oi_price_divergence,
                        "price_change_15m_pct": ind.price_change_15m_pct,
                    }
                )

        stored = upsert_history_rows(db_path, rows_to_store)
        set_checkpoint(
            db_path,
            "collect_forever_last_cycle",
            bucket_ts,
            {"rows_written": stored, "symbols": len(snapshots)},
        )
        return stored
    finally:
        if owns_client:
            await client.aclose()


async def _consume_force_order_ws(
    liq_buckets: Dict[Tuple[str, int], Dict[str, float]],
    stop_event: asyncio.Event,
) -> None:
    """Streams Binance !forceOrder@arr and aggregates 15m liquidation USD sums per symbol."""
    ws_url = "wss://fstream.binance.com/ws/!forceOrder@arr"
    while not stop_event.is_set():
        try:
            async with websockets.connect(ws_url, ping_interval=20, ping_timeout=20) as ws:
                while not stop_event.is_set():
                    try:
                        raw_msg = await asyncio.wait_for(ws.recv(), timeout=5.0)
                    except asyncio.TimeoutError:
                        continue
                    data = json.loads(raw_msg)
                    events = data if isinstance(data, list) else [data]
                    for evt in events:
                        order = evt.get("o", {})
                        raw_sym = str(order.get("s", ""))
                        base = _extract_usdt_base(raw_sym)
                        if not base:
                            continue
                        sym = f"{base}USDT"
                        side = str(order.get("S", ""))
                        px = float(order.get("ap") or order.get("p") or 0.0)
                        qty = float(order.get("q") or 0.0)
                        usd = px * qty
                        if usd <= 0:
                            continue
                        bucket_ts = _bucket_15m(int(time.time()))
                        slot = liq_buckets.setdefault(
                            (sym, bucket_ts), {"long_liq_15m": 0.0, "short_liq_15m": 0.0}
                        )
                        if side == "SELL":
                            slot["long_liq_15m"] += usd
                        elif side == "BUY":
                            slot["short_liq_15m"] += usd
        except Exception:
            if not stop_event.is_set():
                await asyncio.sleep(5.0)


async def _paginated_binance_get(
    client: httpx.AsyncClient,
    url: str,
    start_ms: int,
    end_ms: int,
    limit: int,
    ts_key: Optional[str],
    headers: Dict[str, str],
    limiter: BinanceRateLimiter,
    max_pages: int = 8,
) -> List[Any]:
    """Fetches paginated time-series chunks backward from end_ms down to start_ms."""
    collected: List[Any] = []
    cursor_end = end_ms
    for _ in range(max_pages):
        if cursor_end <= start_ms:
            break
        await limiter.acquire()
        sep = "&" if "?" in url else "?"
        full_url = f"{url}{sep}limit={limit}&endTime={cursor_end}"
        try:
            res = await client.get(full_url, headers=headers)
            limiter.update_from_headers(res.headers)
            if res.status_code == 429:
                await asyncio.sleep(10.0)
                continue
            if res.status_code != 200:
                break
            chunk = res.json()
            if not isinstance(chunk, list) or not chunk:
                break
            collected.extend(chunk)
            ts_vals = [
                int(r[0]) if ts_key is None else int(r.get(ts_key, 0))
                for r in chunk
            ]
            oldest_ts = min(ts_vals) if ts_vals else 0
            if oldest_ts <= start_ms or oldest_ts >= cursor_end or len(chunk) < limit:
                break
            cursor_end = oldest_ts - 1
        except Exception:
            break
    # Deduplicate and sort ascending
    dedup: Dict[int, Any] = {}
    for row in collected:
        row_ts = int(row[0]) if ts_key is None else int(row.get(ts_key, 0))
        if start_ms <= row_ts <= end_ms:
            dedup[row_ts] = row
    return [dedup[k] for k in sorted(dedup.keys())]


async def _safe_get(
    client: httpx.AsyncClient, url: str, headers: Optional[Dict[str, str]] = None, retries: int = 3
) -> Optional[httpx.Response]:
    for attempt in range(retries):
        try:
            res = await client.get(url, headers=headers or {})
            if res.status_code == 429:
                await asyncio.sleep(2.0 * (attempt + 1))
                continue
            return res
        except Exception:
            if attempt < retries - 1:
                await asyncio.sleep(0.5 * (attempt + 1))
    return None


async def _fetch_bybit_symbol_30d(
    client: httpx.AsyncClient,
    bybit_base: str,
    raw_sym: str,
    start_ms: int,
    end_ms: int,
) -> Tuple[List[List], List[Dict], List[Dict], List[Dict]]:
    """Fetches 30d 15m klines, OI, funding, and L/S ratio for one Bybit linear USDT symbol."""
    klines_map: Dict[int, List] = {}
    end_cursor = end_ms
    for _ in range(4):
        res = await _safe_get(
            client,
            f"{bybit_base}/v5/market/kline?category=linear&symbol={raw_sym}&interval=15&limit=1000&end={end_cursor}",
        )
        if res is None or res.status_code != 200:
            break
        rows = res.json().get("result", {}).get("list", [])
        if not rows:
            break
        min_ts = end_cursor
        for r in rows:
            ts_ms = int(r[0])
            if start_ms <= ts_ms <= end_ms:
                klines_map[ts_ms] = [ts_ms, r[1], r[2], r[3], r[4], r[5]]
            min_ts = min(min_ts, ts_ms)
        if min_ts <= start_ms or len(rows) < 1000:
            break
        end_cursor = min_ts - 1
    klines = [klines_map[k] for k in sorted(klines_map.keys())]
    close_by_bucket = {_bucket_15m(int(k[0]) // 1000): float(k[4]) for k in klines}

    oi_map: Dict[int, Dict] = {}
    cursor = ""
    for _ in range(16):
        q = f"{bybit_base}/v5/market/open-interest?category=linear&symbol={raw_sym}&intervalTime=15min&limit=200"
        if cursor:
            q += f"&cursor={cursor}"
        res = await _safe_get(client, q)
        if res is None or res.status_code != 200:
            break
        result = res.json().get("result", {})
        rows = result.get("list", [])
        if not rows:
            break
        oldest = end_ms
        for r in rows:
            ts_ms = int(r.get("timestamp", 0))
            oldest = min(oldest, ts_ms)
            if start_ms <= ts_ms <= end_ms:
                b = _bucket_15m(ts_ms // 1000)
                px = close_by_bucket.get(b, 0.0)
                oi_qty = float(r.get("openInterest") or 0.0)
                if px > 0 and oi_qty > 0:
                    oi_map[ts_ms] = {"timestamp": ts_ms, "sumOpenInterestValue": str(oi_qty * px)}
        cursor = str(result.get("nextPageCursor") or "")
        if not cursor or oldest <= start_ms:
            break
    oi_rows = [oi_map[k] for k in sorted(oi_map.keys())]

    f_res = await _safe_get(
        client,
        f"{bybit_base}/v5/market/funding/history?category=linear&symbol={raw_sym}&limit=200",
    )
    funding_rows: List[Dict] = []
    if f_res is not None and f_res.status_code == 200:
        for r in f_res.json().get("result", {}).get("list", []):
            funding_rows.append(
                {
                    "fundingTime": int(r.get("fundingRateTimestamp", 0)),
                    "fundingRate": float(r.get("fundingRate") or 0.0),
                }
            )

    lsr_map: Dict[int, Dict] = {}
    lsr_cursor = ""
    for _ in range(3):
        q = f"{bybit_base}/v5/market/account-ratio?category=linear&symbol={raw_sym}&period=15min&limit=500"
        if lsr_cursor:
            q += f"&cursor={lsr_cursor}"
        res = await _safe_get(client, q)
        if res is None or res.status_code != 200:
            break
        result = res.json().get("result", {})
        rows = result.get("list", [])
        if not rows:
            break
        for r in rows:
            ts_ms = int(r.get("timestamp", 0))
            buy_r = float(r.get("buyRatio") or 0.0)
            sell_r = float(r.get("sellRatio") or 0.0)
            if sell_r > 0 and start_ms <= ts_ms <= end_ms:
                lsr_map[ts_ms] = {"timestamp": ts_ms, "longShortRatio": str(buy_r / sell_r)}
        lsr_cursor = str(result.get("nextPageCursor") or "")
        if not lsr_cursor:
            break
    lsr_rows = [lsr_map[k] for k in sorted(lsr_map.keys())]
    return klines, oi_rows, funding_rows, lsr_rows


async def backfill_top100_30d(
    db_path: Path = DEFAULT_DB_PATH,
    days: int = 30,
    top_n: int = 100,
    force: bool = False,
    rate_limiter: Optional[BinanceRateLimiter] = None,
) -> Dict[str, Any]:
    """Resumable 30-day backfill using openInterestHist (with Bybit fallback if Binance blocked)."""
    init_db(db_path)
    limiter = rate_limiter or binance_rate_limiter
    cfg = get_exchange_config()
    headers = build_auth_headers("binance", cfg)
    base_url = get_binance_base_url()
    bybit_base = os.getenv("BYBIT_BASE_URL", "https://api.bybit.com").strip().rstrip("/") or "https://api.bybit.com"

    end_ms = int(time.time() * 1000)
    start_ms = end_ms - (days * 86400 * 1000)

    ckpt = get_checkpoint(db_path, "backfill_top100_30d")
    completed_syms: set = set()
    if ckpt and not force:
        completed_syms = set(ckpt.get("details", {}).get("completed_raw_symbols", []))

    use_bybit = cfg.get("provider") == "bybit"
    async with httpx.AsyncClient(timeout=20.0) as client:
        universe: List[str] = []
        vol_map: Dict[str, float] = {}
        if not use_bybit:
            try:
                universe = await discover_binance_usdt_perpetuals(client, headers=headers, rate_limiter=limiter)
                await limiter.acquire()
                tick_res = await client.get(f"{base_url}/fapi/v1/ticker/24hr", headers=headers)
                limiter.update_from_headers(tick_res.headers)
                tick_rows = tick_res.json() if tick_res.status_code == 200 and isinstance(tick_res.json(), list) else []
                vol_map = {str(r["symbol"]): float(r.get("quoteVolume") or 0.0) for r in tick_rows if r.get("symbol")}
            except Exception as exc:
                print(f"[backfill_top100_30d] Binance unavailable ({type(exc).__name__}), falling back to Bybit")
                use_bybit = True

        if use_bybit:
            bybit_rows = await _scan_all_bybit_symbols(client)
            universe = [r["raw_symbol"] for r in bybit_rows]
            vol_map = {r["raw_symbol"]: float(r["volume_24h"]) for r in bybit_rows}

        ranked = sorted(universe, key=lambda s: vol_map.get(s, 0.0), reverse=True)[:top_n]
        sem = asyncio.Semaphore(6)
        total_rows_written = 0

        async def _backfill_one(raw_sym: str) -> int:
            if raw_sym in completed_syms:
                return 0
            base = _extract_usdt_base(raw_sym) or raw_sym.removesuffix("USDT")
            vol_24h = vol_map.get(raw_sym, 0.0)
            taker_rows: List[Dict] = []
            async with sem:
                if use_bybit:
                    klines, oi_rows, funding_rows, lsr_rows = await _fetch_bybit_symbol_30d(
                        client, bybit_base, raw_sym, start_ms=start_ms, end_ms=end_ms
                    )
                else:
                    klines, oi_rows, lsr_rows, taker_rows = await asyncio.gather(
                        _paginated_binance_get(
                            client,
                            f"{base_url}/fapi/v1/klines?symbol={raw_sym}&interval=15m",
                            start_ms=start_ms,
                            end_ms=end_ms,
                            limit=1500,
                            ts_key=None,
                            headers=headers,
                            limiter=limiter,
                            max_pages=3,
                        ),
                        _paginated_binance_get(
                            client,
                            f"{base_url}/futures/data/openInterestHist?symbol={raw_sym}&period=15m",
                            start_ms=start_ms,
                            end_ms=end_ms,
                            limit=500,
                            ts_key="timestamp",
                            headers=headers,
                            limiter=limiter,
                            max_pages=6,
                        ),
                        _paginated_binance_get(
                            client,
                            f"{base_url}/futures/data/globalLongShortAccountRatio?symbol={raw_sym}&period=15m",
                            start_ms=start_ms,
                            end_ms=end_ms,
                            limit=500,
                            ts_key="timestamp",
                            headers=headers,
                            limiter=limiter,
                            max_pages=2,
                        ),
                        _paginated_binance_get(
                            client,
                            f"{base_url}/futures/data/takerlongshortRatio?symbol={raw_sym}&period=15m",
                            start_ms=start_ms,
                            end_ms=end_ms,
                            limit=500,
                            ts_key="timestamp",
                            headers=headers,
                            limiter=limiter,
                            max_pages=1,
                        ),
                    )
                    await limiter.acquire()
                    f_res = await client.get(
                        f"{base_url}/fapi/v1/fundingRate?symbol={raw_sym}&limit=1000",
                        headers=headers,
                    )
                    limiter.update_from_headers(f_res.headers)
                    funding_rows = f_res.json() if f_res.status_code == 200 and isinstance(f_res.json(), list) else []

            aligned = align_exchange_history_rows(base, klines, oi_rows, funding_rows, lsr_rows)
            if not aligned:
                completed_syms.add(raw_sym)
                set_checkpoint(
                    db_path,
                    "backfill_top100_30d",
                    int(time.time()),
                    {"completed_raw_symbols": sorted(completed_syms), "target_top_n": top_n},
                )
                return 0

            taker_map = {
                _bucket_15m(int(r.get("timestamp", 0)) // 1000): float(r.get("buySellRatio") or 1.0)
                for r in taker_rows
                if int(r.get("timestamp", 0)) > 0
            }
            for row in aligned:
                ts_b = _bucket_15m(int(pd.Timestamp(row["created_at"]).timestamp()))
                row["ts_bucket"] = ts_b
                row["raw_symbol"] = raw_sym
                row["taker_buy_sell_ratio"] = round(taker_map.get(ts_b, 1.0), 4)
                row["volume_24h"] = vol_24h
                row["funding_rate"] = float(row["funding_annualized"]) / (1095.0 * 100.0)

            written = upsert_history_rows(db_path, aligned)
            completed_syms.add(raw_sym)
            set_checkpoint(
                db_path,
                "backfill_top100_30d",
                int(time.time()),
                {"completed_raw_symbols": sorted(completed_syms), "target_top_n": top_n},
            )
            return written

        for idx, sym in enumerate(ranked, start=1):
            written = await _backfill_one(sym)
            total_rows_written += written
            if idx % 10 == 0 or idx == len(ranked):
                print(
                    f"[backfill_top100_30d] progress {idx}/{len(ranked)} "
                    f"completed={len(completed_syms)} rows_written={total_rows_written}"
                )

    return {
        "symbols_targeted": len(ranked),
        "symbols_completed": len(completed_syms),
        "rows_written": total_rows_written,
        "db_path": str(db_path),
    }


async def collect_forever(
    db_path: Path = DEFAULT_DB_PATH,
    interval_sec: int = 900,
    max_cycles: Optional[int] = None,
) -> None:
    """24/7 loop collecting all symbols every 15 minutes with live !forceOrder@arr liquidation stream."""
    init_db(db_path)
    liq_buckets: Dict[Tuple[str, int], Dict[str, float]] = {}
    stop_event = asyncio.Event()
    ws_task = asyncio.create_task(_consume_force_order_ws(liq_buckets, stop_event))
    cycles = 0
    try:
        while max_cycles is None or cycles < max_cycles:
            try:
                written = await collect_once(db_path=db_path, liq_buckets=liq_buckets)
                print(
                    f"[collect_forever] cycle={cycles + 1} rows_written={written} "
                    f"ts={datetime.now(timezone.utc).isoformat()}"
                )
                # Evict liquidation buckets older than 2 hours
                cutoff = _bucket_15m(int(time.time()) - 7200)
                stale_keys = [k for k in liq_buckets if k[1] < cutoff]
                for k in stale_keys:
                    liq_buckets.pop(k, None)
            except Exception as exc:
                print(f"[collect_forever] cycle error (will resume cleanly): {exc}")
            cycles += 1
            if max_cycles is not None and cycles >= max_cycles:
                break
            await asyncio.sleep(interval_sec)
    finally:
        stop_event.set()
        ws_task.cancel()
        try:
            await ws_task
        except asyncio.CancelledError:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description="24/7 LiquidationAI all-symbol 15m data collector & 30d backfill.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--backfill-top", type=int, default=0, help="If > 0, backfill last N days for top-K symbols")
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--once", action="store_true", help="Run one all-symbol collection cycle and exit")
    parser.add_argument("--interval", type=int, default=900, help="Collection interval in seconds (default 900)")
    parser.add_argument("--force-backfill", action="store_true")
    parser.add_argument("--export-csv", type=Path, default=None)
    args = parser.parse_args()

    if args.backfill_top > 0:
        res = asyncio.run(
            backfill_top100_30d(
                db_path=args.db, days=args.days, top_n=args.backfill_top, force=args.force_backfill
            )
        )
        print(json.dumps(res, indent=2))
    elif args.once:
        count = asyncio.run(collect_once(db_path=args.db))
        print(json.dumps({"rows_written": count, "db_path": str(args.db)}, indent=2))
    elif args.export_csv:
        out = export_db_to_csv(args.db, args.export_csv)
        print(f"Exported SQLite history to {out}")
    else:
        asyncio.run(collect_forever(db_path=args.db, interval_sec=args.interval))


if __name__ == "__main__":
    main()
