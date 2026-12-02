"""Multi-exchange public & API-key-authenticated ingestion (Binance, Bybit, OKX, Delta, Shark, Coinglass, Custom)."""

import asyncio
import hashlib
import hmac
import json
import os
import time
from typing import Dict, List, Optional, Tuple

import httpx
import websockets

try:
    from .indicators import Candle
    from .state_store import UpstashStateStore
except ImportError:
    from indicators import Candle
    from state_store import UpstashStateStore

SYMBOLS = ["BTC", "ETH", "SOL", "DOGE", "SUI"]
THOUSAND_PREFIX_SYMBOLS = {"PEPE", "SHIB", "BONK", "FLOKI", "SATS", "RATS", "LUNC"}
BINANCE_UNIVERSE_CACHE: Dict[str, object] = {"symbols": [], "fetched_at": 0.0}
BINANCE_UNIVERSE_TTL_SEC = 3600.0


class BinanceRateLimiter:
    """Tracks X-MBX-USED-WEIGHT-1M and backs off at 80% of 2400 weight/minute."""

    def __init__(self, max_weight: int = 2400, backoff_ratio: float = 0.80):
        self.max_weight = max_weight
        self.backoff_ratio = backoff_ratio
        self.backoff_threshold = int(max_weight * backoff_ratio)
        self.used_weight_1m: int = 0
        self.backoff_count: int = 0
        self.last_updated_at: float = 0.0

    def update_from_headers(self, headers: httpx.Headers) -> None:
        raw = headers.get("x-mbx-used-weight-1m") or headers.get("X-MBX-USED-WEIGHT-1M")
        if raw is None:
            return
        try:
            self.used_weight_1m = int(raw)
            self.last_updated_at = time.time()
        except ValueError:
            pass

    @property
    def is_throttled(self) -> bool:
        return self.used_weight_1m >= self.backoff_threshold

    async def acquire(self, backoff_sleep: float = 1.5) -> bool:
        """Waits when weight >= 80% of 2400; returns True if backoff triggered."""
        if self.last_updated_at and (time.time() - self.last_updated_at) >= 60.0:
            self.used_weight_1m = 0
        if self.is_throttled:
            self.backoff_count += 1
            print(
                f"[BinanceRateLimiter] Weight {self.used_weight_1m}/{self.max_weight} "
                f">= {self.backoff_threshold}; backing off {backoff_sleep}s"
            )
            await asyncio.sleep(backoff_sleep)
            self.used_weight_1m = 0
            self.last_updated_at = time.time()
            return True
        return False


binance_rate_limiter = BinanceRateLimiter()


def get_binance_base_url() -> str:
    return os.getenv("BINANCE_BASE_URL", "https://fapi.binance.com").strip().rstrip("/") or "https://fapi.binance.com"


def get_bybit_base_url() -> str:
    return os.getenv("BYBIT_BASE_URL", "https://api.bybit.com").strip().rstrip("/") or "https://api.bybit.com"


def get_okx_base_url() -> str:
    return os.getenv("OKX_BASE_URL", "https://www.okx.com").strip().rstrip("/") or "https://www.okx.com"


def _binance_bybit_pair(sym: str) -> str:
    return f"1000{sym}USDT" if sym in THOUSAND_PREFIX_SYMBOLS else f"{sym}USDT"


def _extract_usdt_base(symbol: str) -> str:
    if not symbol.endswith("USDT"):
        return ""
    base = symbol[:-4]
    if base.startswith("1000") and base[4:] in THOUSAND_PREFIX_SYMBOLS:
        return base[4:]
    return base
OKX_CT_VAL_CACHE: Dict[str, float] = {}


def get_exchange_config() -> Dict[str, str]:
    """Reads active exchange provider and optional API keys from environment variables."""
    return {
        "provider": os.getenv("EXCHANGE_PROVIDER", "multi").strip().lower() or "multi",
        "binance_api_key": os.getenv("BINANCE_API_KEY", "").strip(),
        "bybit_api_key": os.getenv("BYBIT_API_KEY", "").strip(),
        "okx_api_key": os.getenv("OKX_API_KEY", "").strip(),
        "delta_api_key": os.getenv("DELTA_API_KEY", "").strip(),
        "delta_api_secret": os.getenv("DELTA_API_SECRET", "").strip(),
        "delta_base_url": (
            os.getenv("DELTA_BASE_URL", "https://api.india.delta.exchange").strip().rstrip("/")
            or "https://api.india.delta.exchange"
        ),
        "shark_api_key": os.getenv("SHARK_API_KEY", "").strip(),
        "shark_api_secret": os.getenv("SHARK_API_SECRET", "").strip(),
        "shark_base_url": (
            os.getenv("SHARK_BASE_URL", "https://api.sharkexchange.in").strip().rstrip("/")
            or "https://api.sharkexchange.in"
        ),
        "coinglass_api_key": os.getenv("COINGLASS_API_KEY", "").strip(),
        "custom_rest_url": os.getenv("CUSTOM_EXCHANGE_REST_URL", "").strip(),
        "custom_api_key": os.getenv("CUSTOM_EXCHANGE_API_KEY", "").strip(),
        "custom_auth_header": os.getenv("CUSTOM_EXCHANGE_AUTH_HEADER", "Authorization").strip()
        or "Authorization",
    }


def _sign_hmac_sha256(secret: str, message: str) -> str:
    return hmac.new(secret.encode("utf-8"), message.encode("utf-8"), hashlib.sha256).hexdigest()


def build_auth_headers(
    provider: str,
    cfg: Optional[Dict[str, str]] = None,
    method: str = "GET",
    path: str = "",
    query: str = "",
    body: str = "",
) -> Dict[str, str]:
    """Builds optional API-key (and HMAC signature) headers for the requested exchange."""
    cfg = cfg or get_exchange_config()
    if provider == "binance" and cfg["binance_api_key"]:
        return {"X-MBX-APIKEY": cfg["binance_api_key"]}
    if provider == "bybit" and cfg["bybit_api_key"]:
        return {"X-BAPI-API-KEY": cfg["bybit_api_key"]}
    if provider == "okx" and cfg["okx_api_key"]:
        return {"OK-ACCESS-KEY": cfg["okx_api_key"]}
    if provider == "delta" and cfg["delta_api_key"]:
        headers = {"api-key": cfg["delta_api_key"], "Accept": "application/json"}
        if cfg["delta_api_secret"]:
            ts = str(int(time.time()))
            payload = f"{method.upper()}{ts}{path}{query}{body}"
            headers["timestamp"] = ts
            headers["signature"] = _sign_hmac_sha256(cfg["delta_api_secret"], payload)
        return headers
    if provider == "shark" and cfg["shark_api_key"]:
        headers = {"x-api-key": cfg["shark_api_key"], "Accept": "application/json"}
        if cfg["shark_api_secret"]:
            ts = str(int(time.time() * 1000))
            payload = f"{ts}{method.upper()}{path}{query}{body}"
            headers["x-timestamp"] = ts
            headers["x-signature"] = _sign_hmac_sha256(cfg["shark_api_secret"], payload)
        return headers
    if provider == "coinglass" and cfg["coinglass_api_key"]:
        return {"CG-API-KEY": cfg["coinglass_api_key"]}
    if provider == "custom" and cfg["custom_api_key"]:
        header = cfg["custom_auth_header"]
        value = (
            f"Bearer {cfg['custom_api_key']}"
            if header.lower() == "authorization" and not cfg["custom_api_key"].startswith("Bearer ")
            else cfg["custom_api_key"]
        )
        return {header: value}
    return {}


async def fetch_okx_contract_values(
    client: Optional[httpx.AsyncClient] = None,
    headers: Optional[Dict[str, str]] = None,
) -> Dict[str, float]:
    """Fetches and caches OKX SWAP contract values (ctVal) per instId."""
    url = f"{get_okx_base_url()}/api/v5/public/instruments?instType=SWAP"
    req_headers = headers or build_auth_headers("okx")
    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=10.0)
    try:
        res = await http.get(url, headers=req_headers)
        if res.status_code != 200:
            return OKX_CT_VAL_CACHE
        for item in res.json().get("data", []):
            inst_id = item.get("instId", "")
            ct_val_raw = item.get("ctVal")
            if inst_id and ct_val_raw:
                try:
                    ct_val = float(ct_val_raw)
                except (TypeError, ValueError):
                    continue
                if ct_val > 0:
                    OKX_CT_VAL_CACHE[inst_id] = ct_val
        return OKX_CT_VAL_CACHE
    finally:
        if owns_client:
            await http.aclose()


def parse_okx_liquidation_events(
    msg: Dict, ct_val_map: Optional[Dict[str, float]] = None
) -> List[Tuple[str, str, float]]:
    """Parses an OKX liquidation message into (symbol, side, usd_notional) tuples."""
    cache = OKX_CT_VAL_CACHE if ct_val_map is None else ct_val_map
    events: List[Tuple[str, str, float]] = []
    for block in msg.get("data", []):
        inst = block.get("instId", "")  # e.g., BTC-USDT-SWAP
        if not inst.endswith("-USDT-SWAP"):
            continue
        sym = inst.split("-")[0]
        if sym not in SYMBOLS:
            continue
        ct_val = cache.get(inst, 1.0)
        for detail in block.get("details", []):
            notional = (
                float(detail.get("bkPx", 0) or 0)
                * float(detail.get("sz", 0) or 0)
                * ct_val
            )
            side = "SHORT" if detail.get("posSide") == "short" else "LONG"
            events.append((sym, side, notional))
    return events


async def stream_binance_liquidations(store: UpstashStateStore) -> None:
    uri = "wss://fstream.binance.com/ws/!forceOrder@arr"
    while True:
        try:
            async with websockets.connect(uri, ping_interval=20) as ws:
                async for raw in ws:
                    order = json.loads(raw).get("o", {})
                    sym = _extract_usdt_base(order.get("s", ""))
                    if sym:
                        notional = float(order.get("p", 0)) * float(order.get("q", 0))
                        # Binance: BUY forceOrder = Short wiped; SELL = Long wiped
                        side = "SHORT" if order.get("S") == "BUY" else "LONG"
                        await store.record_liquidation(sym, side, notional)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            print(f"[Binance WS] Reconnecting: {exc}")
            await asyncio.sleep(3)


async def stream_bybit_liquidations(store: UpstashStateStore) -> None:
    uri = "wss://stream.bybit.com/v5/public/linear"
    while True:
        try:
            topics = [f"allLiquidation.{_binance_bybit_pair(s)}" for s in SYMBOLS]
            async with websockets.connect(uri, ping_interval=20) as ws:
                await ws.send(json.dumps({"op": "subscribe", "args": topics}))
                async for raw in ws:
                    msg = json.loads(raw)
                    data = msg.get("data", [])
                    if isinstance(data, dict):
                        data = [data]
                    for item in data:
                        sym = _extract_usdt_base(item.get("s", ""))
                        if sym in SYMBOLS:
                            notional = float(item.get("p", 0)) * float(item.get("v", 0))
                            # Bybit: Buy = Short liquidated; Sell = Long liquidated
                            side = "SHORT" if item.get("S") == "Buy" else "LONG"
                            await store.record_liquidation(sym, side, notional)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            print(f"[Bybit WS] Reconnecting: {exc}")
            await asyncio.sleep(3)


async def stream_okx_liquidations(store: UpstashStateStore) -> None:
    uri = "wss://ws.okx.com:8443/ws/v5/public"
    while True:
        try:
            if not OKX_CT_VAL_CACHE:
                try:
                    await fetch_okx_contract_values()
                except Exception as exc:
                    print(f"[OKX] Failed to load ctVal instruments: {exc}")

            async with websockets.connect(uri, ping_interval=20) as ws:
                await ws.send(
                    json.dumps(
                        {
                            "op": "subscribe",
                            "args": [{"channel": "liquidation-orders", "instType": "SWAP"}],
                        }
                    )
                )
                async for raw in ws:
                    msg = json.loads(raw)
                    for sym, side, notional in parse_okx_liquidation_events(msg):
                        await store.record_liquidation(sym, side, notional)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            print(f"[OKX WS] Reconnecting: {exc}")
            await asyncio.sleep(3)


async def _fetch_binance(
    client: httpx.AsyncClient, pair: str, headers: Dict[str, str]
) -> Optional[Dict[str, float]]:
    prem, oi = await asyncio.gather(
        client.get(f"https://fapi.binance.com/fapi/v1/premiumIndex?symbol={pair}", headers=headers),
        client.get(f"https://fapi.binance.com/fapi/v1/openInterest?symbol={pair}", headers=headers),
        return_exceptions=True,
    )
    if isinstance(prem, Exception) or isinstance(oi, Exception):
        return None
    if prem.status_code != 200 or oi.status_code != 200:
        return None
    p_data = prem.json()
    oi_data = oi.json()
    price = float(p_data["markPrice"])
    return {
        "price": price,
        "oi_usd": float(oi_data["openInterest"]) * price,
        "funding": float(p_data["lastFundingRate"]),
    }


async def _fetch_bybit(
    client: httpx.AsyncClient, pair: str, headers: Dict[str, str]
) -> Optional[Dict[str, float]]:
    res = await client.get(
        f"{get_bybit_base_url()}/v5/market/tickers?category=linear&symbol={pair}",
        headers=headers,
    )
    if res.status_code != 200:
        return None
    bb_list = res.json().get("result", {}).get("list", [])
    if not bb_list:
        return None
    bb = bb_list[0]
    price = float(bb.get("markPrice") or bb.get("lastPrice") or 0)
    if price <= 0:
        return None
    return {
        "price": price,
        "oi_usd": float(bb.get("openInterestValue", 0) or 0),
        "funding": float(bb.get("fundingRate", 0) or 0),
    }


async def _fetch_okx(
    client: httpx.AsyncClient, sym: str, headers: Dict[str, str]
) -> Optional[Dict[str, float]]:
    inst = f"{sym}-USDT-SWAP"
    okx_base = get_okx_base_url()
    mark_res, oi_res, fund_res = await asyncio.gather(
        client.get(
            f"{okx_base}/api/v5/public/mark-price?instType=SWAP&instId={inst}",
            headers=headers,
        ),
        client.get(
            f"{okx_base}/api/v5/public/open-interest?instType=SWAP&instId={inst}",
            headers=headers,
        ),
        client.get(
            f"{okx_base}/api/v5/public/funding-rate?instId={inst}",
            headers=headers,
        ),
        return_exceptions=True,
    )
    if (
        isinstance(mark_res, Exception)
        or isinstance(oi_res, Exception)
        or isinstance(fund_res, Exception)
    ):
        return None
    if mark_res.status_code != 200 or oi_res.status_code != 200:
        return None
    mark_list = mark_res.json().get("data", [])
    oi_list = oi_res.json().get("data", [])
    fund_list = fund_res.json().get("data", []) if fund_res.status_code == 200 else []
    if not mark_list or not oi_list:
        return None
    price = float(mark_list[0].get("markPx", 0) or 0)
    if price <= 0:
        return None
    oi_usd = float(oi_list[0].get("oiUsd", 0) or 0)
    funding = float(fund_list[0].get("fundingRate", 0) or 0) if fund_list else 0.0
    return {"price": price, "oi_usd": oi_usd, "funding": funding}


async def _fetch_delta(
    client: httpx.AsyncClient, sym: str, cfg: Dict[str, str]
) -> Optional[Dict[str, float]]:
    """Fetches perpetual futures ticker (mark_price, oi_value_usd, funding_rate) from Delta Exchange."""
    path = "/v2/tickers"
    query = f"?contract_types=perpetual_futures&underlying_asset_symbols={sym}"
    headers = build_auth_headers("delta", cfg, method="GET", path=path, query=query)
    res = await client.get(f"{cfg['delta_base_url']}{path}{query}", headers=headers)
    if res.status_code != 200:
        return None
    tickers = res.json().get("result", [])
    if not tickers:
        return None
    # Prefer USD/USDT perpetual match
    ticker = next(
        (t for t in tickers if t.get("symbol") in (f"{sym}USD", f"{sym}USDT")),
        tickers[0],
    )
    price = float(ticker.get("mark_price") or ticker.get("close") or 0)
    if price <= 0:
        return None
    oi_usd = float(
        ticker.get("oi_value_usd")
        or ticker.get("oi_value")
        or (float(ticker.get("oi", 0) or 0) * price)
    )
    funding = float(ticker.get("funding_rate") or 0)
    return {"price": price, "oi_usd": oi_usd, "funding": funding}


async def _fetch_shark(
    client: httpx.AsyncClient, sym: str, cfg: Dict[str, str]
) -> Optional[Dict[str, float]]:
    """Fetches market ticker from Shark Exchange using optional x-api-key + HMAC auth."""
    pair = f"{sym}USDT"
    path = "/v1/market/ticker24Hr"
    query = f"?symbol={pair}"
    headers = build_auth_headers("shark", cfg, method="GET", path=path, query=query)
    res = await client.get(f"{cfg['shark_base_url']}{path}{query}", headers=headers)
    if res.status_code != 200:
        return None
    payload = res.json()
    row = payload.get("data", payload)
    if isinstance(row, list):
        row = next((item for item in row if item.get("symbol") == pair), row[0] if row else {})
    if not isinstance(row, dict):
        return None
    price = float(row.get("markPrice") or row.get("lastPrice") or row.get("price") or 0)
    if price <= 0:
        return None
    oi_usd = float(row.get("openInterestValue") or row.get("oi_usd") or row.get("openInterest") or 0)
    funding = float(row.get("fundingRate") or row.get("lastFundingRate") or 0)
    return {"price": price, "oi_usd": oi_usd, "funding": funding}


async def _fetch_coinglass(
    client: httpx.AsyncClient, sym: str, headers: Dict[str, str]
) -> Optional[Dict[str, float]]:
    if not headers.get("CG-API-KEY"):
        return None
    res = await client.get(
        f"https://open-api.coinglass.com/public/v2/open_interest?symbol={sym}",
        headers=headers,
    )
    if res.status_code != 200:
        return None
    rows = res.json().get("data", [])
    if not rows:
        return None
    row = rows[0]
    price = float(row.get("price", 0) or 0)
    oi_usd = float(row.get("openInterest", 0) or 0)
    funding = float(row.get("avgFundingRate", 0) or 0)
    if price <= 0:
        return None
    return {"price": price, "oi_usd": oi_usd, "funding": funding}


async def _fetch_custom(
    client: httpx.AsyncClient, sym: str, cfg: Dict[str, str]
) -> Optional[Dict[str, float]]:
    base_url = cfg["custom_rest_url"].rstrip("/")
    if not base_url:
        return None
    url = (
        base_url.format(symbol=sym, pair=f"{sym}USDT")
        if "{symbol}" in base_url or "{pair}" in base_url
        else f"{base_url}?symbol={sym}USDT"
    )
    res = await client.get(url, headers=build_auth_headers("custom", cfg))
    if res.status_code != 200:
        return None
    data = res.json()
    price = float(data.get("price") or data.get("markPrice") or 0)
    if price <= 0:
        return None
    return {
        "price": price,
        "oi_usd": float(data.get("open_interest") or data.get("oi_usd") or 0),
        "funding": float(data.get("funding_rate") or data.get("funding") or 0),
    }


async def fetch_aggregated_metrics(client: httpx.AsyncClient, sym: str) -> Dict:
    """Fetches & aggregates OI, Mark Price, and Funding using selected provider & optional API keys."""
    cfg = get_exchange_config()
    provider = cfg["provider"]
    pair = f"{sym}USDT"
    bn_bb_pair = _binance_bybit_pair(sym)

    single_fetchers = {
        "delta": lambda: _fetch_delta(client, sym, cfg),
        "shark": lambda: _fetch_shark(client, sym, cfg),
        "coinglass": lambda: _fetch_coinglass(client, sym, build_auth_headers("coinglass", cfg)),
        "custom": lambda: _fetch_custom(client, sym, cfg),
    }
    if provider in single_fetchers:
        result = await single_fetchers[provider]()
        if not result:
            raise RuntimeError(f"{provider.capitalize()} REST error for {sym}")
        return {
            "symbol": pair,
            "base": sym,
            "provider": provider,
            "price": result["price"],
            "total_oi_usd": result["oi_usd"],
            "binance_oi_usd": 0.0,
            "bybit_oi_usd": 0.0,
            "okx_oi_usd": 0.0,
            "weighted_funding": result["funding"],
        }

    fetch_jobs = {}
    if provider in ("multi", "binance"):
        fetch_jobs["binance"] = _fetch_binance(client, bn_bb_pair, build_auth_headers("binance", cfg))
    if provider in ("multi", "bybit"):
        fetch_jobs["bybit"] = _fetch_bybit(client, bn_bb_pair, build_auth_headers("bybit", cfg))
    if provider in ("multi", "okx"):
        fetch_jobs["okx"] = _fetch_okx(client, sym, build_auth_headers("okx", cfg))

    fetched: Dict[str, Optional[Dict[str, float]]] = {"binance": None, "bybit": None, "okx": None}
    if fetch_jobs:
        results = await asyncio.gather(*fetch_jobs.values(), return_exceptions=True)
        for name, res in zip(fetch_jobs.keys(), results):
            if isinstance(res, Exception):
                err_msg = str(res) or type(res).__name__
                print(f"[{name.capitalize()} REST Error] {bn_bb_pair}: {err_msg}")
                fetched[name] = None
            else:
                fetched[name] = res

    bn, bb, okx = fetched["binance"], fetched["bybit"], fetched["okx"]

    sources = [s for s in (bn, bb, okx) if s is not None]
    if not sources:
        raise RuntimeError(f"All configured exchange REST endpoints failed for {pair}")

    price = (bn or bb or okx)["price"]
    bn_oi = bn["oi_usd"] if bn else 0.0
    bb_oi = bb["oi_usd"] if bb else 0.0
    okx_oi = okx["oi_usd"] if okx else 0.0
    total_oi = bn_oi + bb_oi + okx_oi

    if total_oi > 0:
        weighted_funding = (
            ((bn["funding"] * bn_oi) if bn else 0.0)
            + ((bb["funding"] * bb_oi) if bb else 0.0)
            + ((okx["funding"] * okx_oi) if okx else 0.0)
        ) / total_oi
    else:
        weighted_funding = sources[0]["funding"]

    return {
        "symbol": pair,
        "base": sym,
        "provider": provider,
        "price": price,
        "total_oi_usd": total_oi,
        "binance_oi_usd": bn_oi,
        "bybit_oi_usd": bb_oi,
        "okx_oi_usd": okx_oi,
        "weighted_funding": weighted_funding,
    }


async def fetch_binance_market_context(
    client: httpx.AsyncClient, pair: str, headers: Dict[str, str], interval: str = "15m"
) -> Optional[Dict]:
    """Fetches Binance 24h USD volume, OHLCV candles, and global Long/Short ratio."""
    ticker_res, kline_res, lsr_res = await asyncio.gather(
        client.get(f"https://fapi.binance.com/fapi/v1/ticker/24hr?symbol={pair}", headers=headers),
        client.get(
            f"https://fapi.binance.com/fapi/v1/klines?symbol={pair}&interval={interval}&limit=80",
            headers=headers,
        ),
        client.get(
            "https://fapi.binance.com/futures/data/globalLongShortAccountRatio"
            f"?symbol={pair}&period=15m&limit=1",
            headers=headers,
        ),
        return_exceptions=True,
    )

    volume_24h = 0.0
    change_24h = 0.0
    high_24h = 0.0
    low_24h = 0.0
    if not isinstance(ticker_res, Exception) and ticker_res.status_code == 200:
        t_json = ticker_res.json()
        volume_24h = float(t_json.get("quoteVolume") or 0.0)
        change_24h = float(t_json.get("priceChangePercent") or 0.0)
        high_24h = float(t_json.get("highPrice") or 0.0)
        low_24h = float(t_json.get("lowPrice") or 0.0)

    candles: List[Candle] = []
    if not isinstance(kline_res, Exception) and kline_res.status_code == 200:
        raw_klines = kline_res.json()
        if isinstance(raw_klines, list):
            for row in raw_klines:
                if isinstance(row, list) and len(row) >= 6:
                    candles.append(
                        Candle(
                            ts=int(row[0]) // 1000,
                            open=float(row[1]),
                            high=float(row[2]),
                            low=float(row[3]),
                            close=float(row[4]),
                            volume=float(row[5]),
                        )
                    )

    long_short_ratio: Optional[float] = None
    if not isinstance(lsr_res, Exception) and lsr_res.status_code == 200:
        rows = lsr_res.json()
        if isinstance(rows, list) and rows:
            val = float(rows[0].get("longShortRatio") or 0.0)
            if val > 0:
                long_short_ratio = val

    if volume_24h <= 0 and not candles and long_short_ratio is None:
        return None
    return {
        "volume_24h": volume_24h,
        "change_24h": change_24h,
        "high_24h": high_24h,
        "low_24h": low_24h,
        "candles": candles,
        "long_short_ratio": long_short_ratio,
    }


async def fetch_bybit_market_context(
    client: httpx.AsyncClient, pair: str, headers: Dict[str, str], interval: str = "15m"
) -> Optional[Dict]:
    """Fetches Bybit 24h turnover, OHLCV candles, and account Long/Short ratio."""
    bybit_interval = {"1m": "1", "5m": "5", "15m": "15", "1h": "60", "4h": "240"}.get(interval, "15")
    bybit_base = get_bybit_base_url()
    ticker_res, kline_res, lsr_res = await asyncio.gather(
        client.get(
            f"{bybit_base}/v5/market/tickers?category=linear&symbol={pair}",
            headers=headers,
        ),
        client.get(
            f"{bybit_base}/v5/market/kline?category=linear&symbol={pair}&interval={bybit_interval}&limit=80",
            headers=headers,
        ),
        client.get(
            f"{bybit_base}/v5/market/account-ratio"
            f"?category=linear&symbol={pair}&period=15min&limit=1",
            headers=headers,
        ),
        return_exceptions=True,
    )

    volume_24h = 0.0
    change_24h = 0.0
    high_24h = 0.0
    low_24h = 0.0
    if not isinstance(ticker_res, Exception) and ticker_res.status_code == 200:
        rows = ticker_res.json().get("result", {}).get("list", [])
        if rows:
            volume_24h = float(rows[0].get("turnover24h") or 0.0)
            change_24h = float(rows[0].get("price24hPcnt") or 0.0) * 100.0
            high_24h = float(rows[0].get("highPrice24h") or 0.0)
            low_24h = float(rows[0].get("lowPrice24h") or 0.0)

    candles: List[Candle] = []
    if not isinstance(kline_res, Exception) and kline_res.status_code == 200:
        raw_list = kline_res.json().get("result", {}).get("list", [])
        if isinstance(raw_list, list):
            # Bybit returns newest candle first; reverse to chronological order
            for row in reversed(raw_list):
                if isinstance(row, list) and len(row) >= 6:
                    candles.append(
                        Candle(
                            ts=int(row[0]) // 1000,
                            open=float(row[1]),
                            high=float(row[2]),
                            low=float(row[3]),
                            close=float(row[4]),
                            volume=float(row[5]),
                        )
                    )

    long_short_ratio: Optional[float] = None
    if not isinstance(lsr_res, Exception) and lsr_res.status_code == 200:
        rows = lsr_res.json().get("result", {}).get("list", [])
        if rows:
            buy_ratio = float(rows[0].get("buyRatio") or 0.0)
            sell_ratio = float(rows[0].get("sellRatio") or 0.0)
            if sell_ratio > 0:
                long_short_ratio = buy_ratio / sell_ratio

    if volume_24h <= 0 and not candles and long_short_ratio is None:
        return None
    return {
        "volume_24h": volume_24h,
        "change_24h": change_24h,
        "high_24h": high_24h,
        "low_24h": low_24h,
        "candles": candles,
        "long_short_ratio": long_short_ratio,
    }


async def fetch_okx_market_context(
    client: httpx.AsyncClient, sym: str, headers: Dict[str, str], interval: str = "15m"
) -> Optional[Dict]:
    """Fetches OKX 24h USD volume, OHLCV candles, and Long/Short ratio."""
    inst = f"{sym}-USDT-SWAP"
    okx_bar = {"1m": "1m", "5m": "5m", "15m": "15m", "1h": "1H", "4h": "4H"}.get(interval, "15m")
    okx_base = get_okx_base_url()
    ticker_res, kline_res, lsr_res = await asyncio.gather(
        client.get(f"{okx_base}/api/v5/market/ticker?instId={inst}", headers=headers),
        client.get(
            f"{okx_base}/api/v5/market/candles?instId={inst}&bar={okx_bar}&limit=80",
            headers=headers,
        ),
        client.get(
            f"{okx_base}/api/v5/rubik/stat/contracts/long-short-account-ratio"
            f"?ccy={sym}&period=15m",
            headers=headers,
        ),
        return_exceptions=True,
    )

    volume_24h = 0.0
    change_24h = 0.0
    high_24h = 0.0
    low_24h = 0.0
    if not isinstance(ticker_res, Exception) and ticker_res.status_code == 200:
        rows = ticker_res.json().get("data", [])
        if rows:
            last_px = float(rows[0].get("last") or 0.0)
            open_24h = float(rows[0].get("open24h") or 0.0)
            vol_ccy = float(rows[0].get("volCcy24h") or 0.0)
            volume_24h = vol_ccy * last_px if last_px > 0 and vol_ccy > 0 else float(
                rows[0].get("vol24h") or 0.0
            )
            if open_24h > 0 and last_px > 0:
                change_24h = ((last_px - open_24h) / open_24h) * 100.0
            high_24h = float(rows[0].get("high24h") or 0.0)
            low_24h = float(rows[0].get("low24h") or 0.0)

    candles: List[Candle] = []
    if not isinstance(kline_res, Exception) and kline_res.status_code == 200:
        raw_list = kline_res.json().get("data", [])
        if isinstance(raw_list, list):
            for row in reversed(raw_list):
                if isinstance(row, list) and len(row) >= 6:
                    candles.append(
                        Candle(
                            ts=int(row[0]) // 1000,
                            open=float(row[1]),
                            high=float(row[2]),
                            low=float(row[3]),
                            close=float(row[4]),
                            volume=float(row[5]),
                        )
                    )

    long_short_ratio: Optional[float] = None
    if not isinstance(lsr_res, Exception) and lsr_res.status_code == 200:
        rows = lsr_res.json().get("data", [])
        if rows and isinstance(rows[0], list) and len(rows[0]) >= 2:
            val = float(rows[0][1] or 0.0)
            if val > 0:
                long_short_ratio = val

    if volume_24h <= 0 and not candles and long_short_ratio is None:
        return None
    return {
        "volume_24h": volume_24h,
        "change_24h": change_24h,
        "high_24h": high_24h,
        "low_24h": low_24h,
        "candles": candles,
        "long_short_ratio": long_short_ratio,
    }


async def _fetch_delta_context(
    client: httpx.AsyncClient, sym: str, cfg: Dict[str, str], interval: str = "15m"
) -> Optional[Dict]:
    """Fetches 24h USD volume and OHLCV candles from Delta Exchange."""
    ticker_path = "/v2/tickers"
    ticker_query = f"?contract_types=perpetual_futures&underlying_asset_symbols={sym}"
    ticker_headers = build_auth_headers("delta", cfg, method="GET", path=ticker_path, query=ticker_query)

    step_sec = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, "4h": 14400}.get(interval, 900)
    now_sec = int(time.time())
    start_sec = now_sec - (80 * step_sec)
    delta_sym = f"{sym}USD"
    candle_path = "/v2/history/candles"
    candle_query = f"?symbol={delta_sym}&resolution={interval}&start={start_sec}&end={now_sec}"
    candle_headers = build_auth_headers("delta", cfg, method="GET", path=candle_path, query=candle_query)

    ticker_res, candle_res = await asyncio.gather(
        client.get(f"{cfg['delta_base_url']}{ticker_path}{ticker_query}", headers=ticker_headers),
        client.get(f"{cfg['delta_base_url']}{candle_path}{candle_query}", headers=candle_headers),
        return_exceptions=True,
    )

    volume_24h = 0.0
    if not isinstance(ticker_res, Exception) and ticker_res.status_code == 200:
        tickers = ticker_res.json().get("result", [])
        if tickers:
            t = next(
                (item for item in tickers if item.get("symbol") in (f"{sym}USD", f"{sym}USDT")),
                tickers[0],
            )
            volume_24h = float(t.get("turnover_usd") or t.get("volume") or 0.0)

    candles: List[Candle] = []
    if not isinstance(candle_res, Exception) and candle_res.status_code == 200:
        rows = candle_res.json().get("result", [])
        if isinstance(rows, list):
            for row in sorted(rows, key=lambda r: int(r.get("time", 0))):
                candles.append(
                    Candle(
                        ts=int(row.get("time", 0)),
                        open=float(row.get("open", 0) or 0),
                        high=float(row.get("high", 0) or 0),
                        low=float(row.get("low", 0) or 0),
                        close=float(row.get("close", 0) or 0),
                        volume=float(row.get("volume", 0) or 0),
                    )
                )

    if volume_24h <= 0 and not candles:
        return None
    return {"volume_24h": volume_24h, "candles": candles, "long_short_ratio": None}


async def _fetch_shark_context(
    client: httpx.AsyncClient, sym: str, cfg: Dict[str, str]
) -> Optional[Dict]:
    """Extracts 24h volume from Shark Exchange ticker when configured."""
    pair = f"{sym}USDT"
    path = "/v1/market/ticker24Hr"
    query = f"?symbol={pair}"
    headers = build_auth_headers("shark", cfg, method="GET", path=path, query=query)
    res = await client.get(f"{cfg['shark_base_url']}{path}{query}", headers=headers)
    if res.status_code != 200:
        return None
    payload = res.json()
    row = payload.get("data", payload)
    if isinstance(row, list):
        row = next((item for item in row if item.get("symbol") == pair), row[0] if row else {})
    if not isinstance(row, dict):
        return None
    vol = float(row.get("quoteVolume") or row.get("turnover24h") or row.get("volume") or 0.0)
    return {"volume_24h": vol, "candles": [], "long_short_ratio": None} if vol > 0 else None


async def _fetch_custom_context(
    client: httpx.AsyncClient, sym: str, cfg: Dict[str, str]
) -> Optional[Dict]:
    """Extracts optional volume/candles/LSR from a custom exchange REST endpoint."""
    base_url = cfg["custom_rest_url"].rstrip("/")
    if not base_url:
        return None
    url = (
        base_url.format(symbol=sym, pair=f"{sym}USDT")
        if "{symbol}" in base_url or "{pair}" in base_url
        else f"{base_url}?symbol={sym}USDT"
    )
    res = await client.get(url, headers=build_auth_headers("custom", cfg))
    if res.status_code != 200:
        return None
    data = res.json()
    vol = float(data.get("volume_24h") or data.get("quoteVolume") or data.get("volume") or 0.0)
    lsr_raw = data.get("long_short_ratio")
    lsr = float(lsr_raw) if lsr_raw is not None else None
    candles: List[Candle] = []
    for row in data.get("candles", []) or []:
        if isinstance(row, dict):
            candles.append(
                Candle(
                    ts=int(row.get("ts") or row.get("time") or 0),
                    open=float(row.get("open", 0) or 0),
                    high=float(row.get("high", 0) or 0),
                    low=float(row.get("low", 0) or 0),
                    close=float(row.get("close", 0) or 0),
                    volume=float(row.get("volume", 0) or 0),
                )
            )
    if vol <= 0 and not candles and lsr is None:
        return None
    return {"volume_24h": vol, "candles": candles, "long_short_ratio": lsr}


async def fetch_market_context(
    client: httpx.AsyncClient, sym: str, interval: str = "15m"
) -> Dict:
    """Concurrently fetches 24h volume, OHLCV candles, and L/S ratio across active & fallback feeds."""
    cfg = get_exchange_config()
    provider = cfg["provider"]
    bn_bb_pair = _binance_bybit_pair(sym)

    jobs = {}
    if provider == "delta":
        jobs["primary"] = _fetch_delta_context(client, sym, cfg, interval=interval)
    elif provider == "shark":
        jobs["primary"] = _fetch_shark_context(client, sym, cfg)
    elif provider == "custom":
        jobs["primary"] = _fetch_custom_context(client, sym, cfg)

    # Always include selected public exchanges (and fallback feeds for API-key providers lacking candles/LSR)
    if provider in ("multi", "binance", "delta", "shark", "coinglass", "custom"):
        jobs["binance"] = fetch_binance_market_context(
            client, bn_bb_pair, build_auth_headers("binance", cfg), interval=interval
        )
    if provider in ("multi", "bybit", "delta", "shark", "coinglass", "custom"):
        jobs["bybit"] = fetch_bybit_market_context(
            client, bn_bb_pair, build_auth_headers("bybit", cfg), interval=interval
        )
    if provider in ("multi", "okx", "delta", "shark", "coinglass", "custom"):
        jobs["okx"] = fetch_okx_market_context(
            client, sym, build_auth_headers("okx", cfg), interval=interval
        )

    results = await asyncio.gather(*jobs.values(), return_exceptions=True)
    contexts: Dict[str, Optional[Dict]] = {}
    for name, res in zip(jobs.keys(), results):
        contexts[name] = None if isinstance(res, Exception) else res

    primary = contexts.get("primary")
    is_single_api_provider = provider in ("delta", "shark", "coinglass", "custom")

    total_volume_24h = float(primary.get("volume_24h") or 0.0) if primary else 0.0
    change_24h = float(primary.get("change_24h") or 0.0) if primary else 0.0
    high_24h = float(primary.get("high_24h") or 0.0) if primary else 0.0
    low_24h = float(primary.get("low_24h") or 0.0) if primary else 0.0
    candles: List[Candle] = list(primary.get("candles") or []) if primary else []
    lsr_values: List[float] = (
        [float(primary["long_short_ratio"])]
        if primary and primary.get("long_short_ratio") is not None
        else []
    )

    for name in ("binance", "bybit", "okx"):
        ctx = contexts.get(name)
        if not ctx:
            continue
        if not is_single_api_provider or total_volume_24h <= 0:
            total_volume_24h += float(ctx.get("volume_24h") or 0.0)
        if change_24h == 0.0 and ctx.get("change_24h"):
            change_24h = float(ctx["change_24h"])
        if high_24h == 0.0 and ctx.get("high_24h"):
            high_24h = float(ctx["high_24h"])
        if low_24h == 0.0 and ctx.get("low_24h"):
            low_24h = float(ctx["low_24h"])
        if not candles and ctx.get("candles"):
            candles = ctx["candles"]
        if ctx.get("long_short_ratio") is not None:
            lsr_values.append(float(ctx["long_short_ratio"]))

    avg_lsr = round(sum(lsr_values) / len(lsr_values), 4) if lsr_values else 1.0
    return {
        "volume_24h": round(total_volume_24h, 2),
        "price_change_24h_pct": round(change_24h, 2),
        "high_24h": high_24h,
        "low_24h": low_24h,
        "candles": candles,
        "long_short_ratio": avg_lsr,
    }


async def fetch_historical_derivatives_series(
    client: httpx.AsyncClient, sym: str, limit: int = 30
) -> Dict[str, List[Dict]]:
    """Fetches historical 15m Open Interest, Funding, L/S Ratio, and Taker Buy/Sell series."""
    cfg = get_exchange_config()
    pair = _binance_bybit_pair(sym)
    headers = build_auth_headers("binance", cfg)

    oi_res, fund_res, lsr_res, taker_res = await asyncio.gather(
        client.get(
            f"https://fapi.binance.com/futures/data/openInterestHist?symbol={pair}&period=15m&limit={limit}",
            headers=headers,
        ),
        client.get(
            f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={pair}&limit={limit}",
            headers=headers,
        ),
        client.get(
            f"https://fapi.binance.com/futures/data/globalLongShortAccountRatio?symbol={pair}&period=15m&limit={limit}",
            headers=headers,
        ),
        client.get(
            f"https://fapi.binance.com/futures/data/takerlongshortRatio?symbol={pair}&period=15m&limit={limit}",
            headers=headers,
        ),
        return_exceptions=True,
    )

    oi_series: List[Dict] = []
    if not isinstance(oi_res, Exception) and oi_res.status_code == 200:
        rows = oi_res.json()
        if isinstance(rows, list):
            for row in rows:
                ts = int(row.get("timestamp", 0)) // 1000
                oi_val = float(row.get("sumOpenInterestValue") or 0.0)
                if ts > 0 and oi_val > 0:
                    oi_series.append({"ts": ts, "oi": oi_val})

    funding_series: List[Dict] = []
    if not isinstance(fund_res, Exception) and fund_res.status_code == 200:
        rows = fund_res.json()
        if isinstance(rows, list):
            for row in rows:
                ts = int(row.get("fundingTime", 0)) // 1000
                rate = float(row.get("fundingRate") or 0.0)
                if ts > 0:
                    funding_series.append({"ts": ts, "funding_apr": round(rate * 1095.0 * 100.0, 2)})

    lsr_series: List[Dict] = []
    if not isinstance(lsr_res, Exception) and lsr_res.status_code == 200:
        rows = lsr_res.json()
        if isinstance(rows, list):
            for row in rows:
                ts = int(row.get("timestamp", 0)) // 1000
                val = float(row.get("longShortRatio") or 0.0)
                if ts > 0 and val > 0:
                    lsr_series.append({"ts": ts, "lsr": round(val, 4)})

    taker_series: List[Dict] = []
    if not isinstance(taker_res, Exception) and taker_res.status_code == 200:
        rows = taker_res.json()
        if isinstance(rows, list):
            for row in rows:
                ts = int(row.get("timestamp", 0)) // 1000
                val = float(row.get("buySellRatio") or 0.0)
                if ts > 0 and val > 0:
                    taker_series.append({"ts": ts, "ratio": round(val, 4)})

    return {
        "oi_series": oi_series,
        "funding_series": funding_series,
        "lsr_series": lsr_series,
        "taker_series": taker_series,
    }


async def discover_binance_usdt_perpetuals(
    client: httpx.AsyncClient,
    headers: Optional[Dict[str, str]] = None,
    rate_limiter: Optional[BinanceRateLimiter] = None,
    force: bool = False,
) -> List[str]:
    """Discovers all TRADING USDT perpetual contracts from /fapi/v1/exchangeInfo (cached 1h)."""
    now = time.time()
    cached_syms = BINANCE_UNIVERSE_CACHE.get("symbols") or []
    fetched_at = float(BINANCE_UNIVERSE_CACHE.get("fetched_at") or 0.0)
    if not force and cached_syms and (now - fetched_at) < BINANCE_UNIVERSE_TTL_SEC:
        return list(cached_syms)

    limiter = rate_limiter or binance_rate_limiter
    await limiter.acquire()
    base_url = get_binance_base_url()
    res = await client.get(f"{base_url}/fapi/v1/exchangeInfo", headers=headers or {})
    limiter.update_from_headers(res.headers)
    if res.status_code != 200:
        if cached_syms:
            return list(cached_syms)
        if res.status_code in (403, 451):
            raise RuntimeError(
                f"Binance returned HTTP {res.status_code} (geo-restricted). "
                "Switch EXCHANGE_PROVIDER=bybit or okx, or override BINANCE_BASE_URL."
            )
        raise RuntimeError(f"Binance exchangeInfo error: HTTP {res.status_code}")

    discovered: List[str] = []
    for item in res.json().get("symbols", []):
        if (
            item.get("status") == "TRADING"
            and item.get("contractType") == "PERPETUAL"
            and item.get("quoteAsset") == "USDT"
            and item.get("symbol")
        ):
            discovered.append(str(item["symbol"]))

    BINANCE_UNIVERSE_CACHE["symbols"] = discovered
    BINANCE_UNIVERSE_CACHE["fetched_at"] = now
    return discovered


async def scan_all_binance_symbols(
    client: httpx.AsyncClient,
    previous_scores: Optional[Dict[str, float]] = None,
    rate_limiter: Optional[BinanceRateLimiter] = None,
    force_refresh_universe: bool = False,
    max_concurrency: int = 20,
) -> List[Dict]:
    """Scans all Binance USDT perpetuals via bulk endpoints + Semaphore(20) OI + selective L/S."""
    cfg = get_exchange_config()
    headers = build_auth_headers("binance", cfg)
    limiter = rate_limiter or binance_rate_limiter
    base_url = get_binance_base_url()
    prev_scores = previous_scores or {}

    universe = await discover_binance_usdt_perpetuals(
        client, headers=headers, rate_limiter=limiter, force=force_refresh_universe
    )
    if not universe:
        return []

    await limiter.acquire()
    prem_res, ticker_res = await asyncio.gather(
        client.get(f"{base_url}/fapi/v1/premiumIndex", headers=headers),
        client.get(f"{base_url}/fapi/v1/ticker/24hr", headers=headers),
        return_exceptions=True,
    )
    if not isinstance(prem_res, Exception):
        limiter.update_from_headers(prem_res.headers)
    if not isinstance(ticker_res, Exception):
        limiter.update_from_headers(ticker_res.headers)

    prem_map: Dict[str, Dict] = {}
    if not isinstance(prem_res, Exception) and prem_res.status_code == 200:
        rows = prem_res.json()
        if isinstance(rows, list):
            prem_map = {str(r.get("symbol")): r for r in rows if r.get("symbol")}

    ticker_map: Dict[str, Dict] = {}
    if not isinstance(ticker_res, Exception) and ticker_res.status_code == 200:
        rows = ticker_res.json()
        if isinstance(rows, list):
            ticker_map = {str(r.get("symbol")): r for r in rows if r.get("symbol")}

    sem = asyncio.Semaphore(max_concurrency)

    async def _fetch_oi_one(raw_sym: str) -> Tuple[str, float]:
        async with sem:
            await limiter.acquire()
            try:
                res = await client.get(
                    f"{base_url}/fapi/v1/openInterest?symbol={raw_sym}",
                    headers=headers,
                )
                limiter.update_from_headers(res.headers)
                if res.status_code == 200:
                    return raw_sym, float(res.json().get("openInterest") or 0.0)
            except Exception:
                pass
            return raw_sym, 0.0

    oi_results = await asyncio.gather(*[_fetch_oi_one(s) for s in universe])
    oi_contracts = dict(oi_results)

    rows_out: List[Dict] = []
    for raw_sym in universe:
        prem = prem_map.get(raw_sym)
        if not prem:
            continue
        price = float(prem.get("markPrice") or 0.0)
        if price <= 0:
            continue
        funding = float(prem.get("lastFundingRate") or 0.0)
        tick = ticker_map.get(raw_sym, {})
        vol_24h = float(tick.get("quoteVolume") or 0.0)
        chg_24h = float(tick.get("priceChangePercent") or 0.0)
        high_24h = float(tick.get("highPrice") or 0.0)
        low_24h = float(tick.get("lowPrice") or 0.0)
        oi_usd = oi_contracts.get(raw_sym, 0.0) * price
        base = _extract_usdt_base(raw_sym) or raw_sym.removesuffix("USDT")
        rows_out.append(
            {
                "raw_symbol": raw_sym,
                "base": base,
                "symbol": f"{base}USDT",
                "price": price,
                "total_oi_usd": oi_usd,
                "binance_oi_usd": oi_usd,
                "weighted_funding": funding,
                "volume_24h": vol_24h,
                "price_change_24h_pct": round(chg_24h, 2),
                "high_24h": high_24h,
                "low_24h": low_24h,
                "long_short_ratio": 1.0,
            }
        )

    # Fetch L/S ratio ONLY for top 100 by volume + any symbol with score >= 60
    by_vol = sorted(rows_out, key=lambda r: r["volume_24h"], reverse=True)
    top_100_raw = {r["raw_symbol"] for r in by_vol[:100]}
    high_score_raw = {
        r["raw_symbol"]
        for r in rows_out
        if prev_scores.get(r["base"], 0.0) >= 60.0
    }
    lsr_targets = top_100_raw | high_score_raw

    async def _fetch_lsr_one(raw_sym: str) -> Tuple[str, Optional[float]]:
        async with sem:
            await limiter.acquire()
            try:
                res = await client.get(
                    f"{base_url}/futures/data/globalLongShortAccountRatio"
                    f"?symbol={raw_sym}&period=15m&limit=1",
                    headers=headers,
                )
                limiter.update_from_headers(res.headers)
                if res.status_code == 200:
                    data = res.json()
                    if isinstance(data, list) and data:
                        val = float(data[0].get("longShortRatio") or 0.0)
                        if val > 0:
                            return raw_sym, val
            except Exception:
                pass
            return raw_sym, None

    if lsr_targets:
        lsr_results = await asyncio.gather(*[_fetch_lsr_one(s) for s in sorted(lsr_targets)])
        lsr_map = {sym: val for sym, val in lsr_results if val is not None}
        for row in rows_out:
            if row["raw_symbol"] in lsr_map:
                row["long_short_ratio"] = round(lsr_map[row["raw_symbol"]], 4)

    return rows_out


async def scan_all_bybit_symbols(client: httpx.AsyncClient) -> List[Dict]:
    """Scans all Bybit linear USDT perpetuals via bulk /v5/market/tickers endpoint."""
    bybit_base = get_bybit_base_url()
    headers = build_auth_headers("bybit")
    res = await client.get(f"{bybit_base}/v5/market/tickers?category=linear", headers=headers)
    if res.status_code != 200:
        return []
    rows_out: List[Dict] = []
    for r in res.json().get("result", {}).get("list", []):
        raw_sym = str(r.get("symbol") or "")
        if not raw_sym.endswith("USDT"):
            continue
        price = float(r.get("markPrice") or r.get("lastPrice") or 0.0)
        if price <= 0:
            continue
        oi_usd = float(r.get("openInterestValue") or 0.0)
        base = _extract_usdt_base(raw_sym) or raw_sym.removesuffix("USDT")
        rows_out.append(
            {
                "raw_symbol": raw_sym,
                "base": base,
                "symbol": f"{base}USDT",
                "price": price,
                "total_oi_usd": oi_usd,
                "binance_oi_usd": 0.0,
                "bybit_oi_usd": oi_usd,
                "weighted_funding": float(r.get("fundingRate") or 0.0),
                "volume_24h": float(r.get("turnover24h") or 0.0),
                "price_change_24h_pct": round(float(r.get("price24hPcnt") or 0.0) * 100.0, 2),
                "high_24h": float(r.get("highPrice24h") or 0.0),
                "low_24h": float(r.get("lowPrice24h") or 0.0),
                "long_short_ratio": 1.0,
                "source_exchange": "bybit",
            }
        )
    return rows_out
