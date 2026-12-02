"""Unit tests for exchange provider selection, REST fetchers, resilience, and OKX ctVal scaling."""

import httpx
import pytest

from backend.exchanges import (
    BINANCE_UNIVERSE_CACHE,
    OKX_CT_VAL_CACHE,
    BinanceRateLimiter,
    _fetch_binance,
    _fetch_bybit,
    _fetch_okx,
    build_auth_headers,
    discover_binance_usdt_perpetuals,
    fetch_aggregated_metrics,
    fetch_historical_derivatives_series,
    fetch_market_context,
    fetch_okx_contract_values,
    get_exchange_config,
    parse_okx_liquidation_events,
    scan_all_binance_symbols,
)


def test_build_auth_headers_for_exchange_keys(monkeypatch):
    monkeypatch.setenv("EXCHANGE_PROVIDER", "coinglass")
    monkeypatch.setenv("BINANCE_API_KEY", "bn-key")
    monkeypatch.setenv("BYBIT_API_KEY", "bb-key")
    monkeypatch.setenv("OKX_API_KEY", "okx-key")
    monkeypatch.setenv("DELTA_API_KEY", "delta-key")
    monkeypatch.setenv("DELTA_API_SECRET", "delta-secret")
    monkeypatch.setenv("SHARK_API_KEY", "shark-key")
    monkeypatch.setenv("SHARK_API_SECRET", "shark-secret")
    monkeypatch.setenv("COINGLASS_API_KEY", "cg-key")
    monkeypatch.setenv("CUSTOM_EXCHANGE_API_KEY", "custom-token")
    monkeypatch.setenv("CUSTOM_EXCHANGE_AUTH_HEADER", "Authorization")

    cfg = get_exchange_config()
    assert cfg["provider"] == "coinglass"
    assert build_auth_headers("binance", cfg) == {"X-MBX-APIKEY": "bn-key"}
    assert build_auth_headers("bybit", cfg) == {"X-BAPI-API-KEY": "bb-key"}
    assert build_auth_headers("okx", cfg) == {"OK-ACCESS-KEY": "okx-key"}
    assert build_auth_headers("coinglass", cfg) == {"CG-API-KEY": "cg-key"}
    assert build_auth_headers("custom", cfg) == {"Authorization": "Bearer custom-token"}

    delta_headers = build_auth_headers("delta", cfg, method="GET", path="/v2/tickers")
    assert delta_headers["api-key"] == "delta-key"
    assert "timestamp" in delta_headers and len(delta_headers["signature"]) == 64

    shark_headers = build_auth_headers("shark", cfg, method="GET", path="/v1/market/ticker24Hr")
    assert shark_headers["x-api-key"] == "shark-key"
    assert "x-timestamp" in shark_headers and len(shark_headers["x-signature"]) == 64


@pytest.mark.asyncio
async def test_individual_exchange_fetchers():
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "fapi.binance.com/fapi/v1/premiumIndex" in url:
            return httpx.Response(200, json={"markPrice": "95000", "lastFundingRate": "-0.0002"})
        if "fapi.binance.com/fapi/v1/openInterest" in url:
            return httpx.Response(200, json={"openInterest": "10000"})
        if "api.bybit.com/v5/market/tickers" in url:
            return httpx.Response(
                200,
                json={
                    "result": {
                        "list": [
                            {
                                "markPrice": "95100",
                                "openInterestValue": "500000000",
                                "fundingRate": "-0.0001",
                            }
                        ]
                    }
                },
            )
        if "www.okx.com/api/v5/public/mark-price" in url:
            return httpx.Response(200, json={"data": [{"markPx": "95050"}]})
        if "www.okx.com/api/v5/public/open-interest" in url:
            return httpx.Response(200, json={"data": [{"oiUsd": "300000000"}]})
        if "www.okx.com/api/v5/public/funding-rate" in url:
            return httpx.Response(200, json={"data": [{"fundingRate": "-0.0003"}]})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        bn = await _fetch_binance(client, "BTCUSDT", {})
        bb = await _fetch_bybit(client, "BTCUSDT", {})
        okx = await _fetch_okx(client, "BTC", {})

    assert bn == {"price": 95000.0, "oi_usd": 950_000_000.0, "funding": -0.0002}
    assert bb == {"price": 95100.0, "oi_usd": 500_000_000.0, "funding": -0.0001}
    assert okx == {"price": 95050.0, "oi_usd": 300_000_000.0, "funding": -0.0003}


@pytest.mark.asyncio
async def test_multi_provider_partial_failure_resilience(monkeypatch):
    monkeypatch.setenv("EXCHANGE_PROVIDER", "multi")

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "fapi.binance.com" in url:
            raise httpx.ConnectTimeout("Binance timeout", request=request)
        if "www.okx.com" in url:
            return httpx.Response(503, json={"msg": "unavailable"})
        if "api.bybit.com" in url:
            return httpx.Response(
                200,
                json={
                    "result": {
                        "list": [
                            {
                                "markPrice": "96000.0",
                                "openInterestValue": "750000000",
                                "fundingRate": "-0.0004",
                            }
                        ]
                    }
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        data = await fetch_aggregated_metrics(client, "BTC")

    assert data["provider"] == "multi"
    assert data["price"] == 96000.0
    assert data["binance_oi_usd"] == 0.0
    assert data["okx_oi_usd"] == 0.0
    assert data["bybit_oi_usd"] == 750_000_000.0
    assert data["total_oi_usd"] == 750_000_000.0
    assert data["weighted_funding"] == -0.0004


@pytest.mark.asyncio
async def test_okx_ctval_fetch_and_liquidation_scaling():
    OKX_CT_VAL_CACHE.clear()

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {"instId": "BTC-USDT-SWAP", "ctVal": "0.01"},
                    {"instId": "ETH-USDT-SWAP", "ctVal": "0.1"},
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        ct_vals = await fetch_okx_contract_values(client=client, headers={})

    assert ct_vals["BTC-USDT-SWAP"] == 0.01
    assert ct_vals["ETH-USDT-SWAP"] == 0.1

    msg = {
        "data": [
            {
                "instId": "BTC-USDT-SWAP",
                "details": [{"bkPx": "95000", "sz": "10", "posSide": "short"}],
            },
            {
                "instId": "ETH-USDT-SWAP",
                "details": [{"bkPx": "3200", "sz": "5", "posSide": "long"}],
            },
        ]
    }
    events = parse_okx_liquidation_events(msg)
    assert events == [
        ("BTC", "SHORT", 9500.0),  # 95000 * 10 * 0.01
        ("ETH", "LONG", 1600.0),   # 3200 * 5 * 0.1
    ]


@pytest.mark.asyncio
async def test_fetch_aggregated_metrics_delta_provider(monkeypatch):
    monkeypatch.setenv("EXCHANGE_PROVIDER", "delta")
    monkeypatch.setenv("DELTA_API_KEY", "delta-test-key")
    monkeypatch.setenv("DELTA_API_SECRET", "delta-test-secret")
    monkeypatch.setenv("DELTA_BASE_URL", "https://api.india.delta.exchange")

    seen_headers = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.update(dict(request.headers))
        return httpx.Response(
            200,
            json={
                "result": [
                    {
                        "symbol": "BTCUSD",
                        "mark_price": "96250.5",
                        "oi_value_usd": "420000000",
                        "funding_rate": "-0.0003",
                    }
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        data = await fetch_aggregated_metrics(client, "BTC")

    assert seen_headers.get("api-key") == "delta-test-key"
    assert "signature" in seen_headers
    assert data["provider"] == "delta"
    assert data["price"] == 96250.5
    assert data["total_oi_usd"] == 420_000_000.0
    assert data["weighted_funding"] == -0.0003


@pytest.mark.asyncio
async def test_fetch_aggregated_metrics_shark_provider(monkeypatch):
    monkeypatch.setenv("EXCHANGE_PROVIDER", "shark")
    monkeypatch.setenv("SHARK_API_KEY", "shark-test-key")
    monkeypatch.setenv("SHARK_API_SECRET", "shark-test-secret")
    monkeypatch.setenv("SHARK_BASE_URL", "https://api.sharkexchange.in")

    seen_headers = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.update(dict(request.headers))
        return httpx.Response(
            200,
            json={
                "data": {
                    "symbol": "ETHUSDT",
                    "lastPrice": "3350.0",
                    "openInterestValue": "150000000",
                    "fundingRate": "0.0002",
                }
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        data = await fetch_aggregated_metrics(client, "ETH")

    assert seen_headers.get("x-api-key") == "shark-test-key"
    assert "x-signature" in seen_headers
    assert data["provider"] == "shark"
    assert data["price"] == 3350.0
    assert data["total_oi_usd"] == 150_000_000.0
    assert data["weighted_funding"] == 0.0002


@pytest.mark.asyncio
async def test_fetch_aggregated_metrics_custom_provider(monkeypatch):
    monkeypatch.setenv("EXCHANGE_PROVIDER", "custom")
    monkeypatch.setenv("CUSTOM_EXCHANGE_REST_URL", "https://example.test/v1/ticker?pair={pair}")
    monkeypatch.setenv("CUSTOM_EXCHANGE_API_KEY", "secret-123")
    monkeypatch.setenv("CUSTOM_EXCHANGE_AUTH_HEADER", "X-API-KEY")

    seen_headers = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.update(dict(request.headers))
        return httpx.Response(
            200,
            json={"price": 95000.0, "open_interest": 1_500_000_000.0, "funding_rate": -0.0004},
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        data = await fetch_aggregated_metrics(client, "BTC")

    assert seen_headers.get("x-api-key") == "secret-123"
    assert data["provider"] == "custom"
    assert data["price"] == 95000.0
    assert data["total_oi_usd"] == 1_500_000_000.0
    assert data["weighted_funding"] == -0.0004


@pytest.mark.asyncio
async def test_fetch_aggregated_metrics_bybit_only_with_key(monkeypatch):
    monkeypatch.setenv("EXCHANGE_PROVIDER", "bybit")
    monkeypatch.setenv("BYBIT_API_KEY", "bybit-key-xyz")

    seen_headers = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.update(dict(request.headers))
        return httpx.Response(
            200,
            json={
                "result": {
                    "list": [
                        {
                            "markPrice": "3200.5",
                            "openInterestValue": "800000000",
                            "fundingRate": "0.0002",
                        }
                    ]
                }
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        data = await fetch_aggregated_metrics(client, "ETH")

    assert seen_headers.get("x-bapi-api-key") == "bybit-key-xyz"
    assert data["provider"] == "bybit"
    assert data["bybit_oi_usd"] == 800_000_000.0
    assert data["total_oi_usd"] == 800_000_000.0


@pytest.mark.asyncio
async def test_fetch_market_context_ohlcv_volume_and_lsr(monkeypatch):
    monkeypatch.setenv("EXCHANGE_PROVIDER", "multi")

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "fapi.binance.com/fapi/v1/ticker/24hr" in url:
            return httpx.Response(200, json={"quoteVolume": "12000000000"})
        if "fapi.binance.com/fapi/v1/klines" in url:
            return httpx.Response(
                200,
                json=[
                    [1700000000000, "94000", "94500", "93800", "94300", "100"],
                    [1700000900000, "94300", "95200", "94200", "95000", "250"],
                ],
            )
        if "globalLongShortAccountRatio" in url:
            return httpx.Response(200, json=[{"longShortRatio": "0.80"}])
        if "api.bybit.com/v5/market/tickers" in url:
            return httpx.Response(200, json={"result": {"list": [{"turnover24h": "5000000000"}]}})
        if "api.bybit.com/v5/market/account-ratio" in url:
            return httpx.Response(
                200, json={"result": {"list": [{"buyRatio": "0.6", "sellRatio": "0.4"}]}}
            )
        # Simulate OKX failure to verify partial resilience
        return httpx.Response(503, json={})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        ctx = await fetch_market_context(client, "BTC")

    assert ctx["volume_24h"] == 17_000_000_000.0
    assert len(ctx["candles"]) == 2
    assert ctx["candles"][-1].close == 95000.0
    # Average of Binance 0.80 and Bybit (0.6/0.4 = 1.50) -> 1.15
    assert ctx["long_short_ratio"] == 1.15


@pytest.mark.asyncio
async def test_thousand_prefix_symbol_mapping_for_pepe(monkeypatch):
    monkeypatch.setenv("EXCHANGE_PROVIDER", "multi")
    seen_urls = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        seen_urls.append(url)
        if "fapi.binance.com/fapi/v1/premiumIndex?symbol=1000PEPEUSDT" in url:
            return httpx.Response(200, json={"markPrice": "0.021", "lastFundingRate": "0.0001"})
        if "fapi.binance.com/fapi/v1/openInterest?symbol=1000PEPEUSDT" in url:
            return httpx.Response(200, json={"openInterest": "5000000000"})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        data = await fetch_aggregated_metrics(client, "PEPE")

    assert any("1000PEPEUSDT" in u for u in seen_urls)
    assert data["symbol"] == "PEPEUSDT"
    assert data["price"] == 0.021
    assert data["binance_oi_usd"] == 105_000_000.0


@pytest.mark.asyncio
async def test_delta_provider_gets_chart_context_and_historical_series(monkeypatch):
    monkeypatch.setenv("EXCHANGE_PROVIDER", "delta")
    monkeypatch.setenv("DELTA_API_KEY", "delta-key")
    monkeypatch.setenv("DELTA_API_SECRET", "delta-secret")
    monkeypatch.setenv("DELTA_BASE_URL", "https://api.india.delta.exchange")

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "api.india.delta.exchange/v2/tickers" in url:
            return httpx.Response(200, json={"result": [{"symbol": "BTCUSD", "turnover_usd": "950000000"}]})
        if "api.india.delta.exchange/v2/history/candles" in url:
            return httpx.Response(
                200,
                json={
                    "result": [
                        {"time": 1700000000, "open": 94000, "high": 94500, "low": 93800, "close": 94300, "volume": 120},
                        {"time": 1700000900, "open": 94300, "high": 95000, "low": 94200, "close": 94900, "volume": 180},
                    ]
                },
            )
        if "globalLongShortAccountRatio" in url:
            return httpx.Response(200, json=[{"timestamp": 1700000000000, "longShortRatio": "0.85"}])
        if "futures/data/openInterestHist" in url:
            return httpx.Response(
                200,
                json=[{"timestamp": 1700000000000, "sumOpenInterestValue": "2500000000"}],
            )
        if "fapi/v1/fundingRate" in url:
            return httpx.Response(
                200,
                json=[{"fundingTime": 1700000000000, "fundingRate": "-0.0002"}],
            )
        if "takerlongshortRatio" in url:
            return httpx.Response(
                200,
                json=[{"timestamp": 1700000000000, "buySellRatio": "1.24"}],
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        ctx = await fetch_market_context(client, "BTC")
        hist = await fetch_historical_derivatives_series(client, "BTC", limit=10)

    assert ctx["volume_24h"] == 950_000_000.0
    assert len(ctx["candles"]) == 2
    assert ctx["candles"][-1].close == 94900.0
    assert ctx["long_short_ratio"] == 0.85
    assert hist["oi_series"] == [{"ts": 1700000000, "oi": 2_500_000_000.0}]
    assert hist["funding_series"] == [{"ts": 1700000000, "funding_apr": -21.9}]
    assert hist["lsr_series"] == [{"ts": 1700000000, "lsr": 0.85}]
    assert hist["taker_series"] == [{"ts": 1700000000, "ratio": 1.24}]


@pytest.mark.asyncio
async def test_scan_500_binance_symbols_and_rate_limiter_backoff(monkeypatch):
    monkeypatch.setenv("EXCHANGE_PROVIDER", "binance")
    BINANCE_UNIVERSE_CACHE["symbols"] = []
    BINANCE_UNIVERSE_CACHE["fetched_at"] = 0.0

    # 500 valid TRADING PERPETUAL USDT contracts + 2 filtered out (SETTLING / BUSD)
    exchange_symbols = [
        {
            "symbol": f"COIN{i}USDT",
            "status": "TRADING",
            "contractType": "PERPETUAL",
            "quoteAsset": "USDT",
        }
        for i in range(500)
    ] + [
        {"symbol": "OLDUSDT", "status": "SETTLING", "contractType": "PERPETUAL", "quoteAsset": "USDT"},
        {"symbol": "BTCBUSD", "status": "TRADING", "contractType": "PERPETUAL", "quoteAsset": "BUSD"},
    ]

    prem_bulk = [
        {"symbol": f"COIN{i}USDT", "markPrice": str(10.0 + i), "lastFundingRate": "-0.0001"}
        for i in range(500)
    ]
    ticker_bulk = [
        {
            "symbol": f"COIN{i}USDT",
            "quoteVolume": str((500 - i) * 1_000_000),  # COIN0 highest, COIN499 lowest
            "priceChangePercent": "2.5",
            "highPrice": str(11.0 + i),
            "lowPrice": str(9.5 + i),
        }
        for i in range(500)
    ]

    counts = {"exchangeInfo": 0, "premiumIndex": 0, "ticker24hr": 0, "openInterest": 0, "lsr": 0}
    lsr_requested = set()

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/fapi/v1/exchangeInfo"):
            counts["exchangeInfo"] += 1
            return httpx.Response(200, json={"symbols": exchange_symbols}, headers={"X-MBX-USED-WEIGHT-1M": "10"})
        if path.endswith("/fapi/v1/premiumIndex"):
            counts["premiumIndex"] += 1
            return httpx.Response(200, json=prem_bulk, headers={"X-MBX-USED-WEIGHT-1M": "11"})
        if path.endswith("/fapi/v1/ticker/24hr"):
            counts["ticker24hr"] += 1
            return httpx.Response(200, json=ticker_bulk, headers={"X-MBX-USED-WEIGHT-1M": "51"})
        if path.endswith("/fapi/v1/openInterest"):
            counts["openInterest"] += 1
            return httpx.Response(200, json={"openInterest": "1000"}, headers={"X-MBX-USED-WEIGHT-1M": "250"})
        if path.endswith("/futures/data/globalLongShortAccountRatio"):
            counts["lsr"] += 1
            sym = request.url.params.get("symbol")
            lsr_requested.add(sym)
            return httpx.Response(200, json=[{"longShortRatio": "0.75"}], headers={"X-MBX-USED-WEIGHT-1M": "300"})
        return httpx.Response(404)

    limiter = BinanceRateLimiter(max_weight=2400, backoff_ratio=0.80)
    # Give COIN450 (outside top 100 by volume) a high prior score >= 60 so L/S is also fetched for it
    prev_scores = {"COIN450": 72.0}

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        rows = await scan_all_binance_symbols(
            client,
            previous_scores=prev_scores,
            rate_limiter=limiter,
            force_refresh_universe=True,
            max_concurrency=20,
        )

    assert len(rows) == 500
    assert counts["exchangeInfo"] == 1
    assert counts["premiumIndex"] == 1
    assert counts["ticker24hr"] == 1
    assert counts["openInterest"] == 500
    # Top 100 by volume (COIN0..COIN99) + COIN450 (score >= 60) = 101 L/S calls
    assert counts["lsr"] == 101
    assert "COIN450USDT" in lsr_requested
    assert "COIN250USDT" not in lsr_requested

    # Verify rate limiter backs off at >= 80% of 2400 (1920)
    limiter.update_from_headers(httpx.Headers({"X-MBX-USED-WEIGHT-1M": "1920"}))
    assert limiter.is_throttled
    backed_off = await limiter.acquire(backoff_sleep=0.01)
    assert backed_off is True
    assert limiter.backoff_count == 1


@pytest.mark.asyncio
async def test_binance_451_geo_block_and_bybit_okx_url_flags(monkeypatch):
    from backend.exchanges import (
        discover_binance_usdt_perpetuals,
        get_bybit_base_url,
        get_okx_base_url,
    )

    monkeypatch.setenv("BYBIT_BASE_URL", "https://bybit-proxy.example.com/")
    monkeypatch.setenv("OKX_BASE_URL", "https://okx-proxy.example.com/")
    assert get_bybit_base_url() == "https://bybit-proxy.example.com"
    assert get_okx_base_url() == "https://okx-proxy.example.com"

    BINANCE_UNIVERSE_CACHE["symbols"] = []
    BINANCE_UNIVERSE_CACHE["fetched_at"] = 0.0

    def handler_451(_: httpx.Request) -> httpx.Response:
        return httpx.Response(451, json={"msg": "Service unavailable from restricted location"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_451)) as client:
        with pytest.raises(RuntimeError, match="EXCHANGE_PROVIDER=bybit"):
            await discover_binance_usdt_perpetuals(client, force=True)


