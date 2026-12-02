"""Unit tests for state store, AI fallback, Supabase logger, FastAPI routes, and WS cleanup."""

import json
import time

from fastapi.testclient import TestClient
import httpx
import pytest

from backend import main as app_main
from backend.ai_analyst import (
    _validate_briefing_json,
    build_telemetry_payload,
    generate_ai_briefing,
    generate_structured_ai_briefing,
)
from backend.quant_engine import MarketSnapshot, SqueezeSignal
from backend.state_store import UpstashStateStore
from backend.supabase_logger import SupabaseLogger


@pytest.mark.asyncio
async def test_state_store_in_memory_fallback_and_rolling_eviction(monkeypatch):
    store = UpstashStateStore(redis_url="", rest_token="")
    assert not store.uses_redis

    await store.append_metric_point("BTC", 1_000_000.0, 95_000.0)
    await store.append_metric_point("BTC", 1_050_000.0, 95_100.0)
    hist = await store.get_history("BTC")
    assert len(hist) == 2
    assert hist[-1]["oi"] == 1_050_000.0

    base_t = 1_700_000_000.0
    monkeypatch.setattr(time, "time", lambda: base_t)
    await store.record_liquidation("BTC", "SHORT", 100_000.0)

    # 10 minutes later: still inside 15-minute rolling window
    monkeypatch.setattr(time, "time", lambda: base_t + 600)
    await store.record_liquidation("BTC", "LONG", 25_000.0)
    liqs = await store.get_15m_liquidations("BTC")
    assert liqs["SHORT"] == 100_000.0
    assert liqs["LONG"] == 25_000.0

    # 20 minutes after base_t: first bucket should be evicted
    monkeypatch.setattr(time, "time", lambda: base_t + 1200)
    liqs_after = await store.get_15m_liquidations("BTC")
    assert liqs_after["SHORT"] == 0.0
    assert liqs_after["LONG"] == 25_000.0
    assert len(store._mem_liqs) == 1

    assert await store.can_send_ai_alert("BTC", cooldown_sec=60) is True
    assert await store.can_send_ai_alert("BTC", cooldown_sec=60) is False

    # Config persistence (watchlist + alert threshold)
    assert await store.get_watchlist(["BTC", "ETH"]) == ["BTC", "ETH"]
    await store.save_watchlist(["BTC", "ETH", "AVAX"])
    assert await store.get_watchlist(["BTC", "ETH"]) == ["BTC", "ETH", "AVAX"]
    await store.save_alert_threshold(82.5)
    assert await store.get_alert_threshold(75.0) == 82.5


@pytest.mark.asyncio
async def test_state_store_https_without_token_and_invalid_scheme_do_not_crash():
    https_no_token = UpstashStateStore(
        redis_url="https://guided-loon-218886.upstash.io", rest_token=""
    )
    assert not https_no_token.uses_redis
    await https_no_token.append_metric_point("ETH", 100.0, 3000.0)
    assert len(await https_no_token.get_history("ETH")) == 1

    invalid_scheme = UpstashStateStore(redis_url="ftp://invalid-redis-host", rest_token="")
    assert not invalid_scheme.uses_redis


@pytest.mark.asyncio
async def test_state_store_upstash_rest_mode():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append((str(request.url), request.headers.get("authorization"), body))
        if str(request.url).endswith("/pipeline"):
            if body[0][0] == "HGETALL":
                return httpx.Response(
                    200,
                    json=[{"result": ["LONG", "1200", "SHORT", "4500"]}]
                    + [{"result": []}] * (len(body) - 1),
                )
            return httpx.Response(200, json=[{"result": "OK"} for _ in body])
        if body[0] == "SET":
            return httpx.Response(200, json={"result": "OK"})
        return httpx.Response(200, json={"result": []})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        store = UpstashStateStore(
            redis_url="https://example.upstash.io",
            rest_token="rest-token-123",
            http_client=http_client,
        )
        assert store.uses_redis
        assert store.uses_rest
        await store.record_liquidation("BTC", "SHORT", 4500.0)
        liqs = await store.get_15m_liquidations("BTC")
        assert liqs == {"LONG": 1200.0, "SHORT": 4500.0}
        assert await store.can_send_ai_alert("BTC", cooldown_sec=120) is True
        assert calls[0][1] == "Bearer rest-token-123"


@pytest.mark.asyncio
async def test_ai_briefing_deterministic_fallback(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    snap = MarketSnapshot("BTCUSDT", 95_000.0, 1_000_000_000.0, -0.0005, 5_000.0, 400_000.0, 0.0)
    signal = SqueezeSignal("BTCUSDT", "SHORT_SQUEEZE", 100.0, 4.0, -54.75, 0.98, "Coiled OI surge")
    structured = await generate_structured_ai_briefing(snap, signal)
    assert set(structured.keys()) == {"headline", "drivers", "invalidation", "risk_note"}
    assert "N/A" in " ".join(structured["drivers"])  # missing RSI / ML prob reported as N/A
    total_words = len(
        " ".join([structured["headline"], *structured["drivers"], structured["invalidation"], structured["risk_note"]]).split()
    )
    assert total_words < 90

    text = await generate_ai_briefing(snap, signal)
    assert "[Quant Alert]" in text
    assert "BTCUSDT SHORT_SQUEEZE" in text


def test_ai_briefing_json_validator_enforces_word_limit_and_bias():
    payload = build_telemetry_payload(
        MarketSnapshot("ETHUSDT", 3200.0, 500e6, 0.0005, 200_000.0, 0.0, 0.0),
        SqueezeSignal("ETHUSDT", "LONG_SQUEEZE", 85.0, 3.0, 54.75, -1.0, "Crowded longs"),
        indicators={"rsi_14": 32.0},
        ml_prediction={"long_squeeze_prob": 78.5, "short_squeeze_prob": 5.0},
    )
    assert payload["short_liq_15m_usd"] is None
    assert payload["ml_probability_pct"] == 78.5

    valid_json = (
        '{"headline":"ETHUSDT long squeeze catalyst","drivers":["1h OI +3.0%","Funding +54.75%"],'
        '"invalidation":"Hold above $3,200","risk_note":"High volatility warning"}'
    )
    assert _validate_briefing_json(valid_json, "LONG_SQUEEZE") is not None

    # Contradicting bias should be rejected
    bad_bias = (
        '{"headline":"ETHUSDT SHORT_SQUEEZE catalyst","drivers":["1h OI +3.0%"],'
        '"invalidation":"Hold above $3,200","risk_note":"High volatility"}'
    )
    assert _validate_briefing_json(bad_bias, "LONG_SQUEEZE") is None

    # Over 90 words should be rejected
    long_words = " ".join(["word"] * 95)
    too_long = json.dumps(
        {"headline": "Test", "drivers": [long_words], "invalidation": "None", "risk_note": "Warn"}
    )
    assert _validate_briefing_json(too_long, "LONG_SQUEEZE") is None


@pytest.mark.asyncio
async def test_supabase_logger_disabled_is_noop(monkeypatch):
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("NEXT_PUBLIC_SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_KEY", raising=False)
    monkeypatch.delenv("SUPABASE_PUBLISHABLE_KEY", raising=False)
    monkeypatch.delenv("NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY", raising=False)
    supa = SupabaseLogger(url="", service_key="")
    assert not supa.enabled
    assert await supa.fetch_recent_events() == []


def test_supabase_logger_headers_for_sb_and_jwt_keys():
    supa_modern = SupabaseLogger(
        url="https://example.supabase.co",
        service_key="sb_publishable_test_key",
    )
    assert supa_modern.enabled
    assert supa_modern.headers["apikey"] == "sb_publishable_test_key"
    assert "Authorization" not in supa_modern.headers

    supa_jwt = SupabaseLogger(
        url="https://example.supabase.co",
        service_key="eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.test",
    )
    assert supa_jwt.headers["apikey"] == "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.test"
    assert supa_jwt.headers["Authorization"].startswith("Bearer eyJ")


@pytest.mark.asyncio
async def test_supabase_backfill_1h_outcomes_directional_signs_and_errors():
    patches = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "row-short",
                        "symbol": "BTCUSDT",
                        "squeeze_type": "SHORT_SQUEEZE",
                        "trigger_price": 100.0,
                    },
                    {
                        "id": "row-long",
                        "symbol": "ETHUSDT",
                        "squeeze_type": "LONG_SQUEEZE",
                        "trigger_price": 200.0,
                    },
                ],
            )
        if request.method == "PATCH":
            payload = json.loads(request.content.decode("utf-8"))
            patches.append((str(request.url), payload))
            if "row-long" in str(request.url):
                return httpx.Response(500, text="db error")
            return httpx.Response(200, json=[payload])
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        supa = SupabaseLogger(
            url="https://example.supabase.co",
            service_key="sb_secret_test",
            http_client=client,
        )
        # BTC rose +10% (favorable for SHORT_SQUEEZE -> +10.0)
        # ETH fell -5% (favorable for LONG_SQUEEZE -> +5.0)
        await supa.backfill_1h_outcomes({"BTCUSDT": 110.0, "ETHUSDT": 190.0})

    assert len(patches) == 2
    assert patches[0][1] == {"price_after_1h": 110.0, "outcome_pct": 10.0}
    assert patches[1][1] == {"price_after_1h": 190.0, "outcome_pct": 5.0}

    # Non-200 GET should safely return without patching
    def error_get_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="unauthorized")

    async with httpx.AsyncClient(transport=httpx.MockTransport(error_get_handler)) as client:
        supa_err = SupabaseLogger(
            url="https://example.supabase.co",
            service_key="sb_secret_test",
            http_client=client,
        )
        await supa_err.backfill_1h_outcomes({"BTCUSDT": 110.0})


def test_fastapi_routes_and_ws_cleanup_isolated(monkeypatch):
    monkeypatch.setenv("DISABLE_BACKGROUND_STREAMS", "1")
    fake_store = UpstashStateStore(redis_url="", rest_token="")
    fake_supa = SupabaseLogger(url="", service_key="")
    monkeypatch.setattr(app_main, "store", fake_store)
    monkeypatch.setattr(app_main, "supa", fake_supa)
    monkeypatch.setattr(
        app_main,
        "latest_state",
        {"BTC": {"snapshot": {"symbol": "BTCUSDT", "price": 95000.0}}},
    )
    app_main.connected_clients.clear()

    with TestClient(app_main.app) as client:
        res_health = client.get("/health")
        assert res_health.status_code == 200
        health_json = res_health.json()
        assert health_json["status"] == "ok"
        assert health_json["redis_enabled"] is False
        assert health_json["supabase_enabled"] is False

        res_signals = client.get("/api/signals")
        assert res_signals.status_code == 200
        assert len(res_signals.json()) == 1

        res_history = client.get("/api/history")
        assert res_history.status_code == 200
        assert res_history.json() == []

        with client.websocket_connect("/ws/live") as ws:
            initial = ws.receive_json()
            assert initial[0]["snapshot"]["symbol"] == "BTCUSDT"
            assert len(app_main.connected_clients) == 1

        # After client disconnects, connected_clients must be cleaned up
        deadline = time.monotonic() + 1.0
        while app_main.connected_clients and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(app_main.connected_clients) == 0


@pytest.mark.asyncio
async def test_supabase_log_and_fetch_market_history_and_timeseries_route(monkeypatch):
    posted = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and "market_snapshots" in str(request.url):
            payload = json.loads(request.content.decode("utf-8"))
            posted.append(payload)
            return httpx.Response(201, json=[payload])
        if request.method == "GET" and "market_snapshots" in str(request.url):
            # PostgREST returns desc order; logger reverses to chronological asc
            return httpx.Response(
                200,
                json=[
                    {"symbol": "BTCUSDT", "price": 95200.0, "created_at": "2026-12-01T10:01:00Z"},
                    {"symbol": "BTCUSDT", "price": 95000.0, "created_at": "2026-12-01T10:00:00Z"},
                ],
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        supa = SupabaseLogger(
            url="https://example.supabase.co",
            service_key="sb_secret_test",
            http_client=client,
        )
        snap = MarketSnapshot("BTCUSDT", 95200.0, 1_200_000_000.0, -0.0003, 5_000.0, 200_000.0, 5_000_000_000.0)
        sig = SqueezeSignal("BTCUSDT", "SHORT_SQUEEZE", 80.0, 3.2, -32.85, 0.95, "Coiled OI surge")
        await supa.log_market_snapshot(
            snap,
            sig,
            {"rsi_14": 62.5, "atr_pct": 1.15, "volume_spike_ratio": 2.4, "oi_price_divergence": 2.1, "long_short_ratio": 0.88},
        )
        rows = await supa.fetch_market_history("BTCUSDT", limit=50)

    assert len(posted) == 1
    assert posted[0]["volume_24h_usd"] == 5_000_000_000.0
    assert posted[0]["rsi_14"] == 62.5
    assert [r["price"] for r in rows] == [95000.0, 95200.0]

    # Verify /api/timeseries/{symbol} memory fallback
    monkeypatch.setenv("DISABLE_BACKGROUND_STREAMS", "1")
    fake_store = UpstashStateStore(redis_url="", rest_token="")
    await fake_store.append_metric_point("BTC", 1_000_000.0, 95000.0, extra={"rsi": 55.0})
    monkeypatch.setattr(app_main, "store", fake_store)
    monkeypatch.setattr(app_main, "supa", SupabaseLogger(url="", service_key=""))

    with TestClient(app_main.app) as client:
        res = client.get("/api/timeseries/BTCUSDT?limit=10")
        assert res.status_code == 200
        body = res.json()
        assert body["symbol"] == "BTCUSDT"
        assert body["source"] == "memory"
        assert len(body["points"]) == 1
        assert body["points"][0]["rsi"] == 55.0


def test_watchlist_and_alert_threshold_routes(monkeypatch):
    monkeypatch.setenv("DISABLE_BACKGROUND_STREAMS", "1")
    monkeypatch.setattr(app_main, "store", UpstashStateStore(redis_url="", rest_token=""))
    monkeypatch.setattr(app_main, "supa", SupabaseLogger(url="", service_key=""))
    original_symbols = list(app_main.SYMBOLS)
    try:
        with TestClient(app_main.app) as client:
            res_get = client.get("/api/watchlist")
            assert res_get.status_code == 200
            assert "BTC" in res_get.json()["symbols"]

            res_add = client.post("/api/watchlist", json={"symbol": "avaxusdt"})
            assert res_add.status_code == 200
            assert res_add.json()["symbol"] == "AVAX"
            assert "AVAX" in res_add.json()["symbols"]

            res_del = client.delete("/api/watchlist/AVAX")
            assert res_del.status_code == 200
            assert "AVAX" not in res_del.json()["symbols"]

            res_thresh = client.post("/api/settings/alerts", json={"score_threshold": 82.0})
            assert res_thresh.status_code == 200
            assert res_thresh.json()["alert_threshold"] == 82.0

            res_bad = client.post("/api/watchlist", json={"symbol": "!!invalid!!"})
            assert res_bad.status_code == 400
    finally:
        app_main.SYMBOLS[:] = original_symbols
        app_main.alert_config["score_threshold"] = 75.0


@pytest.mark.asyncio
async def test_ws_live_cleans_up_on_send_failure(monkeypatch):
    class FailingWebSocket:
        async def accept(self):
            return None

        async def send_json(self, _data):
            raise RuntimeError("broken pipe")

        async def receive_text(self):
            return ""

    monkeypatch.setattr(
        app_main,
        "latest_state",
        {"BTC": {"snapshot": {"symbol": "BTCUSDT", "price": 95000.0}}},
    )
    app_main.connected_clients.clear()
    ws = FailingWebSocket()
    with pytest.raises(RuntimeError, match="broken pipe"):
        await app_main.ws_live(ws)
    assert ws not in app_main.connected_clients
    assert len(app_main.connected_clients) == 0


@pytest.mark.asyncio
async def test_telegram_alert_respects_backtest_threshold(monkeypatch):
    from backend.ai_analyst import get_telegram_alert_threshold, send_telegram_alert

    monkeypatch.delenv("TELEGRAM_ALERT_THRESHOLD", raising=False)
    monkeypatch.delenv("ALERT_SCORE_THRESHOLD", raising=False)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "bot-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "12345")

    assert get_telegram_alert_threshold() == 90.0

    sent_payloads = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"ok": True})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        below = await send_telegram_alert("too noisy", http_client=client, score=85.0)
        above = await send_telegram_alert("high conviction", http_client=client, score=90.0)

    assert below is False
    assert above is True
    assert len(sent_payloads) == 1
    assert sent_payloads[0]["text"] == "high conviction"

