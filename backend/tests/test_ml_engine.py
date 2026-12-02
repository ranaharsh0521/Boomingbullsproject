"""Unit and integration tests for ML training, inference, and live prediction validation."""

from fastapi.testclient import TestClient

import pandas as pd

from backend import main as app_main
from backend.indicators import IndicatorSnapshot
from backend.ml_engine import SqueezeMLEngine
from backend.quant_engine import MarketSnapshot, SqueezeSignal
from backend.state_store import UpstashStateStore
from backend.supabase_logger import SupabaseLogger
from ml_training.collect_forever import collect_once, get_checkpoint, init_db, set_checkpoint, upsert_history_rows
from ml_training.dataset import (
    FEATURE_COLUMNS,
    FORBIDDEN_FUTURE_COLUMNS,
    label_forward_outcome,
    load_csv_dataset,
    load_sqlite_dataset,
    purged_walk_forward_splits,
)
from ml_training.evaluate import compute_live_validation_metrics
from ml_training.fetch_history import align_exchange_history_rows
from ml_training.train import train_models


def test_train_and_inference_pipeline(tmp_path):
    bundle_path = tmp_path / "squeeze_bundle.joblib"
    metrics_path = tmp_path / "metrics.json"
    eval_path = tmp_path / "eval.md"
    metrics = train_models(
        bundle_path=bundle_path,
        metrics_path=metrics_path,
        eval_report_path=eval_path,
        seed=42,
    )

    assert bundle_path.exists()
    assert metrics_path.exists()
    assert eval_path.exists()
    assert metrics["headline_metric"] == "macro_squeeze_pr_auc"
    assert metrics["macro_squeeze_pr_auc"] >= 0.85
    assert metrics["macro_f1"] >= 0.80
    assert metrics["ml_kept"] is True
    assert "always_neutral" in metrics["baselines"]
    assert "rule_based" in metrics["baselines"]
    assert len(metrics["confusion_matrix"]) == 3
    assert len(metrics["walk_forward_folds"]) == 5
    assert "positives_short" in metrics["walk_forward_folds"][0]
    assert "short_pr_auc" in metrics["walk_forward_folds"][0]
    assert len(metrics["reliability_table"]["bins"]) == 10
    assert "pr_auc" in metrics["per_class"]["SHORT_SQUEEZE"]

    ml = SqueezeMLEngine(bundle_path=bundle_path)
    assert ml.is_loaded

    # Short squeeze setup
    short_snap = MarketSnapshot("BTCUSDT", 95000.0, 1_500_000_000.0, -0.0005, 5_000.0, 600_000.0, 10e9)
    short_sig = SqueezeSignal("BTCUSDT", "SHORT_SQUEEZE", 100.0, 4.5, -54.75, 0.98, "Coiled OI surge")
    short_ind = IndicatorSnapshot(
        rsi_14=66.0,
        atr_pct=1.4,
        volume_spike_ratio=2.8,
        oi_price_divergence=3.5,
        price_change_15m_pct=1.0,
        long_short_ratio=0.68,
    )
    short_pred = ml.predict(short_snap, short_sig, short_ind)
    assert short_pred.model_source == "sklearn_ensemble"
    assert short_pred.short_squeeze_prob > short_pred.long_squeeze_prob
    assert short_pred.short_squeeze_prob > 50.0

    # Long squeeze setup
    long_snap = MarketSnapshot("ETHUSDT", 3200.0, 800_000_000.0, 0.0006, 550_000.0, 5_000.0, 5e9)
    long_sig = SqueezeSignal("ETHUSDT", "LONG_SQUEEZE", 100.0, 4.2, 65.7, -0.98, "Over-leveraged longs")
    long_ind = IndicatorSnapshot(
        rsi_14=34.0,
        atr_pct=1.5,
        volume_spike_ratio=2.5,
        oi_price_divergence=5.0,
        price_change_15m_pct=-0.8,
        long_short_ratio=1.75,
    )
    long_pred = ml.predict(long_snap, long_sig, long_ind)
    assert long_pred.long_squeeze_prob > long_pred.short_squeeze_prob
    assert long_pred.long_squeeze_prob > 50.0


def test_ml_engine_fallback_without_bundle(tmp_path):
    ml = SqueezeMLEngine(bundle_path=tmp_path / "missing.joblib")
    assert not ml.is_loaded

    snap = MarketSnapshot("SOLUSDT", 180.0, 200_000_000.0, -0.0004, 1_000.0, 120_000.0, 1e9)
    sig = SqueezeSignal("SOLUSDT", "SHORT_SQUEEZE", 80.0, 3.0, -43.8, 0.98, "Crowded shorts")
    ind = IndicatorSnapshot(62.0, 1.1, 2.0, 2.2, 0.8, 0.75)
    pred = ml.predict(snap, sig, ind)
    assert pred.model_source == "heuristic_fallback"
    assert pred.short_squeeze_prob > pred.long_squeeze_prob


def test_csv_dataset_and_live_validation_metrics(tmp_path):
    assert label_forward_outcome(2.2, future_short_liq=1000.0, require_liquidations=True) == 1
    assert label_forward_outcome(2.2, future_short_liq=0.0, require_liquidations=True) == 0
    assert label_forward_outcome(-2.2, future_long_liq=1000.0, require_liquidations=True) == 2
    assert label_forward_outcome(0.5) == 0

    csv_file = tmp_path / "snapshots.csv"
    csv_file.write_text(
        "symbol,created_at,price,oi_change_pct,funding_annualized,long_liq_15m,short_liq_15m,rsi_14,atr_pct,volume_spike_ratio,oi_price_divergence,long_short_ratio\n"
        "BTCUSDT,2026-12-01T00:00:00Z,100.0,3.0,-40.0,1000,1000,62,0.5,2.1,2.5,0.7\n"
        "BTCUSDT,2026-12-01T00:15:00Z,100.5,3.2,-42.0,1000,120000,64,0.5,2.3,2.7,0.7\n"
        "BTCUSDT,2026-12-01T00:30:00Z,101.0,1.0,5.0,5000,5000,52,0.5,1.0,0.5,1.0\n"
        "BTCUSDT,2026-12-01T00:45:00Z,102.0,0.5,5.0,5000,5000,55,0.5,1.0,0.1,1.0\n"
        "BTCUSDT,2026-12-01T01:00:00Z,103.0,0.2,5.0,5000,5000,56,0.5,1.0,0.0,1.0\n",
        encoding="utf-8",
    )
    X_df, y = load_csv_dataset(csv_file, horizon_steps=4)
    assert len(X_df) == 1
    assert y[0] == 1  # +3.0% move >= 2% AND future short liquidations > 0 -> SHORT_SQUEEZE

    events = [
        {"outcome_pct": 4.0, "price_after_1h": 104.0},
        {"outcome_pct": -1.5, "price_after_1h": 98.5},
        {"outcome_pct": None, "price_after_1h": None},
    ]
    live = compute_live_validation_metrics(events)
    assert live["total_events"] == 3
    assert live["resolved_1h"] == 2
    assert live["pending_1h"] == 1
    assert live["wins"] == 1
    assert live["false_positives"] == 1
    assert live["win_rate_pct"] == 50.0
    assert live["false_positive_rate_pct"] == 50.0


def test_zero_future_leakage_and_purged_walk_forward(tmp_path):
    assert not (set(FEATURE_COLUMNS) & FORBIDDEN_FUTURE_COLUMNS)

    base_rows = [
        ("BTCUSDT", "2026-12-01T00:00:00Z", 100.0, 1.0, 100.0),
        ("BTCUSDT", "2026-12-01T00:15:00Z", 100.2, 1.0, 100.0),
        ("BTCUSDT", "2026-12-01T00:30:00Z", 100.4, 1.0, 100.0),
        ("BTCUSDT", "2026-12-01T00:45:00Z", 100.5, 1.0, 100.0),
        # Future rows (idx >= 4)
        ("BTCUSDT", "2026-12-01T01:00:00Z", 100.6, 1.0, 0.0),
        ("BTCUSDT", "2026-12-01T01:15:00Z", 100.7, 1.0, 0.0),
        ("BTCUSDT", "2026-12-01T01:30:00Z", 100.8, 1.0, 0.0),
        ("BTCUSDT", "2026-12-01T01:45:00Z", 100.9, 1.0, 0.0),
    ]

    def _write(csv_p, rows):
        lines = [
            "symbol,created_at,price,oi_change_pct,funding_annualized,long_liq_15m,short_liq_15m,rsi_14,atr_pct,volume_spike_ratio,oi_price_divergence,long_short_ratio,price_change_15m_pct"
        ]
        for sym, ts, px, oi_c, sliq in rows:
            lines.append(f"{sym},{ts},{px},{oi_c},-10.0,100.0,{sliq},50.0,0.5,1.0,0.5,1.0,0.1")
        csv_p.write_text("\n".join(lines), encoding="utf-8")

    csv_before = tmp_path / "before.csv"
    csv_after = tmp_path / "after.csv"
    _write(csv_before, base_rows)

    mutated_rows = list(base_rows)
    mutated_rows[4] = ("BTCUSDT", "2026-12-01T01:00:00Z", 105.0, 9.0, 500_000.0)
    mutated_rows[5] = ("BTCUSDT", "2026-12-01T01:15:00Z", 106.0, 9.0, 500_000.0)
    _write(csv_after, mutated_rows)

    X_before, y_before = load_csv_dataset(csv_before, horizon_steps=4)
    X_after, y_after = load_csv_dataset(csv_after, horizon_steps=4)

    # Features at row 0..3 must be 100% invariant to future row mutations; labels at row 0..3 must flip
    pd.testing.assert_frame_equal(X_before.iloc[:4], X_after.iloc[:4])
    assert y_before[0] == 0
    assert y_after[0] == 1

    # Purged walk-forward: 5 chronological folds with embargo >= 4
    splits = purged_walk_forward_splits(n_samples=600, n_splits=5, embargo=4)
    assert len(splits) == 5
    for tr_idx, va_idx in splits:
        assert tr_idx.max() < va_idx.min()
        assert int(va_idx.min() - tr_idx.max()) >= 5  # 4 embargo rows strictly excluded


def test_validation_metrics_route_isolated(monkeypatch):
    monkeypatch.setenv("DISABLE_BACKGROUND_STREAMS", "1")
    monkeypatch.setattr(app_main, "store", UpstashStateStore(redis_url="", rest_token=""))
    monkeypatch.setattr(app_main, "supa", SupabaseLogger(url="", service_key=""))

    with TestClient(app_main.app) as client:
        res = client.get("/api/metrics/validation")
        assert res.status_code == 200
        body = res.json()
        assert body["live_validation"]["total_events"] == 0
        assert "ml_model_loaded" in body
        assert "eval_report" in body
        assert "headline_metric" in body["eval_report"]


def test_ml_discarded_when_not_beating_rule_baseline(tmp_path):
    import joblib

    bundle_path = tmp_path / "discarded_bundle.joblib"
    joblib.dump(
        {
            "feature_columns": FEATURE_COLUMNS,
            "ml_kept": False,
            "classifier": None,
            "metrics": {"ml_kept": False, "macro_squeeze_pr_auc": 0.04},
        },
        bundle_path,
    )
    ml = SqueezeMLEngine(bundle_path=bundle_path)
    assert not ml.is_loaded
    snap = MarketSnapshot("SOLUSDT", 180.0, 200_000_000.0, -0.0004, 1_000.0, 120_000.0, 1e9)
    sig = SqueezeSignal("SOLUSDT", "SHORT_SQUEEZE", 80.0, 3.0, -43.8, 0.98, "Crowded shorts")
    ind = IndicatorSnapshot(62.0, 1.1, 2.0, 2.2, 0.8, 0.75)
    pred = ml.predict(snap, sig, ind)
    assert pred.model_source == "heuristic_fallback"


def test_align_exchange_history_rows():
    base_ms = 1_700_000_000_000
    klines = [
        [base_ms + i * 900_000, "100", "102", "99", str(100 + i * 0.5), "500"]
        for i in range(26)
    ]
    oi_rows = [
        {"timestamp": base_ms + i * 900_000, "sumOpenInterestValue": str(1_000_000_000 + i * 5_000_000)}
        for i in range(26)
    ]
    funding_rows = [{"fundingTime": base_ms, "fundingRate": "-0.0002"}]
    lsr_rows = [{"timestamp": base_ms + 20 * 900_000, "longShortRatio": "0.78"}]

    rows = align_exchange_history_rows("BTC", klines, oi_rows, funding_rows, lsr_rows)
    assert len(rows) == 6
    assert rows[0]["symbol"] == "BTCUSDT"
    assert rows[0]["long_short_ratio"] == 0.78
    assert rows[0]["funding_annualized"] == -21.9
    assert rows[0]["rsi_14"] == 100.0


async def _run_mocked_collect_once(db_path):
    import httpx
    from backend.exchanges import BINANCE_UNIVERSE_CACHE, BinanceRateLimiter

    BINANCE_UNIVERSE_CACHE["symbols"] = []
    BINANCE_UNIVERSE_CACHE["fetched_at"] = 0.0

    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/exchangeInfo"):
            return httpx.Response(
                200,
                json={
                    "symbols": [
                        {"symbol": "BTCUSDT", "status": "TRADING", "contractType": "PERPETUAL", "quoteAsset": "USDT"},
                        {"symbol": "ALPHAUSDT", "status": "TRADING", "contractType": "PERPETUAL", "quoteAsset": "USDT"},
                    ]
                },
            )
        if path.endswith("/premiumIndex"):
            return httpx.Response(
                200,
                json=[
                    {"symbol": "BTCUSDT", "markPrice": "95000.0", "lastFundingRate": "-0.0002"},
                    {"symbol": "ALPHAUSDT", "markPrice": "2.0", "lastFundingRate": "0.0003"},
                ],
            )
        if path.endswith("/ticker/24hr"):
            return httpx.Response(
                200,
                json=[
                    {"symbol": "BTCUSDT", "quoteVolume": "900000000", "priceChangePercent": "2.5"},
                    {"symbol": "ALPHAUSDT", "quoteVolume": "15000000", "priceChangePercent": "-1.2"},
                ],
            )
        if path.endswith("/openInterest"):
            return httpx.Response(200, json={"openInterest": "10000"})
        if path.endswith("/globalLongShortAccountRatio"):
            return httpx.Response(200, json=[{"longShortRatio": "1.25"}])
        if path.endswith("/takerlongshortRatio"):
            return httpx.Response(200, json=[{"buySellRatio": "1.4"}])
        return httpx.Response(404, json={})

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        return await collect_once(
            db_path=db_path,
            client=client,
            rate_limiter=BinanceRateLimiter(),
            ts_now=1_700_000_900,
        )


def test_collect_forever_resumable_sqlite_and_group_zscores(tmp_path):
    import asyncio

    db_path = tmp_path / "history.db"
    init_db(db_path)

    # Seed 10 historical 15m bars for BTC (large cap) and ALPHA (small cap)
    seed_rows = []
    base_ts = 1_700_000_000
    for i in range(10):
        ts_b = ((base_ts + i * 900) // 900) * 900
        for sym, px, oi_usd, oi_chg, fund in [
            ("BTCUSDT", 94000.0 + i * 50, 900_000_000.0, 0.5 + i * 0.2, -15.0 + i),
            ("ALPHAUSDT", 2.0 + i * 0.01, 5_000_000.0, -0.5 + i * 0.3, 20.0 - i),
        ]:
            seed_rows.append(
                {
                    "symbol": sym,
                    "raw_symbol": sym,
                    "ts_bucket": ts_b,
                    "price": px,
                    "open_interest_usd": oi_usd,
                    "oi_change_pct": oi_chg,
                    "funding_annualized": fund,
                    "long_short_ratio": 1.0,
                    "taker_buy_sell_ratio": 1.1,
                    "volume_24h": 800_000_000.0 if sym == "BTCUSDT" else 5_000_000.0,
                }
            )
    assert upsert_history_rows(db_path, seed_rows) == 20
    # Re-upserting same rows is idempotent (resumable after crash)
    assert upsert_history_rows(db_path, seed_rows[:4]) == 4
    set_checkpoint(db_path, "backfill_top100_30d", 1_700_000_900, {"completed_raw_symbols": ["BTCUSDT"]})
    ckpt = get_checkpoint(db_path, "backfill_top100_30d")
    assert ckpt is not None and ckpt["details"]["completed_raw_symbols"] == ["BTCUSDT"]

    written = asyncio.run(_run_mocked_collect_once(db_path))
    assert written == 2

    X_df, y, _, summary = load_sqlite_dataset(db_path, horizon_steps=4)
    assert summary["symbols"] == 2
    assert set(FEATURE_COLUMNS).issubset(X_df.columns)
    # Check cap_group separation (BTCUSDT = 2.0 large cap, ALPHAUSDT = 0.0 small cap)
    assert set(X_df["cap_group"].unique()) == {0.0, 2.0}
    assert len(X_df) == len(y)

