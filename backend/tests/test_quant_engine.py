"""Unit tests for the quantitative squeeze detector and liquidation cluster estimator."""

from backend.quant_engine import (
    MarketSnapshot,
    SqueezeDetectorEngine,
    compute_liquidation_clusters,
)


def test_short_squeeze_trigger():
    engine = SqueezeDetectorEngine()
    engine.evaluate(
        MarketSnapshot("BTCUSDT", 95000.0, 1_000_000_000.0, -0.0004, 10_000.0, 250_000.0, 0.0)
    )
    sig = engine.evaluate(
        MarketSnapshot("BTCUSDT", 95100.0, 1_040_000_000.0, -0.0005, 5_000.0, 400_000.0, 0.0)
    )

    assert sig.squeeze_type == "SHORT_SQUEEZE"
    assert sig.score >= 70.0
    assert sig.oi_change_pct == 4.0
    assert sig.funding_annualized < -25.0
    assert "Coiled OI surge" in sig.trigger_reason


def test_long_squeeze_trigger():
    engine = SqueezeDetectorEngine()
    engine.evaluate(
        MarketSnapshot("ETHUSDT", 3200.0, 500_000_000.0, 0.0005, 200_000.0, 10_000.0, 0.0)
    )
    sig = engine.evaluate(
        MarketSnapshot("ETHUSDT", 3205.0, 520_000_000.0, 0.0006, 350_000.0, 5_000.0, 0.0)
    )

    assert sig.squeeze_type == "LONG_SQUEEZE"
    assert sig.score >= 70.0
    assert sig.funding_annualized > 35.0


def test_cascade_bonus_requires_directional_alignment():
    engine = SqueezeDetectorEngine()
    # Crowded shorts (-0.0004 funding -> SHORT_SQUEEZE), but longs are getting liquidated
    sig = engine.evaluate(
        MarketSnapshot("SOLUSDT", 180.0, 200_000_000.0, -0.0004, 400_000.0, 5_000.0, 0.0),
        oi_change_pct_override=3.0,
    )
    # Should get +35 (OI) + 35 (funding) = 70, NOT +30 cascade bonus
    assert sig.squeeze_type == "SHORT_SQUEEZE"
    assert sig.score == 70.0
    assert "Liquidation cascade active" not in sig.trigger_reason
    assert sig.oi_change_pct == 3.0


def test_neutral_regime():
    engine = SqueezeDetectorEngine()
    sig = engine.evaluate(
        MarketSnapshot("SOLUSDT", 180.0, 200_000_000.0, 0.0001, 1000.0, 1000.0, 0.0)
    )

    assert sig.squeeze_type == "NEUTRAL"
    assert sig.score < 45.0
    assert sig.trigger_reason == "Normal derivatives regime"


def test_compute_liquidation_clusters_sorted_and_balanced():
    clusters = compute_liquidation_clusters(price=100_000.0, total_oi_usd=1_000_000_000.0, funding_rate=0.0)
    assert len(clusters) == 8
    prices = [c["price"] for c in clusters]
    assert prices == sorted(prices, reverse=True)
    short_clusters = [c for c in clusters if c["side"] == "SHORT_LIQ"]
    long_clusters = [c for c in clusters if c["side"] == "LONG_LIQ"]
    assert all(c["price"] > 100_000.0 for c in short_clusters)
    assert all(c["price"] < 100_000.0 for c in long_clusters)
