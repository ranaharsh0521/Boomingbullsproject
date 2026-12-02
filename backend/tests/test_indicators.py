"""Unit tests for technical indicators and derivatives feature engineering."""

from backend.indicators import (
    Candle,
    compute_atr_pct,
    compute_indicators,
    compute_oi_price_divergence,
    compute_rsi,
    compute_volume_spike_ratio,
)


def _make_candles(closes, volume=1000.0, spread=20.0):
    candles = []
    for idx, close in enumerate(closes):
        candles.append(
            Candle(
                ts=1_700_000_000 + idx * 900,
                open=close - 5.0,
                high=close + spread,
                low=close - spread,
                close=close,
                volume=volume,
            )
        )
    return candles


def test_compute_rsi_insufficient_and_trending():
    assert compute_rsi([100.0, 101.0, 102.0], period=14) == 50.0
    uptrend = [100.0 + i for i in range(20)]
    assert compute_rsi(uptrend, period=14) == 100.0
    downtrend = [120.0 - i for i in range(20)]
    assert compute_rsi(downtrend, period=14) == 0.0


def test_compute_atr_pct_and_volume_spike():
    candles = _make_candles([100.0 + i * 0.5 for i in range(22)], volume=1000.0, spread=2.0)
    candles[-1] = Candle(
        ts=candles[-1].ts,
        open=candles[-1].open,
        high=candles[-1].high,
        low=candles[-1].low,
        close=candles[-1].close,
        volume=3500.0,
    )
    atr_pct = compute_atr_pct(candles, period=14)
    assert atr_pct > 0.0
    assert compute_volume_spike_ratio(candles, lookback=20) == 3.5


def test_compute_indicators_bundle():
    candles = _make_candles([100.0 + i for i in range(20)], volume=500.0, spread=1.5)
    ind = compute_indicators(
        candles=candles,
        oi_change_pct=4.5,
        price_change_pct=1.0,
        long_short_ratio=0.72,
    )
    assert ind.rsi_14 == 100.0
    assert ind.atr_pct > 0.0
    assert ind.volume_spike_ratio == 1.0
    assert ind.oi_price_divergence == 3.5
    assert ind.long_short_ratio == 0.72
    assert compute_oi_price_divergence(4.5, 1.0) == 3.5
