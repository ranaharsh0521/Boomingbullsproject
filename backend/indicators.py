"""Technical indicators and derivatives feature engineering for squeeze prediction."""

from dataclasses import asdict, dataclass
from typing import Dict, List, Sequence

import numpy as np


@dataclass
class Candle:
    ts: int
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass
class IndicatorSnapshot:
    rsi_14: float
    atr_pct: float
    volume_spike_ratio: float
    oi_price_divergence: float
    price_change_15m_pct: float
    long_short_ratio: float

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def compute_rsi(closes: Sequence[float], period: int = 14) -> float:
    """Computes Wilder's RSI over closing prices; returns 50.0 when history is insufficient."""
    if len(closes) < period + 1:
        return 50.0

    arr = np.asarray(closes, dtype=float)
    deltas = np.diff(arr)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)

    avg_gain = float(np.mean(gains[:period]))
    avg_loss = float(np.mean(losses[:period]))

    for idx in range(period, len(deltas)):
        avg_gain = (avg_gain * (period - 1) + float(gains[idx])) / period
        avg_loss = (avg_loss * (period - 1) + float(losses[idx])) / period

    if avg_loss == 0.0:
        return 100.0 if avg_gain > 0.0 else 50.0
    rs = avg_gain / avg_loss
    return round(100.0 - (100.0 / (1.0 + rs)), 2)


def compute_atr_pct(candles: Sequence[Candle], period: int = 14) -> float:
    """Computes Average True Range as a percentage of the latest close price."""
    if len(candles) < 2:
        return 0.0

    true_ranges: List[float] = []
    for i in range(1, len(candles)):
        prev_close = candles[i - 1].close
        high = candles[i].high
        low = candles[i].low
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        true_ranges.append(tr)

    if not true_ranges:
        return 0.0

    window = true_ranges[-period:] if len(true_ranges) >= period else true_ranges
    atr = float(np.mean(window))
    latest_close = candles[-1].close
    if latest_close <= 0:
        return 0.0
    return round((atr / latest_close) * 100.0, 4)


def compute_volume_spike_ratio(candles: Sequence[Candle], lookback: int = 20) -> float:
    """Ratio of the latest candle volume to the trailing mean candle volume."""
    if len(candles) < 2:
        return 1.0

    history = candles[:-1][-lookback:]
    vols = [c.volume for c in history if c.volume >= 0]
    if not vols:
        return 1.0
    avg_vol = float(np.mean(vols))
    if avg_vol <= 0:
        return 1.0
    return round(candles[-1].volume / avg_vol, 3)


def compute_oi_price_divergence(oi_change_pct: float, price_change_pct: float) -> float:
    """Measures OI buildup diverging from price movement (positive = OI rising faster than price)."""
    return round(float(oi_change_pct) - float(price_change_pct), 2)


def compute_indicators(
    candles: Sequence[Candle],
    oi_change_pct: float,
    price_change_pct: float,
    long_short_ratio: float = 1.0,
) -> IndicatorSnapshot:
    """Computes the full Phase 1 derivatives + technical indicator vector."""
    closes = [c.close for c in candles]
    price_change_15m = 0.0
    if len(candles) >= 2 and candles[-2].close > 0:
        price_change_15m = ((candles[-1].close - candles[-2].close) / candles[-2].close) * 100.0

    return IndicatorSnapshot(
        rsi_14=compute_rsi(closes, period=14),
        atr_pct=compute_atr_pct(candles, period=14),
        volume_spike_ratio=compute_volume_spike_ratio(candles, lookback=20),
        oi_price_divergence=compute_oi_price_divergence(oi_change_pct, price_change_pct),
        price_change_15m_pct=round(price_change_15m, 2),
        long_short_ratio=round(float(long_short_ratio), 4),
    )
