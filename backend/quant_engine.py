"""Quantitative squeeze detection engine and liquidation cluster estimator."""

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np


@dataclass
class MarketSnapshot:
    symbol: str
    price: float
    open_interest: float
    funding_rate: float
    long_liq_15m: float
    short_liq_15m: float
    volume_24h: float


@dataclass
class SqueezeSignal:
    symbol: str
    squeeze_type: str  # "SHORT_SQUEEZE" | "LONG_SQUEEZE" | "NEUTRAL"
    score: float       # 0 to 100
    oi_change_pct: float
    funding_annualized: float
    liq_imbalance_ratio: float
    trigger_reason: str


class SqueezeDetectorEngine:
    """Deterministic sub-second scoring engine for squeeze and cascade risk."""

    def __init__(self, window_size: int = 60):
        self.oi_history: Dict[str, deque] = {}
        self.price_history: Dict[str, deque] = {}
        self.window_size = window_size

    def evaluate(
        self, snap: MarketSnapshot, oi_change_pct_override: Optional[float] = None
    ) -> SqueezeSignal:
        sym = snap.symbol
        if sym not in self.oi_history:
            self.oi_history[sym] = deque(maxlen=self.window_size)
            self.price_history[sym] = deque(maxlen=self.window_size)

        self.oi_history[sym].append(snap.open_interest)
        self.price_history[sym].append(snap.price)

        # 1. Calculate Open Interest & Price Velocity (%)
        oi_arr = np.array(self.oi_history[sym], dtype=float)
        price_arr = np.array(self.price_history[sym], dtype=float)
        window_oi_change_pct = (
            ((oi_arr[-1] - oi_arr[0]) / oi_arr[0] * 100.0)
            if len(oi_arr) > 1 and oi_arr[0] > 0
            else 0.0
        )
        oi_change_pct = (
            float(oi_change_pct_override)
            if oi_change_pct_override is not None
            else float(window_oi_change_pct)
        )
        price_change_pct = (
            ((price_arr[-1] - price_arr[0]) / price_arr[0] * 100.0)
            if len(price_arr) > 1 and price_arr[0] > 0
            else 0.0
        )

        # 2. Annualized Funding Rate (8h intervals -> 3 * 365 = 1095)
        funding_ann = snap.funding_rate * 1095.0 * 100.0

        # 3. Liquidation Imbalance (-1 to +1; positive = shorts getting wiped)
        total_liq = snap.long_liq_15m + snap.short_liq_15m
        liq_imbalance = (
            ((snap.short_liq_15m - snap.long_liq_15m) / total_liq)
            if total_liq > 0
            else 0.0
        )

        # 4. Composite Scoring Logic
        score = 0.0
        reasons: List[str] = []

        # High OI buildup while price is coiled/compressed
        if oi_change_pct > 2.5 and abs(price_change_pct) < 1.2:
            score += 35.0
            reasons.append(f"Coiled OI surge (+{oi_change_pct:.2f}%) on flat price")
        elif oi_change_pct > 1.0:
            score += 18.0
            reasons.append(f"Rising OI buildup (+{oi_change_pct:.2f}%)")

        # Crowded Funding Bias
        if funding_ann < -25.0:
            score += 35.0
            reasons.append(f"Crowded shorts (Funding {funding_ann:.1f}% APR)")
            bias = "SHORT_SQUEEZE"
        elif funding_ann > 35.0:
            score += 35.0
            reasons.append(f"Over-leveraged longs (Funding +{funding_ann:.1f}% APR)")
            bias = "LONG_SQUEEZE"
        else:
            bias = "SHORT_SQUEEZE" if liq_imbalance >= 0 else "LONG_SQUEEZE"

        # Active Liquidation Cascade Acceleration (must align with directional squeeze bias)
        cascade_aligned = (
            (bias == "SHORT_SQUEEZE" and liq_imbalance > 0.65)
            or (bias == "LONG_SQUEEZE" and liq_imbalance < -0.65)
        )
        if cascade_aligned and total_liq > 50_000:
            score += 30.0
            reasons.append(f"Liquidation cascade active (${total_liq:,.0f}/15m)")

        final_score = min(round(score, 1), 100.0)
        if final_score < 45.0:
            bias = "NEUTRAL"

        return SqueezeSignal(
            symbol=sym,
            squeeze_type=bias,
            score=final_score,
            oi_change_pct=round(float(oi_change_pct), 2),
            funding_annualized=round(float(funding_ann), 2),
            liq_imbalance_ratio=round(float(liq_imbalance), 2),
            trigger_reason=" | ".join(reasons) if reasons else "Normal derivatives regime",
        )


def compute_liquidation_clusters(
    price: float, total_oi_usd: float, funding_rate: float
) -> List[Dict]:
    """Estimates leveraged liquidation magnet zones above (Short Liqs) and below (Long Liqs) spot."""
    if price <= 0 or total_oi_usd <= 0:
        return []

    tiers = [
        {"leverage": "100x", "dist": 0.009},
        {"leverage": "50x", "dist": 0.018},
        {"leverage": "25x", "dist": 0.036},
        {"leverage": "10x", "dist": 0.092},
    ]
    # Funding bias shifts estimated trapped capital weight between longs and shorts
    long_bias = min(max(0.5 + (funding_rate * 800.0), 0.2), 0.8)
    short_bias = 1.0 - long_bias
    weights = [0.15, 0.35, 0.30, 0.20]

    clusters: List[Dict] = []
    for tier, weight in zip(tiers, weights):
        clusters.append(
            {
                "side": "SHORT_LIQ",
                "leverage": tier["leverage"],
                "price": round(price * (1.0 + tier["dist"]), 4),
                "est_usd_m": round((total_oi_usd * short_bias * weight) / 1e6, 2),
                "distance_pct": round(tier["dist"] * 100.0, 2),
            }
        )
        clusters.append(
            {
                "side": "LONG_LIQ",
                "leverage": tier["leverage"],
                "price": round(price * (1.0 - tier["dist"]), 4),
                "est_usd_m": round((total_oi_usd * long_bias * weight) / 1e6, 2),
                "distance_pct": round(-tier["dist"] * 100.0, 2),
            }
        )
    return sorted(clusters, key=lambda x: x["price"], reverse=True)
