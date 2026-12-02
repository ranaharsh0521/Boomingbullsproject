"""Real-time ML inference engine for squeeze probabilities, anomaly detection, and regime clustering."""

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import joblib
import numpy as np
import pandas as pd

try:
    from .indicators import IndicatorSnapshot
    from .quant_engine import MarketSnapshot, SqueezeSignal
except ImportError:
    from indicators import IndicatorSnapshot
    from quant_engine import MarketSnapshot, SqueezeSignal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BUNDLE_PATH = PROJECT_ROOT / "ml_training" / "models" / "squeeze_bundle.joblib"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "ml_training" / "models" / "metrics.json"


LARGE_CAP_BASES = {
    "BTC", "ETH", "SOL", "BNB", "XRP", "DOGE", "ADA", "AVAX", "LINK", "DOT",
    "LTC", "SUI", "TON", "TRX", "BCH", "UNI", "NEAR", "APT", "ARB", "OP",
}


def compute_cap_group(
    symbol: str, open_interest_usd: float = 0.0, volume_24h: float = 0.0
) -> float:
    """Assigns causal cap tier (2=large cap, 1=mid cap, 0=small cap) from time-t size/tier."""
    base = symbol.upper().removesuffix("USDT").removeprefix("1000")
    if base in LARGE_CAP_BASES or open_interest_usd >= 100_000_000.0 or volume_24h >= 500_000_000.0:
        return 2.0
    if open_interest_usd >= 20_000_000.0 or volume_24h >= 100_000_000.0:
        return 1.0
    return 0.0


@dataclass
class MLPrediction:
    short_squeeze_prob: float
    long_squeeze_prob: float
    neutral_prob: float
    anomaly_score: float
    is_anomaly: bool
    market_regime: str
    model_source: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SqueezeMLEngine:
    """Runs RandomForest+HistGB probability prediction, IsolationForest anomaly, and KMeans regime."""

    def __init__(self, bundle_path: Optional[Path] = None):
        self.bundle_path = Path(bundle_path) if bundle_path is not None else DEFAULT_BUNDLE_PATH
        self._bundle: Optional[Dict[str, Any]] = None
        self._load_error: Optional[str] = None
        self.load()

    def load(self) -> bool:
        if not self.bundle_path.exists():
            self._bundle = None
            return False
        try:
            self._bundle = joblib.load(self.bundle_path)
            self._load_error = None
            return True
        except Exception as exc:
            self._bundle = None
            self._load_error = str(exc)
            return False

    @property
    def is_loaded(self) -> bool:
        return bool(
            self._bundle is not None
            and self._bundle.get("ml_kept", True)
            and self._bundle.get("classifier") is not None
        )

    def get_offline_metrics(self) -> Optional[Dict[str, Any]]:
        if self._bundle and "metrics" in self._bundle:
            return self._bundle["metrics"]
        if DEFAULT_METRICS_PATH.exists():
            try:
                return json.loads(DEFAULT_METRICS_PATH.read_text(encoding="utf-8"))
            except Exception:
                return None
        return None

    @staticmethod
    def _build_feature_row_dict(
        snap: MarketSnapshot,
        signal: SqueezeSignal,
        ind: IndicatorSnapshot,
        zscores: Optional[Dict[str, float]] = None,
    ) -> Dict[str, float]:
        total_liq = max(float(snap.long_liq_15m) + float(snap.short_liq_15m), 0.0)
        zs = zscores or {}
        return {
            "oi_change_pct": float(signal.oi_change_pct),
            "funding_annualized": float(signal.funding_annualized),
            "liq_imbalance_ratio": float(signal.liq_imbalance_ratio),
            "total_liq_15m_log": float(np.log1p(total_liq)),
            "rsi_14": float(ind.rsi_14),
            "atr_pct": float(ind.atr_pct),
            "volume_spike_ratio": float(ind.volume_spike_ratio),
            "oi_price_divergence": float(ind.oi_price_divergence),
            "long_short_ratio": float(ind.long_short_ratio),
            "price_change_15m_pct": float(ind.price_change_15m_pct),
            "taker_buy_sell_ratio": float(zs.get("taker_buy_sell_ratio", 1.0)),
            "cap_group": compute_cap_group(
                snap.symbol, float(snap.open_interest), float(snap.volume_24h)
            ),
            "oi_change_zscore": float(
                zs.get("oi_change_zscore", np.clip(signal.oi_change_pct / 2.0, -5.0, 5.0))
            ),
            "funding_zscore": float(
                zs.get("funding_zscore", np.clip(signal.funding_annualized / 25.0, -5.0, 5.0))
            ),
            "volume_spike_zscore": float(
                zs.get("volume_spike_zscore", np.clip((ind.volume_spike_ratio - 1.0) / 0.6, -5.0, 5.0))
            ),
        }

    @classmethod
    def _build_feature_frame(
        cls,
        snap: MarketSnapshot,
        signal: SqueezeSignal,
        ind: IndicatorSnapshot,
        feature_columns: list[str],
        zscores: Optional[Dict[str, float]] = None,
    ) -> pd.DataFrame:
        row = cls._build_feature_row_dict(snap, signal, ind, zscores=zscores)
        return pd.DataFrame([[row.get(col, 0.0) for col in feature_columns]], columns=feature_columns)

    @staticmethod
    def _fallback_predict(
        signal: SqueezeSignal, ind: IndicatorSnapshot
    ) -> MLPrediction:
        short_score = 0.0
        long_score = 0.0

        if signal.funding_annualized < -20.0:
            short_score += min(abs(signal.funding_annualized) / 2.0, 45.0)
        if signal.funding_annualized > 25.0:
            long_score += min(signal.funding_annualized / 2.0, 45.0)

        if signal.oi_change_pct > 1.5:
            oi_boost = min(signal.oi_change_pct * 7.0, 30.0)
            if signal.liq_imbalance_ratio >= 0:
                short_score += oi_boost
            else:
                long_score += oi_boost

        if signal.liq_imbalance_ratio > 0.5:
            short_score += 20.0
        elif signal.liq_imbalance_ratio < -0.5:
            long_score += 20.0

        short_prob = round(min(max(short_score, 2.0), 95.0), 1)
        long_prob = round(min(max(long_score, 2.0), 95.0), 1)
        total = short_prob + long_prob
        if total > 95.0:
            scale = 95.0 / total
            short_prob = round(short_prob * scale, 1)
            long_prob = round(long_prob * scale, 1)
        neutral_prob = round(max(100.0 - short_prob - long_prob, 0.0), 1)

        anomaly = round(
            min(max((abs(signal.oi_change_pct) * 10.0) + (ind.volume_spike_ratio * 12.0), 5.0), 100.0),
            1,
        )
        regime = (
            "CROWDED_SHORTS"
            if signal.funding_annualized < -25.0
            else "CROWDED_LONGS"
            if signal.funding_annualized > 35.0
            else "LOW_VOL_COIL"
        )
        return MLPrediction(
            short_squeeze_prob=short_prob,
            long_squeeze_prob=long_prob,
            neutral_prob=neutral_prob,
            anomaly_score=anomaly,
            is_anomaly=anomaly >= 70.0,
            market_regime=regime,
            model_source="heuristic_fallback",
        )

    def predict_batch(
        self,
        items: List[Tuple[MarketSnapshot, SqueezeSignal, IndicatorSnapshot]],
        zscores_list: Optional[List[Optional[Dict[str, float]]]] = None,
    ) -> List[MLPrediction]:
        if not items:
            return []
        if not self.is_loaded:
            return [self._fallback_predict(sig, ind) for _, sig, ind in items]

        feature_columns = self._bundle["feature_columns"]
        zs_iter = zscores_list or [None] * len(items)
        rows = [
            [self._build_feature_row_dict(snap, sig, ind, zscores=zs).get(col, 0.0) for col in feature_columns]
            for (snap, sig, ind), zs in zip(items, zs_iter)
        ]
        X_df = pd.DataFrame(rows, columns=feature_columns)

        clf = self._bundle["classifier"]
        raw_probs = clf.predict_proba(X_df)
        probs = np.zeros((len(items), 3), dtype=float)
        for idx, cls_id in enumerate(clf.classes_):
            probs[:, int(cls_id)] = raw_probs[:, idx]

        X_scaled = self._bundle["scaler"].transform(X_df)
        raw_decisions = self._bundle["anomaly_detector"].decision_function(X_scaled)
        iso_preds = self._bundle["anomaly_detector"].predict(X_scaled)
        cluster_ids = self._bundle["regime_clusterer"].predict(X_scaled)
        regime_labels = self._bundle["regime_labels"]

        out: List[MLPrediction] = []
        for i in range(len(items)):
            raw_dec = float(raw_decisions[i])
            anomaly_score = round(float(np.clip((0.20 - raw_dec) / 0.45 * 100.0, 0.0, 100.0)), 1)
            out.append(
                MLPrediction(
                    short_squeeze_prob=round(float(probs[i, 1]) * 100.0, 1),
                    long_squeeze_prob=round(float(probs[i, 2]) * 100.0, 1),
                    neutral_prob=round(float(probs[i, 0]) * 100.0, 1),
                    anomaly_score=anomaly_score,
                    is_anomaly=int(iso_preds[i]) == -1,
                    market_regime=regime_labels.get(int(cluster_ids[i]), "UNKNOWN"),
                    model_source="sklearn_ensemble",
                )
            )
        return out

    def predict(
        self,
        snap: MarketSnapshot,
        signal: SqueezeSignal,
        ind: IndicatorSnapshot,
        zscores: Optional[Dict[str, float]] = None,
    ) -> MLPrediction:
        return self.predict_batch([(snap, signal, ind)], zscores_list=[zscores])[0]
