"""Feature schema, leakage-free forward-outcome labeling, and purged walk-forward splits."""

from pathlib import Path
import sqlite3
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

LABEL_HORIZON_STEPS = 4  # 4 x 15m bars = 1 hour forward horizon

LABEL_DEFINITION = """
EXACT LABEL DEFINITION (LiquidationAI, 15m bar horizon N=4 = 1h):
  - Features X[t] may ONLY use observations at or before time t (no shift(-k)).
  - Per-symbol z-scores use causal rolling windows [t-95..t] only.
  - Future window per symbol uses bars [t+1 .. t+4] via shift(-1) .. shift(-4):
      future_max_ret_pct = (max(price[t+1..t+4]) - price[t]) / price[t] * 100
      future_min_ret_pct = (min(price[t+1..t+4]) - price[t]) / price[t] * 100
      future_short_liq   = sum(short_liq_15m[t+1..t+4])
      future_long_liq    = sum(long_liq_15m[t+1..t+4])
      thresh_pct         = max(2.0, 2.0 * atr_pct[t])  # >= 2.0% or 2x current ATR%
  - SHORT_SQUEEZE (1): future_max_ret_pct >= thresh_pct AND (future_short_liq > 0 if liq telemetry present)
  - LONG_SQUEEZE  (2): future_min_ret_pct <= -thresh_pct AND (future_long_liq > 0 if liq telemetry present)
  - NEUTRAL       (0): otherwise (or smaller magnitude if both extremes hit).
  - Trailing N=4 rows per symbol are dropped. Splits are strictly chronological with embargo >= N.
""".strip()

from backend.ml_engine import LARGE_CAP_BASES, compute_cap_group

FEATURE_COLUMNS: List[str] = [
    "oi_change_pct",
    "funding_annualized",
    "liq_imbalance_ratio",
    "total_liq_15m_log",
    "rsi_14",
    "atr_pct",
    "volume_spike_ratio",
    "oi_price_divergence",
    "long_short_ratio",
    "price_change_15m_pct",
    "taker_buy_sell_ratio",
    "cap_group",
    "oi_change_zscore",
    "funding_zscore",
    "volume_spike_zscore",
]

FORBIDDEN_FUTURE_COLUMNS = {
    "future_price",
    "future_max_ret_pct",
    "future_min_ret_pct",
    "future_short_liq",
    "future_long_liq",
    "price_after_1h",
    "outcome_pct",
    "label",
}

LABEL_CLASSES: List[str] = ["NEUTRAL", "SHORT_SQUEEZE", "LONG_SQUEEZE"]


def print_label_definition() -> str:
    print(LABEL_DEFINITION)
    return LABEL_DEFINITION


def _causal_rolling_zscore(series: pd.Series, window: int = 96) -> pd.Series:
    """Computes causal z-score using ONLY observations <= t (never looks ahead)."""
    vals = pd.to_numeric(series, errors="coerce").fillna(0.0).astype(float)
    mean = vals.rolling(window=window, min_periods=3).mean()
    std = vals.rolling(window=window, min_periods=3).std(ddof=0)
    z = pd.Series(0.0, index=vals.index, dtype=float)
    valid = std.notna() & (std > 1e-6)
    z.loc[valid] = (vals.loc[valid] - mean.loc[valid]) / std.loc[valid]
    return z.clip(-5.0, 5.0).fillna(0.0)


def build_feature_row(
    oi_change_pct: float,
    funding_annualized: float,
    long_liq_15m: float,
    short_liq_15m: float,
    rsi_14: float = 50.0,
    atr_pct: float = 0.8,
    volume_spike_ratio: float = 1.0,
    oi_price_divergence: float = 0.0,
    long_short_ratio: float = 1.0,
    price_change_15m_pct: float = 0.0,
    taker_buy_sell_ratio: float = 1.0,
    cap_group: float = 0.0,
    oi_change_zscore: float = 0.0,
    funding_zscore: float = 0.0,
    volume_spike_zscore: float = 0.0,
) -> Dict[str, float]:
    total_liq = max(float(long_liq_15m) + float(short_liq_15m), 0.0)
    liq_imbalance = (
        (float(short_liq_15m) - float(long_liq_15m)) / total_liq if total_liq > 0 else 0.0
    )
    return {
        "oi_change_pct": float(oi_change_pct),
        "funding_annualized": float(funding_annualized),
        "liq_imbalance_ratio": float(liq_imbalance),
        "total_liq_15m_log": float(np.log1p(total_liq)),
        "rsi_14": float(rsi_14),
        "atr_pct": float(atr_pct),
        "volume_spike_ratio": float(volume_spike_ratio),
        "oi_price_divergence": float(oi_price_divergence),
        "long_short_ratio": float(long_short_ratio),
        "price_change_15m_pct": float(price_change_15m_pct),
        "taker_buy_sell_ratio": float(taker_buy_sell_ratio),
        "cap_group": float(cap_group),
        "oi_change_zscore": float(oi_change_zscore),
        "funding_zscore": float(funding_zscore),
        "volume_spike_zscore": float(volume_spike_zscore),
    }


def label_forward_outcome(
    future_max_ret_pct: float,
    future_min_ret_pct: Optional[float] = None,
    future_short_liq: float = 1.0,
    future_long_liq: float = 1.0,
    atr_pct: float = 0.0,
    require_liquidations: bool = False,
) -> int:
    """Labels row t strictly from future [t+1..t+N] price excursions and liquidations."""
    if future_min_ret_pct is None:
        future_min_ret_pct = future_max_ret_pct
    thresh = max(2.0, 2.0 * max(float(atr_pct), 0.0))

    short_ok = future_max_ret_pct >= thresh and (not require_liquidations or future_short_liq > 0.0)
    long_ok = future_min_ret_pct <= -thresh and (not require_liquidations or future_long_liq > 0.0)

    if short_ok and long_ok:
        return 1 if abs(future_max_ret_pct) >= abs(future_min_ret_pct) else 2
    if short_ok:
        return 1
    if long_ok:
        return 2
    return 0


def label_dataframe_future(
    df: pd.DataFrame, horizon_steps: int = LABEL_HORIZON_STEPS
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Computes leakage-free causal features + future labels per symbol, sorted chronologically."""
    work = df.sort_values(["symbol", "created_at"]).reset_index(drop=True).copy()
    has_liq_telemetry = (
        float(work.get("short_liq_15m", pd.Series([0.0])).fillna(0).sum())
        + float(work.get("long_liq_15m", pd.Series([0.0])).fillna(0).sum())
    ) > 0.0

    grp = work.groupby("symbol", sort=False)

    # Causal per-symbol rolling z-scores computed strictly on [t-95..t] before future merge
    work["_oi_change_zscore"] = grp["oi_change_pct"].transform(
        lambda s: _causal_rolling_zscore(s, window=96)
    )
    work["_funding_zscore"] = grp["funding_annualized"].transform(
        lambda s: _causal_rolling_zscore(s, window=96)
    )
    vspike_col = work["volume_spike_ratio"] if "volume_spike_ratio" in work.columns else pd.Series(1.0, index=work.index)
    work["_volume_spike_zscore"] = vspike_col.groupby(work["symbol"], sort=False).transform(
        lambda s: _causal_rolling_zscore(s, window=96)
    )

    future_prices = pd.concat(
        [grp["price"].shift(-step) for step in range(1, horizon_steps + 1)], axis=1
    )
    future_short_liqs = (
        pd.concat([grp["short_liq_15m"].shift(-step) for step in range(1, horizon_steps + 1)], axis=1)
        if "short_liq_15m" in work.columns
        else pd.DataFrame(0.0, index=work.index, columns=range(horizon_steps))
    )
    future_long_liqs = (
        pd.concat([grp["long_liq_15m"].shift(-step) for step in range(1, horizon_steps + 1)], axis=1)
        if "long_liq_15m" in work.columns
        else pd.DataFrame(0.0, index=work.index, columns=range(horizon_steps))
    )

    valid_mask = future_prices.notna().all(axis=1)
    work = work.loc[valid_mask].copy()
    fp = future_prices.loc[valid_mask]
    fsl = future_short_liqs.loc[valid_mask].fillna(0.0).sum(axis=1)
    fll = future_long_liqs.loc[valid_mask].fillna(0.0).sum(axis=1)

    base_px = work["price"].astype(float)
    work["_future_max_ret_pct"] = ((fp.max(axis=1) - base_px) / base_px) * 100.0
    work["_future_min_ret_pct"] = ((fp.min(axis=1) - base_px) / base_px) * 100.0
    work["_future_short_liq"] = fsl.values
    work["_future_long_liq"] = fll.values

    # Re-sort globally in chronological order so walk-forward splits respect time across all symbols
    work = work.sort_values(["created_at", "symbol"]).reset_index(drop=True)

    atr_arr = (
        pd.to_numeric(work["atr_pct"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if "atr_pct" in work.columns
        else np.zeros(len(work), dtype=float)
    )
    thresh = np.maximum(2.0, 2.0 * np.maximum(atr_arr, 0.0))
    fmax = work["_future_max_ret_pct"].to_numpy(dtype=float)
    fmin = work["_future_min_ret_pct"].to_numpy(dtype=float)
    fshort = work["_future_short_liq"].to_numpy(dtype=float)
    flong = work["_future_long_liq"].to_numpy(dtype=float)

    short_ok = (fmax >= thresh) & (True if not has_liq_telemetry else (fshort > 0.0))
    long_ok = (fmin <= -thresh) & (True if not has_liq_telemetry else (flong > 0.0))
    labels = np.zeros(len(work), dtype=int)
    both = short_ok & long_ok
    labels[short_ok & ~both] = 1
    labels[long_ok & ~both] = 2
    labels[both] = np.where(np.abs(fmax[both]) >= np.abs(fmin[both]), 1, 2)

    work = work.drop(
        columns=["_future_max_ret_pct", "_future_min_ret_pct", "_future_short_liq", "_future_long_liq"]
    )
    return work, labels


def _features_from_labeled_df(labeled_df: pd.DataFrame) -> pd.DataFrame:
    n = len(labeled_df)
    if n == 0:
        return pd.DataFrame(columns=FEATURE_COLUMNS)

    def _col(name: str, default: float) -> np.ndarray:
        if name not in labeled_df.columns:
            return np.full(n, default, dtype=float)
        return pd.to_numeric(labeled_df[name], errors="coerce").fillna(default).to_numpy(dtype=float)

    long_liq = _col("long_liq_15m", 0.0)
    short_liq = _col("short_liq_15m", 0.0)
    total_liq = np.maximum(long_liq + short_liq, 0.0)
    liq_imb = np.divide(
        short_liq - long_liq,
        total_liq,
        out=np.zeros_like(total_liq, dtype=float),
        where=total_liq > 0.0,
    )

    oi_usd = _col("open_interest_usd", 0.0)
    vol_24h = _col("volume_24h", 0.0)
    syms = labeled_df["symbol"].astype(str).tolist() if "symbol" in labeled_df.columns else [""] * n
    cap_groups = np.array(
        [compute_cap_group(s, float(o), float(v)) for s, o, v in zip(syms, oi_usd, vol_24h)],
        dtype=float,
    )

    data = {
        "oi_change_pct": _col("oi_change_pct", 0.0),
        "funding_annualized": _col("funding_annualized", 0.0),
        "liq_imbalance_ratio": liq_imb,
        "total_liq_15m_log": np.log1p(total_liq),
        "rsi_14": _col("rsi_14", 50.0),
        "atr_pct": _col("atr_pct", 0.8),
        "volume_spike_ratio": _col("volume_spike_ratio", 1.0),
        "oi_price_divergence": _col("oi_price_divergence", 0.0),
        "long_short_ratio": _col("long_short_ratio", 1.0),
        "price_change_15m_pct": _col("price_change_15m_pct", 0.0),
        "taker_buy_sell_ratio": _col("taker_buy_sell_ratio", 1.0),
        "cap_group": cap_groups,
        "oi_change_zscore": _col("_oi_change_zscore", 0.0),
        "funding_zscore": _col("_funding_zscore", 0.0),
        "volume_spike_zscore": _col("_volume_spike_zscore", 0.0),
    }
    return pd.DataFrame(data, columns=FEATURE_COLUMNS)


def summarize_dataset(labeled_df: pd.DataFrame, labels: np.ndarray) -> Dict[str, Any]:
    """Computes exact dataset coverage statistics (rows, symbols, days, class counts)."""
    n_rows = int(len(labeled_df))
    n_symbols = int(labeled_df["symbol"].nunique()) if "symbol" in labeled_df.columns and n_rows > 0 else 0
    days_covered = 0.0
    if "created_at" in labeled_df.columns and n_rows > 0:
        ts_series = pd.to_datetime(labeled_df["created_at"], utc=True, errors="coerce").dropna()
        if len(ts_series) >= 2:
            days_covered = round(float((ts_series.max() - ts_series.min()).total_seconds() / 86400.0), 2)
    class_counts = {
        cls_name: int((labels == idx).sum())
        for idx, cls_name in enumerate(LABEL_CLASSES)
    }
    return {
        "rows": n_rows,
        "symbols": n_symbols,
        "days": days_covered,
        "class_counts": class_counts,
    }


def load_dataframe_dataset(
    raw: pd.DataFrame, horizon_steps: int = LABEL_HORIZON_STEPS
) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame, Dict[str, Any]]:
    labeled_df, labels = label_dataframe_future(raw, horizon_steps=horizon_steps)
    X_df = _features_from_labeled_df(labeled_df)
    summary = summarize_dataset(labeled_df, labels)
    return X_df, labels, labeled_df, summary


def load_csv_dataset(
    csv_path: Path, horizon_steps: int = LABEL_HORIZON_STEPS
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Loads exported market_snapshots CSV and generates leakage-free forward-looking labels."""
    raw = pd.read_csv(csv_path)
    X_df, labels, _, _ = load_dataframe_dataset(raw, horizon_steps=horizon_steps)
    return X_df, labels


def load_sqlite_dataset(
    db_path: Path, horizon_steps: int = LABEL_HORIZON_STEPS
) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame, Dict[str, Any]]:
    """Loads 15m collected rows from SQLite market_history_15m and labels future outcomes."""
    with sqlite3.connect(str(db_path)) as conn:
        raw = pd.read_sql_query(
            "SELECT * FROM market_history_15m ORDER BY created_at ASC, symbol ASC",
            conn,
        )
    return load_dataframe_dataset(raw, horizon_steps=horizon_steps)


def purged_walk_forward_splits(
    n_samples: int, n_splits: int = 5, embargo: int = LABEL_HORIZON_STEPS
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Chronological walk-forward CV with embargo gap between train and validation sets."""
    if n_samples < (n_splits + 1) * 4:
        raise ValueError(f"Insufficient samples ({n_samples}) for {n_splits} walk-forward splits")
    chunk = n_samples // (n_splits + 1)
    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for k in range(1, n_splits + 1):
        val_start = k * chunk
        val_end = (k + 1) * chunk if k < n_splits else n_samples
        train_end = max(0, val_start - embargo)
        if train_end <= 0 or val_end <= val_start:
            continue
        splits.append((np.arange(0, train_end, dtype=int), np.arange(val_start, val_end, dtype=int)))
    return splits


def build_synthetic_derivatives_dataset(
    n_samples: int = 3000, seed: int = 42
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Generates a chronological baseline dataset covering neutral, short-squeeze, and long-squeeze regimes."""
    rng = np.random.default_rng(seed)
    n_neutral = int(n_samples * 0.56)
    n_short = int(n_samples * 0.22)
    n_long = n_samples - n_neutral - n_short

    records: List[Dict[str, float]] = []
    labels: List[int] = []

    for _ in range(n_neutral):
        oi_chg = float(rng.normal(0.3, 1.3))
        funding = float(rng.normal(5.0, 18.0))
        long_liq = float(rng.exponential(15_000.0))
        short_liq = float(rng.exponential(15_000.0))
        rsi = float(np.clip(rng.normal(50.0, 10.0), 20.0, 80.0))
        atr = float(np.clip(rng.normal(0.7, 0.35), 0.15, 2.5))
        vspike = float(np.clip(rng.lognormal(0.0, 0.35), 0.3, 2.8))
        px_15m = float(rng.normal(0.0, 0.6))
        lsr = float(np.clip(rng.normal(1.0, 0.22), 0.4, 2.0))
        taker = float(np.clip(rng.normal(1.0, 0.15), 0.5, 1.8))
        cap = float(rng.choice([0.0, 1.0, 2.0], p=[0.4, 0.3, 0.3]))
        records.append(
            build_feature_row(
                oi_change_pct=oi_chg,
                funding_annualized=funding,
                long_liq_15m=long_liq,
                short_liq_15m=short_liq,
                rsi_14=rsi,
                atr_pct=atr,
                volume_spike_ratio=vspike,
                oi_price_divergence=oi_chg - px_15m,
                long_short_ratio=lsr,
                price_change_15m_pct=px_15m,
                taker_buy_sell_ratio=taker,
                cap_group=cap,
                oi_change_zscore=float(np.clip(oi_chg / 2.0, -3.0, 3.0)),
                funding_zscore=float(np.clip(funding / 25.0, -3.0, 3.0)),
                volume_spike_zscore=float(np.clip((vspike - 1.0) / 0.6, -3.0, 3.0)),
            )
        )
        labels.append(0)

    for _ in range(n_short):
        oi_chg = float(np.clip(rng.normal(4.2, 1.8), 1.2, 14.0))
        funding = float(np.clip(rng.normal(-48.0, 22.0), -180.0, -10.0))
        short_liq = float(rng.uniform(70_000.0, 1_800_000.0))
        long_liq = float(rng.uniform(1_000.0, 35_000.0))
        rsi = float(np.clip(rng.normal(63.0, 9.0), 38.0, 88.0))
        atr = float(np.clip(rng.normal(1.3, 0.45), 0.4, 3.5))
        vspike = float(np.clip(rng.normal(2.4, 0.8), 1.0, 6.0))
        px_15m = float(np.clip(rng.normal(0.8, 0.7), -0.8, 3.5))
        lsr = float(np.clip(rng.normal(0.72, 0.14), 0.35, 1.15))
        taker = float(np.clip(rng.normal(1.35, 0.25), 0.9, 2.5))
        cap = float(rng.choice([0.0, 1.0, 2.0], p=[0.4, 0.3, 0.3]))
        records.append(
            build_feature_row(
                oi_change_pct=oi_chg,
                funding_annualized=funding,
                long_liq_15m=long_liq,
                short_liq_15m=short_liq,
                rsi_14=rsi,
                atr_pct=atr,
                volume_spike_ratio=vspike,
                oi_price_divergence=oi_chg - px_15m,
                long_short_ratio=lsr,
                price_change_15m_pct=px_15m,
                taker_buy_sell_ratio=taker,
                cap_group=cap,
                oi_change_zscore=float(np.clip(oi_chg / 1.8, 0.5, 4.5)),
                funding_zscore=float(np.clip(funding / 22.0, -4.5, -0.3)),
                volume_spike_zscore=float(np.clip((vspike - 1.0) / 0.6, 0.2, 4.5)),
            )
        )
        labels.append(1)

    for _ in range(n_long):
        oi_chg = float(np.clip(rng.normal(4.0, 1.8), 1.0, 14.0))
        funding = float(np.clip(rng.normal(58.0, 24.0), 15.0, 200.0))
        long_liq = float(rng.uniform(70_000.0, 1_800_000.0))
        short_liq = float(rng.uniform(1_000.0, 35_000.0))
        rsi = float(np.clip(rng.normal(37.0, 9.0), 12.0, 62.0))
        atr = float(np.clip(rng.normal(1.35, 0.45), 0.4, 3.5))
        vspike = float(np.clip(rng.normal(2.3, 0.8), 1.0, 6.0))
        px_15m = float(np.clip(rng.normal(-0.8, 0.7), -3.5, 0.8))
        lsr = float(np.clip(rng.normal(1.55, 0.28), 0.95, 2.8))
        taker = float(np.clip(rng.normal(0.75, 0.16), 0.35, 1.1))
        cap = float(rng.choice([0.0, 1.0, 2.0], p=[0.4, 0.3, 0.3]))
        records.append(
            build_feature_row(
                oi_change_pct=oi_chg,
                funding_annualized=funding,
                long_liq_15m=long_liq,
                short_liq_15m=short_liq,
                rsi_14=rsi,
                atr_pct=atr,
                volume_spike_ratio=vspike,
                oi_price_divergence=oi_chg - px_15m,
                long_short_ratio=lsr,
                price_change_15m_pct=px_15m,
                taker_buy_sell_ratio=taker,
                cap_group=cap,
                oi_change_zscore=float(np.clip(oi_chg / 1.8, 0.5, 4.5)),
                funding_zscore=float(np.clip(funding / 22.0, 0.5, 4.5)),
                volume_spike_zscore=float(np.clip((vspike - 1.0) / 0.6, 0.2, 4.5)),
            )
        )
        labels.append(2)

    df = pd.DataFrame(records, columns=FEATURE_COLUMNS)
    y = np.asarray(labels, dtype=int)
    perm = rng.permutation(len(df))
    return df.iloc[perm].reset_index(drop=True), y[perm]
