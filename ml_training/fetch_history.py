"""Fetches real historical 15m derivatives data from Binance Futures for ML training."""

import argparse
import asyncio
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Dict, List, Optional

import httpx
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.exchanges import SYMBOLS, _binance_bybit_pair
from backend.indicators import Candle, compute_indicators

DEFAULT_CSV_PATH = Path(__file__).resolve().parent / "dataset" / "real_market_snapshots.csv"


def _bucket_15m(ts_sec: int) -> int:
    return (ts_sec // 900) * 900


def align_exchange_history_rows(
    symbol: str,
    klines: List[List],
    oi_rows: List[Dict],
    funding_rows: List[Dict],
    lsr_rows: List[Dict],
) -> List[Dict]:
    """Aligns klines, OI history, funding rates, and L/S ratio into 15m feature rows."""
    candles: List[Candle] = []
    for row in klines:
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
    if len(candles) < 25:
        return []

    oi_map: Dict[int, float] = {}
    for row in oi_rows:
        ts = _bucket_15m(int(row.get("timestamp", 0)) // 1000)
        val = float(row.get("sumOpenInterestValue") or 0.0)
        if ts > 0 and val > 0:
            oi_map[ts] = val

    lsr_map: Dict[int, float] = {}
    for row in lsr_rows:
        ts = _bucket_15m(int(row.get("timestamp", 0)) // 1000)
        val = float(row.get("longShortRatio") or 0.0)
        if ts > 0 and val > 0:
            lsr_map[ts] = val

    funding_points = sorted(
        [
            (int(row.get("fundingTime", 0)) // 1000, float(row.get("fundingRate") or 0.0))
            for row in funding_rows
            if int(row.get("fundingTime", 0)) > 0
        ],
        key=lambda x: x[0],
    )

    def _latest_funding(ts_sec: int) -> float:
        rate = 0.0
        for f_ts, f_rate in funding_points:
            if f_ts <= ts_sec:
                rate = f_rate
            else:
                break
        return rate

    aligned: List[Dict] = []
    last_oi: Optional[float] = None
    last_lsr: float = 1.0
    oi_window: List[float] = []

    for idx in range(20, len(candles)):
        window_candles = candles[max(0, idx - 29) : idx + 1]
        c = window_candles[-1]
        bucket = _bucket_15m(c.ts)

        if bucket in oi_map:
            last_oi = oi_map[bucket]
        if bucket in lsr_map:
            last_lsr = lsr_map[bucket]
        if last_oi is None:
            continue

        oi_window.append(last_oi)
        if len(oi_window) > 5:
            oi_window = oi_window[-5:]

        oi_1h_pct = (
            ((oi_window[-1] - oi_window[0]) / oi_window[0]) * 100.0
            if len(oi_window) >= 2 and oi_window[0] > 0
            else 0.0
        )
        prev_4_close = candles[idx - 4].close if idx >= 4 else candles[0].close
        price_1h_pct = (
            ((c.close - prev_4_close) / prev_4_close) * 100.0 if prev_4_close > 0 else 0.0
        )

        ind = compute_indicators(
            candles=window_candles,
            oi_change_pct=oi_1h_pct,
            price_change_pct=price_1h_pct,
            long_short_ratio=last_lsr,
        )
        funding_ann = _latest_funding(c.ts) * 1095.0 * 100.0

        aligned.append(
            {
                "symbol": f"{symbol}USDT",
                "created_at": datetime.fromtimestamp(c.ts, tz=timezone.utc).isoformat(),
                "price": c.close,
                "open_interest_usd": last_oi,
                "oi_change_pct": round(oi_1h_pct, 2),
                "funding_annualized": round(funding_ann, 2),
                "long_liq_15m": 0.0,
                "short_liq_15m": 0.0,
                "rsi_14": ind.rsi_14,
                "atr_pct": ind.atr_pct,
                "volume_spike_ratio": ind.volume_spike_ratio,
                "oi_price_divergence": ind.oi_price_divergence,
                "long_short_ratio": ind.long_short_ratio,
                "price_change_15m_pct": ind.price_change_15m_pct,
            }
        )

    return aligned


async def fetch_symbol_history(
    client: httpx.AsyncClient, symbol: str, limit: int = 500
) -> List[Dict]:
    pair = _binance_bybit_pair(symbol)
    k_res, oi_res, f_res, lsr_res = await asyncio.gather(
        client.get(f"https://fapi.binance.com/fapi/v1/klines?symbol={pair}&interval=15m&limit={limit}"),
        client.get(
            f"https://fapi.binance.com/futures/data/openInterestHist?symbol={pair}&period=15m&limit={limit}"
        ),
        client.get(f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={pair}&limit={min(limit, 1000)}"),
        client.get(
            f"https://fapi.binance.com/futures/data/globalLongShortAccountRatio?symbol={pair}&period=15m&limit={limit}"
        ),
        return_exceptions=True,
    )

    klines = k_res.json() if not isinstance(k_res, Exception) and k_res.status_code == 200 else []
    oi_rows = oi_res.json() if not isinstance(oi_res, Exception) and oi_res.status_code == 200 else []
    funding_rows = f_res.json() if not isinstance(f_res, Exception) and f_res.status_code == 200 else []
    lsr_rows = lsr_res.json() if not isinstance(lsr_res, Exception) and lsr_res.status_code == 200 else []

    return align_exchange_history_rows(symbol, klines, oi_rows, funding_rows, lsr_rows)


async def fetch_and_save_dataset(
    symbols: List[str], out_csv: Path = DEFAULT_CSV_PATH, limit: int = 500
) -> Path:
    all_rows: List[Dict] = []
    async with httpx.AsyncClient(timeout=12.0) as client:
        results = await asyncio.gather(
            *[fetch_symbol_history(client, sym, limit=limit) for sym in symbols],
            return_exceptions=True,
        )
    for sym, res in zip(symbols, results):
        if isinstance(res, Exception):
            print(f"[Fetch History Error] {sym}: {res}")
        else:
            print(f"[Fetch History] {sym}: {len(res)} aligned 15m rows")
            all_rows.extend(res)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_rows).to_csv(out_csv, index=False)
    print(f"Saved {len(all_rows)} rows to {out_csv}")
    return out_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch real 15m historical derivatives dataset.")
    parser.add_argument("--symbols", nargs="+", default=list(SYMBOLS))
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--out", type=Path, default=DEFAULT_CSV_PATH)
    args = parser.parse_args()
    asyncio.run(fetch_and_save_dataset(args.symbols, out_csv=args.out, limit=args.limit))


if __name__ == "__main__":
    main()
