"""Supabase PostgREST logger for squeeze events and 1h outcome backfilling."""

from datetime import datetime, timedelta, timezone
import os
from typing import Dict, List, Optional

import httpx

try:
    from .quant_engine import MarketSnapshot, SqueezeSignal
except ImportError:
    from quant_engine import MarketSnapshot, SqueezeSignal


class SupabaseLogger:
    """Persists high-conviction squeeze signals to Supabase Postgres via REST API."""

    def __init__(
        self,
        url: Optional[str] = None,
        service_key: Optional[str] = None,
        http_client: Optional[httpx.AsyncClient] = None,
    ):
        resolved_url = (
            url
            if url is not None
            else (os.getenv("SUPABASE_URL") or os.getenv("NEXT_PUBLIC_SUPABASE_URL") or "")
        )
        resolved_key = (
            service_key
            if service_key is not None
            else (
                os.getenv("SUPABASE_SERVICE_KEY")
                or os.getenv("SUPABASE_PUBLISHABLE_KEY")
                or os.getenv("NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY")
                or ""
            )
        )
        self.url = resolved_url.strip().rstrip("/")
        self.key = resolved_key.strip()
        self._client: Optional[httpx.AsyncClient] = http_client
        self._owns_client: bool = False
        self.headers = {
            "apikey": self.key,
            "Content-Type": "application/json",
            "Prefer": "return=representation",
        }
        # Only legacy JWT keys (eyJ...) belong in Authorization: Bearer;
        # modern sb_publishable_ / sb_secret_ keys are opaque and use apikey only.
        if self.key and not self.key.startswith("sb_"):
            self.headers["Authorization"] = f"Bearer {self.key}"

    @property
    def enabled(self) -> bool:
        return bool(self.url and self.key)

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=8.0)
            self._owns_client = True
        return self._client

    async def close(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None
            self._owns_client = False

    async def log_squeeze_event(
        self, snap: MarketSnapshot, signal: SqueezeSignal, ai_briefing: str
    ) -> None:
        if not self.enabled:
            return
        payload = {
            "symbol": snap.symbol,
            "squeeze_type": signal.squeeze_type,
            "score": signal.score,
            "trigger_price": snap.price,
            "total_oi_usd": snap.open_interest,
            "oi_change_pct": signal.oi_change_pct,
            "funding_annualized": signal.funding_annualized,
            "long_liq_15m": snap.long_liq_15m,
            "short_liq_15m": snap.short_liq_15m,
            "ai_briefing": ai_briefing,
        }
        client = self._get_client()
        try:
            res = await client.post(
                f"{self.url}/rest/v1/squeeze_events",
                headers=self.headers,
                json=payload,
            )
            if res.status_code >= 300:
                print(f"[Supabase Insert Error] {res.status_code}: {res.text}")
        except Exception as exc:
            print(f"[Supabase Insert Error] {exc}")

    async def backfill_1h_outcomes(self, current_prices: Dict[str, float]) -> None:
        """Updates events older than 1 hour that haven't had their 1h price outcome recorded."""
        if not self.enabled or not current_prices:
            return
        cutoff = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        query = (
            f"{self.url}/rest/v1/squeeze_events"
            f"?price_after_1h=is.null&created_at=lte.{cutoff}&limit=20"
        )
        client = self._get_client()
        res = await client.get(query, headers=self.headers)
        if res.status_code >= 300:
            print(f"[Supabase Backfill Fetch Error] {res.status_code}: {res.text}")
            return

        for row in res.json():
            sym = row.get("symbol")
            if sym not in current_prices:
                continue
            entry = float(row.get("trigger_price") or 0)
            if entry <= 0:
                continue
            exit_p = float(current_prices[sym])
            raw_move = ((exit_p - entry) / entry) * 100.0
            squeeze_type = row.get("squeeze_type")
            if squeeze_type == "SHORT_SQUEEZE":
                directional_pct = raw_move
            elif squeeze_type == "LONG_SQUEEZE":
                directional_pct = -raw_move
            else:
                directional_pct = raw_move

            patch_res = await client.patch(
                f"{self.url}/rest/v1/squeeze_events?id=eq.{row['id']}",
                headers=self.headers,
                json={
                    "price_after_1h": exit_p,
                    "outcome_pct": round(directional_pct, 2),
                },
            )
            if patch_res.status_code >= 300:
                print(
                    f"[Supabase Backfill Patch Error] {row.get('id')}: "
                    f"{patch_res.status_code}: {patch_res.text}"
                )

    async def fetch_recent_events(self, limit: int = 15) -> List[Dict]:
        if not self.enabled:
            return []
        query = (
            f"{self.url}/rest/v1/squeeze_events"
            f"?order=created_at.desc&limit={limit}"
        )
        client = self._get_client()
        try:
            res = await client.get(query, headers=self.headers)
        except Exception as exc:
            print(f"[Supabase Fetch Error] {exc}")
            return []
        if res.status_code >= 300:
            print(f"[Supabase Fetch Error] {res.status_code}: {res.text}")
            return []
        return res.json()

    async def log_market_snapshot(
        self,
        snap: MarketSnapshot,
        signal: SqueezeSignal,
        indicators: Optional[Dict] = None,
    ) -> None:
        """Persists a time-series snapshot for charting and ML training."""
        if not self.enabled:
            return
        ind = indicators or {}
        payload = {
            "symbol": snap.symbol,
            "price": snap.price,
            "open_interest_usd": snap.open_interest,
            "oi_change_pct": signal.oi_change_pct,
            "funding_annualized": signal.funding_annualized,
            "volume_24h_usd": snap.volume_24h,
            "long_short_ratio": ind.get("long_short_ratio", 1.0),
            "rsi_14": ind.get("rsi_14"),
            "atr_pct": ind.get("atr_pct"),
            "volume_spike_ratio": ind.get("volume_spike_ratio"),
            "oi_price_divergence": ind.get("oi_price_divergence"),
            "long_liq_15m": snap.long_liq_15m,
            "short_liq_15m": snap.short_liq_15m,
        }
        client = self._get_client()
        try:
            res = await client.post(
                f"{self.url}/rest/v1/market_snapshots",
                headers=self.headers,
                json=payload,
            )
            if res.status_code >= 300:
                print(f"[Supabase Snapshot Insert Error] {res.status_code}: {res.text}")
        except Exception as exc:
            print(f"[Supabase Snapshot Insert Error] {exc}")

    async def fetch_market_history(self, symbol: str, limit: int = 120) -> List[Dict]:
        """Fetches recent time-series market snapshots in chronological order."""
        if not self.enabled:
            return []
        query = (
            f"{self.url}/rest/v1/market_snapshots"
            f"?symbol=eq.{symbol}&order=created_at.desc&limit={limit}"
        )
        client = self._get_client()
        try:
            res = await client.get(query, headers=self.headers)
        except Exception as exc:
            print(f"[Supabase Market History Error] {exc}")
            return []
        if res.status_code >= 300:
            print(f"[Supabase Market History Error] {res.status_code}: {res.text}")
            return []
        rows = res.json()
        return list(reversed(rows)) if isinstance(rows, list) else []
